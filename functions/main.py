import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from scipy.ndimage import gaussian_filter1d
from scipy import signal
import pywt
from google.cloud import firestore
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

db = firestore.Client()
BATCH_SIZE = 50
POLLUTANTS = ['co', 'nh3', 'ch4', 'pm25', 'co2', 'h2s', 'tvoc']
AUX_COLS = ['humidity', 'temperature']

VALID_RANGES = { "co": (0,50.4), "nh3": (0,100), "ch4": (0,3000),
                 "pm25": (0,500.4), "co2": (0,20000), "h2s": (0,60), "tvoc": (0,5500)}

AQI_BREAKPOINTS = { "pm25": [  # μg/m³
        (0.0, 12.0, 0, 50),              # Good
        (12.0, 35.4, 51, 100),           # Moderate
        (35.4, 55.4, 101, 150),          # High
        (55.4, 150.4, 151, 200),         # Very High    
        (150.4, 250.4, 201, 300),        # Very High
        (250.4, 500.4, 301, 500)         # Very High
    ],
    "co2": [  # ppm
        (0, 600, 0, 50),
        (600, 1000, 51, 100),
        (1000, 2000, 101, 150),
        (2000, 5000, 151, 200),
        (5000, 10000, 201, 300),
        (10000, 20000, 301, 500)
    ],
    "nh3": [ # ppm
        (0, 1, 0, 50),      
        (1, 1.5, 51, 100),    
        (1.5, 2.5, 101, 150),    
        (2.5, 4, 151, 200),  
        (4, 5, 201, 300),    
        (5, 10, 301, 500)    
    ],  
    "co": [  # ppm
        (0.0, 4.4, 0, 50),
        (4.4, 9.4, 51, 100),
        (9.4, 12.4, 101, 150),
        (12.4, 15.4, 151, 200),
        (15.4, 30.4, 201, 300),
        (30.4, 50.4, 301, 500)
    ],
    "ch4": [  # ppm
        (0, 1, 0, 50),
        (1, 2, 51, 100),
        (2, 3, 101, 150),
        (3, 4, 151, 200),
        (4, 5, 201, 300),
        (5, 6, 301, 500)
    ],
    "h2s": [ # ppm
        (0, 1, 0, 50),      
        (1, 1.5, 51, 100),    
        (1.5, 2.5, 101, 150),    
        (2.5, 4, 151, 200),  
        (4, 5, 201, 300),    
        (5, 10, 301, 500)    
    ],
    "tvoc": [  # ppb
        (0, 220, 0, 50),
        (220, 660, 51, 100),
        (660, 1430, 101, 150),
        (1430, 2200, 151, 200),
        (2200, 3300, 201, 300),
        (3300, 5500, 301, 500)
    ]}  # same as before

def anomaly_removal(series, pollutant):
    low, high = VALID_RANGES[pollutant]
    return series.astype(float).mask((series < low) | (series > high) | (series.isna()))

def wavelet_denoise(series, wavelets_to_try=['db8','sym8','coif5'], lowpass_cutoff=0.08, gaussian_sigma=1.5):
    signal_data = series.values.astype(float)
    best_result, best_mse = None, float('inf')
    for wav in wavelets_to_try:
        try:
            level = min(6, pywt.dwt_max_level(len(signal_data), pywt.Wavelet(wav).dec_len))
            coeffs = pywt.wavedec(signal_data, wav, level=level)
            sigma = np.median(np.abs(coeffs[-1])) / 0.6745
            threshold = sigma * np.sqrt(2 * np.log(len(signal_data))) * 1.5
            coeffs_thresh = [coeffs[0]] + [pywt.threshold(c, threshold, mode='hard') for c in coeffs[1:]]
            denoised = pywt.waverec(coeffs_thresh, wav)[:len(signal_data)]
            median_filtered = signal.medfilt(signal_data, kernel_size=5)
            mse = np.mean((denoised - median_filtered)**2)
            if mse < best_mse:
                best_result, best_mse = denoised, mse
        except:
            continue
    if best_result is not None:
        signal_data = best_result
    b,a = signal.butter(3, lowpass_cutoff, btype='low', analog=False)
    signal_data = signal.filtfilt(b, a, signal_data)
    signal_data = gaussian_filter1d(signal_data, sigma=gaussian_sigma)
    return pd.Series(signal_data, index=series.index)

def knn_impute_df(df):
    imputer = KNNImputer(n_neighbors=5)
    return pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

def calculate_aqi(value, breakpoints):
    for C_low,C_high,I_low,I_high in breakpoints:
        if C_low <= value < C_high:
            return ((I_high-I_low)/(C_high-C_low))*(value-C_low)+I_low
    return 500

def categorize_aqi(aqi):
    if np.isnan(aqi): return "Missing"
    if aqi <= 50: return "Good"
    if aqi <= 100: return "Moderate"
    if aqi <= 150: return "High"
    return "Very High"

def preprocess_pollutants(df):
    # Anomaly removal
    for c in POLLUTANTS:
        df[c] = anomaly_removal(df[c], c)
    # KNN imputation
    df[POLLUTANTS] = knn_impute_df(df[POLLUTANTS])
    df[AUX_COLS] = knn_impute_df(df[AUX_COLS])
    # Denoising in parallel
    with ThreadPoolExecutor() as executor:
        results = list(executor.map(lambda c: wavelet_denoise(df[c]), POLLUTANTS))
    for idx, c in enumerate(POLLUTANTS):
        df[c] = results[idx].clip(lower=0)
    return df


def scheduled_batch_clean(event, context):
    sensor_id = "PoyPfY8aDMx0EXKwyKDb"
    status_ref = db.collection("sensors").document(sensor_id).collection("cleaningBatch").document("progress")
    status_doc = status_ref.get()
    status_data = status_doc.to_dict() if status_doc.exists else {}
    last_doc_id = status_data.get('lastDocId', "2025-08-25T17:06:52Z")

    # Fetch new batch
    snapshot = db.collection(f"sensors/{sensor_id}/rawReadingData") \
                 .order_by("__name__") \
                 .start_after({"__name__": last_doc_id}) \
                 .limit(BATCH_SIZE) \
                 .stream()

    raw_values, doc_refs = [], []
    for doc in snapshot:
        raw_values.append(doc.to_dict())
        doc_refs.append(doc.reference)

    if not raw_values:
        return "No new data."

    df = pd.DataFrame(raw_values)

    # Ensure timestamp is DateTime; replace invalid ones with current UTC time
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df["timestamp"] = df["timestamp"].fillna(pd.Timestamp.utcnow())
    else:
        df["timestamp"] = pd.Timestamp.utcnow()

    # Preprocess pollutants
    df_cleaned = preprocess_pollutants(df.copy())
    df_cleaned = df_cleaned.reset_index(drop=True)  # Keep alignment with raw_values

    batch = db.batch()
    for idx, doc_ref in enumerate(doc_refs):
        data = raw_values[idx]
        general_aqi = 0

        # Use cleaned timestamp if original is missing
        ts = data.get("timestamp")
        if ts is None:
            ts = df_cleaned["timestamp"].iloc[idx]

        doc_data = {
            "timestamp": ts,
            "humidity": df_cleaned["humidity"].iloc[idx],
            "temperature": df_cleaned["temperature"].iloc[idx]
        }

        # Add pollutants and AQI
        for p in POLLUTANTS:
            val = df_cleaned[p].iloc[idx]
            doc_data[p] = val
            aqi_val = calculate_aqi(val, AQI_BREAKPOINTS[p])
            doc_data[f"aqi_{p}"] = aqi_val
            general_aqi = max(general_aqi, aqi_val)

        doc_data["general_aqi"] = general_aqi
        doc_data["aqi_category"] = categorize_aqi(general_aqi)

        batch.set(db.collection(f"sensors/{sensor_id}/cleaningData").document(doc_ref.id), doc_data)

    batch.commit()

    # Update last processed document
    last_doc_id = doc_refs[-1].id
    status_ref.set({"lastDocId": last_doc_id})

    return f"Batch processed up to: {last_doc_id}"
