"""
Acceleration Feature Extraction Pipeline  (v2 — with filtering)
================================================================
Flujo por canal:
  1. Señal CRUDA  → features "raw" (kurtosis, skewness, mean, energy global)
  2. High-pass    → elimina DC / deriva de baja frecuencia
  3. Pasa-banda   → zona de interés (rodamientos, engranajes)
  4. Señal filtrada → features estadísticas, temporales y espectrales completas
  5. Envelope     → demodulación para detección temprana de fallas de rodamiento
 
Salida:
    features_output.parquet / .csv  — una fila por archivo
"""
 
import os
import glob
import warnings
import numpy as np
import pandas as pd
from scipy import stats, signal as scipy_signal
from scipy.fft import rfft, rfftfreq
 
warnings.filterwarnings("ignore")
 
# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIGURACIÓN  — ajusta estos valores antes de correr
# ═══════════════════════════════════════════════════════════════════════════════
DATA_DIR      = r"C:\Proyectos\0_data\Data_E7\apilador_monitoreo\dxd_processed"
OUTPUT_DIR    = DATA_DIR   # carpeta de salida (puede ser distinta)
 
SAMPLING_RATE = None       # Hz — pon el valor si lo conoces (ej. 1000). None = auto-detectar
ACCEL_COLS    = None       # ej. ["acc_x","acc_y","acc_z"]. None = auto-detectar
TIMESTAMP_COL = None       # nombre de la columna de tiempo. None = auto-detectar
 
# ── Parámetros de filtrado ─────────────────────────────────────────────────────
HP_CUTOFF   = 2.0          # Hz  — high-pass: elimina DC y deriva (<2 Hz)
BP_LOW      = 10.0         # Hz  — pasa-banda inferior
BP_HIGH     = None         # Hz  — pasa-banda superior (None = fs/2 - margen)
FILTER_ORDER = 4           # orden del filtro Butterworth
 
# ── Envelope (demodulación AM) ─────────────────────────────────────────────────
ENV_BP_LOW  = 500.0        # Hz  — banda de resonancia estructural (ajusta según tu sensor)
ENV_BP_HIGH = None         # Hz  — None = nyquist - 10%
# ═══════════════════════════════════════════════════════════════════════════════
 
# ── Extracción de features ─────────────────────────────────────────────────────
 
def statistical_features(x):
    """Original function to extract features from a 1D array."""
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {}
    f = {}
    f["mean"]           = np.mean(x)
    f["std"]            = np.std(x)
    f["var"]            = np.var(x)
    f["min"]            = np.min(x)
    f["max"]            = np.max(x)
    f["range"]          = np.ptp(x)
    f["median"]         = np.median(x)
    f["iqr"]            = stats.iqr(x)
    f["skewness"]       = stats.skew(x)
    f["kurtosis"]       = stats.kurtosis(x)   # exceso: 0 = normal
    f["rms"]            = np.sqrt(np.mean(x**2))
    f["peak"]           = np.max(np.abs(x))
    f["crest_factor"]   = f["peak"] / (f["rms"] + 1e-12)
    f["p5"]             = np.percentile(x, 5)
    f["p25"]            = np.percentile(x, 25)
    f["p75"]            = np.percentile(x, 75)
    f["p95"]            = np.percentile(x, 95)
    f["energy"]         = np.sum(x**2)
    f["abs_mean"]       = np.mean(np.abs(x))
    f["zero_crossings"] = int(np.sum(np.diff(np.sign(x)) != 0))
    return f

def extract_rolling_features(x, time_array=None, window_len=None, window_time=None, step=1):
    """
    Extracts statistical features over a sliding window.
    
    Parameters:
    * x: 1D numpy array of the signal.
    * time_array: 1D numpy array of timestamps (required if using window_time).
    * window_len: Integer, number of samples in the window.
    * window_time: Float, duration of the window in time units (requires time_array).
    * step: Integer or Float, how much the window shifts forward (samples or time units).
    
    Returns:
    * pandas.DataFrame containing the features for each window.
    """
    features_list = []
    
    # ---------------------------------------------------------
    # Scenario 1: Time-based window
    # ---------------------------------------------------------
    if window_time is not None:
        if time_array is None:
            raise ValueError("time_array must be provided to use window_time.")
            
        current_time = time_array[0]
        end_time = time_array[-1]
        
        while current_time + window_time <= end_time:
            # Create a boolean mask for the current time window
            mask = (time_array >= current_time) & (time_array < current_time + window_time)
            window_data = x[mask]
            
            if len(window_data) > 0:
                features = statistical_features(window_data)
                features["window_start"] = current_time # Track where this window occurred
                features_list.append(features)
                
            current_time += step  # Move forward by 'step' time units
            
    # ---------------------------------------------------------
    # Scenario 2: Sample-length based window
    # ---------------------------------------------------------
    elif window_len is not None:
        n_samples = len(x)
        # Ensure step is an integer for array slicing
        step = int(step) 
        
        for i in range(0, n_samples - window_len + 1, step):
            window_data = x[i : i + window_len]
            
            features = statistical_features(window_data)
            features["window_start_idx"] = i # Track the starting index
            features_list.append(features)
            
    else:
        raise ValueError("You must provide either window_len or window_time.")
        
    return pd.DataFrame(features_list)

def raw_only_features(x):
    """Features que tienen sentido SOLO sobre la señal cruda (con DC)."""
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {}
    f = {}
    f["raw_mean"]     = np.mean(x)          # offset DC / gravedad
    f["raw_energy"]   = np.sum(x**2)        # energía broadband total
    f["raw_skewness"] = stats.skew(x)       # asimetría global
    f["raw_kurtosis"] = stats.kurtosis(x)   # impulsividad sin filtrar
    f["raw_peak"]     = np.max(np.abs(x))
    f["raw_rms"]      = np.sqrt(np.mean(x**2))
    f["raw_crest_factor"] = f["raw_peak"] / (f["raw_rms"] + 1e-12)
    return f
 
 
def temporal_features(x, fs=None):
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return {}
    f = {}
    dx = np.diff(x)
    f["mean_abs_diff"]      = np.mean(np.abs(dx))
    f["max_abs_diff"]       = np.max(np.abs(dx))
    f["std_diff"]           = np.std(dx)
    f["activity"]           = np.var(x)
    mobility_num = np.var(dx)
    f["hjorth_mobility"]    = np.sqrt(mobility_num / (np.var(x) + 1e-12))
    if len(x) > 2:
        ddx = np.diff(dx)
        f["hjorth_complexity"] = (
            np.sqrt(np.var(ddx) / (mobility_num + 1e-12))
            / (f["hjorth_mobility"] + 1e-12)
        )
    corr = np.corrcoef(x[:-1], x[1:])[0, 1]
    f["autocorr_lag1"] = corr if np.isfinite(corr) else 0.0
    if fs and len(x) > int(fs):
        lag = int(fs)
        corr_fs = np.corrcoef(x[:-lag], x[lag:])[0, 1]
        f["autocorr_lag_fs"] = corr_fs if np.isfinite(corr_fs) else 0.0
    f["n_samples"] = len(x)
    if fs:
        f["duration_s"] = len(x) / fs
    peaks, _   = scipy_signal.find_peaks(x)
    valleys, _ = scipy_signal.find_peaks(-x)
    f["n_peaks"]   = len(peaks)
    f["n_valleys"] = len(valleys)
    if len(peaks) > 1 and fs:
        f["mean_peak_interval_s"] = np.mean(np.diff(peaks)) / fs
    return f
 
 
def spectral_features(x, fs):
    x = x[np.isfinite(x)]
    if len(x) < 4 or fs is None or fs <= 0:
        return {}
    f = {}
    N   = len(x)
    win = np.hanning(N)
    fft_vals = rfft(x * win)
    freqs    = rfftfreq(N, d=1.0 / fs)
    psd      = (np.abs(fft_vals) ** 2) / (N * fs)
    psd[1:-1] *= 2
    total_power = np.sum(psd) + 1e-12
 
    dom_idx = np.argmax(psd)
    f["dominant_freq_hz"]    = freqs[dom_idx]
    f["dominant_freq_power"] = psd[dom_idx]
    f["spectral_centroid"]   = np.sum(freqs * psd) / total_power
    f["spectral_bandwidth"]  = np.sqrt(
        np.sum(((freqs - f["spectral_centroid"]) ** 2) * psd) / total_power
    )
    psd_norm = psd / total_power
    psd_norm = psd_norm[psd_norm > 0]
    f["spectral_entropy"] = -np.sum(psd_norm * np.log2(psd_norm))
    cumsum = np.cumsum(psd)
    rolloff_idx = np.searchsorted(cumsum, 0.85 * total_power)
    f["spectral_rolloff_85"] = freqs[min(rolloff_idx, len(freqs) - 1)]
    nyq = fs / 2.0
    bands = {
        "vlf": (0.0,   min(0.5,  nyq)),
        "lf":  (0.5,   min(5.0,  nyq)),
        "mf":  (5.0,   min(20.0, nyq)),
        "hf":  (20.0,  min(50.0, nyq)),
        "vhf": (50.0,  nyq),
    }
    for band_name, (f_lo, f_hi) in bands.items():
        if f_lo >= nyq:
            continue
        mask = (freqs >= f_lo) & (freqs < f_hi)
        f[f"band_power_{band_name}"] = np.sum(psd[mask])
        f[f"band_frac_{band_name}"]  = np.sum(psd[mask]) / total_power
    geo_mean  = np.exp(np.mean(np.log(psd + 1e-20)))
    f["spectral_flatness"] = geo_mean / (np.mean(psd) + 1e-12)
    return f
 
 
def envelope_features(x_env , fs):
    """Features sobre la señal envolvente (demodulación AM)."""
    f = {}
    f.update(statistical_features(x_env))
    if fs:
        f.update(spectral_features(x_env, fs))
    return f
 