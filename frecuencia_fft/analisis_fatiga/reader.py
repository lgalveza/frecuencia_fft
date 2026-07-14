import os
import numpy as np
import pandas as pd
from scipy.signal import detrend, butter, filtfilt, lfilter,welch, find_peaks,get_window
from scipy.fft import rfft, rfftfreq

def add_values_from_file(df, file_path,start_line=0, n=None, column_name=None):
    """
    Reads up to n numeric values from a file and adds them as a column to a DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        Existing DataFrame to add data to.
    file_path : str
        Path to the input file containing numeric values.
    n : int, optional
        Number of values to read (default: read all values in the file).
    column_name : str, optional
        Name of the new column (default: uses file name).

    Returns
    -------
    df : pandas.DataFrame
        Updated DataFrame with the new column added.
    """
    # Load numeric data starting from line 18
    try:
        values = np.loadtxt(file_path, skiprows=start_line)
    except Exception as e:
        raise ValueError(f"Error reading file '{file_path}': {e}") from e    
    # If file has multiple columns, flatten to one column
    if values.ndim > 1:
        values = values.flatten()

    # Limit to n values if specified
    if n is not None:
        values = values[:n]

    # Create a default column name
    if column_name is None:
        column_name = os.path.basename(file_path).split('.')[0]

    # Ensure DataFrame has enough rows
    if len(df) < len(values):
        df = df.reindex(range(len(values)))

    # Add the new data column
    df[column_name] = np.nan
    df.loc[:len(values)-1, column_name] = values

    return df

def detrend_dataframe(df, inplace=False, detrend_type='constant'):
    """
    Removes the trend (mean or linear) from all numeric columns in a DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        Original DataFrame with numeric signals.
    inplace : bool, optional
        If True, modifies the existing DataFrame.
        If False, returns a new detrended copy. Default is False.
    type : {'constant', 'linear'}, optional
        Type of detrending to apply:
        - 'constant': removes only the mean (DC offset)
        - 'linear': removes best-fit linear trend

    Returns
    -------
    pandas.DataFrame
        Detrended DataFrame (same columns and index as input)
    """
    # Select numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    if inplace:
        target_df = df
    else:
        target_df = df.copy()

    for col in numeric_cols:
        target_df[col] = detrend(df[col].values, type=detrend_type)

    return target_df

def butter_filter_df(df, Fs, N, f1='NO', f2='NO', nophase=0, izero=0):
    """
    Apply a Butterworth filter to all numeric columns in a pandas DataFrame.
    Translated from MATLAB logic.

    Parameters
    ----------
    df : pd.DataFrame
        Input signals (each column = one signal).
    Fs : float
        Sampling frequency [Hz].
    N : int
        Filter order.
    f1, f2 : float or 'NO'
        Cutoff frequencies [Hz], or 'NO' for none.
    nophase : int, optional
        0 = zero-phase filtering (filtfilt), 1 = forward-only filtering (lfilter).
    izero : int, optional
        If 1, pad signal with zeros on both sides before filtering.

    Returns
    -------
    df_filtered : pd.DataFrame
        Filtered DataFrame (same index and columns as input).
    """

    # Select only numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    ac = df[numeric_cols].to_numpy()

    # Ensure 2D array (samples x channels)
    ac = np.atleast_2d(ac)
    if ac.shape[0] < ac.shape[1]:
        ac = ac.T

    # --- Choose filter type
    if f1 == 'NO' and f2 != 'NO':         # lowpass
        w = f2 / (Fs / 2)
        b, a = butter(N, w, btype='lowpass')
    elif f1 != 'NO' and f2 == 'NO':       # highpass
        w = f1 / (Fs / 2)
        b, a = butter(N, w, btype='highpass')
    elif f1 != 'NO' and f2 != 'NO':       # bandpass
        w = [f1 / (Fs / 2), f2 / (Fs / 2)]
        b, a = butter(N, w, btype='bandpass')
    else:
        return df.copy()  # no filter applied

    # --- Optional zero padding
    if izero == 1:
        nfi = len(b) * 10
        pad = np.zeros((nfi, ac.shape[1]))
        ac = np.vstack([pad, ac, pad])
    else:
        nfi = 0

    # --- Filtering
    filtered = np.zeros_like(ac)
    for i in range(ac.shape[1]):
        if nophase == 0:
            filtered[:, i] = filtfilt(b, a, ac[:, i])
        else:
            filtered[:, i] = lfilter(b, a, ac[:, i])

    # --- Remove padding if applied
    if izero == 1:
        filtered = filtered[nfi:-nfi, :]

    # --- Return as DataFrame with same structure
    df_filtered = df.copy()
    df_filtered[numeric_cols] = filtered[:len(df), :]
    return df_filtered


def pwelch_df(df, Fs, nperseg=None, window='hann', noverlap=None):
    """
    Python equivalent of MATLAB's pwelch() for pandas DataFrames.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame where each column is a signal (numeric only).
    Fs : float
        Sampling frequency [Hz].
    nperseg : int, optional
        Segment length (default: 256 like MATLAB).
    window : str or array_like, optional
        Window type (default: 'hann').
    noverlap : int, optional
        Number of points to overlap between segments.
    plot : bool, optional
        If True, plot the PSD.
    avg : bool, optional
        If True, average all PSDs into one curve.

    Returns
    -------
    f : ndarray
        Frequency array [Hz].
    psd_dict : dict
        Dictionary with column names as keys and PSD arrays as values.
    """

    # Keep only numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    psd_dict = {}

    if nperseg is None:
        nperseg = 256

    # Compute PSD for each column
    for col in numeric_cols:
        signal = df[col].dropna().values
        f, Pxx = welch(signal, fs=Fs, window=window,
                       nperseg=nperseg, noverlap=noverlap,
                       scaling='density')
        psd_dict[col] = Pxx
    return f, psd_dict


def analyze_fft_dataframe(df, Fs, T_ventana_seg=None, T_tr_seg=None, n_peaks=3):
    """
    Process a DataFrame of signals, compute FFT, and perform peak picking.

    Parameters
    ----------
    df : pandas.DataFrame
        Each column is a signal (e.g., accelerometer channels).
    Fs : float
        Sampling frequency [Hz].
    carpeta_rutinas : str, optional
        Folder with auxiliary routines (added to sys.path).
    T_ventana_seg, T_tr_seg : float, optional
        Window and overlap durations [s]. Used for info/logging only.
    n_peaks : int
        Number of dominant frequency peaks to extract per signal.
    plot : bool
        Plot each FFT with identified peaks.

    Returns
    -------
    results : dict
        Contains:
            - "frequencies": Frequency vector.
            - "spectra": FFT amplitude spectra (DataFrame).
            - "peaks": DataFrame with dominant frequencies and amplitudes.
    """
    # === FFT COMPUTATION FOR EACH COLUMN ===
    N = len(df)
    f = rfftfreq(N, 1 / Fs)
    spectra = {}

    for col in df.columns:
        signal = df[col].values
        fft_vals = np.abs(rfft(signal)) / N  # amplitude spectrum
        spectra[col] = fft_vals

    spectra_df = pd.DataFrame(spectra, index=f)

    # === PEAK PICKING ===
    peak_data = {}
    for col in df.columns:
        fft_vals = spectra_df[col].values
        peaks, _ = find_peaks(fft_vals, height=np.mean(fft_vals)*1.5)
        sorted_peaks = peaks[np.argsort(fft_vals[peaks])[::-1]]  # sort by amplitude
        top_peaks = sorted_peaks[:n_peaks]

        peak_freqs = f[top_peaks]
        peak_amps = fft_vals[top_peaks]

        peak_data[col] = {
            "peak_freqs": peak_freqs,
            "peak_amps": peak_amps
        }
    # === LOG INFO ===
    if T_ventana_seg and T_tr_seg:
        Npv = int(T_ventana_seg * Fs)
        Nptr = int(T_tr_seg * Fs)
        Ntotal = N
        Nventanas = int((Ntotal - Nptr) / (Npv - Nptr))
        print(f"[INFO] Window samples: {Npv}, Overlap: {Nptr}, Total: {Ntotal}, Windows: {Nventanas}")

    return {
        "frequencies": f,
        "spectra": spectra_df,
        "peaks": pd.DataFrame({
            col: [peak_data[col]["peak_freqs"], peak_data[col]["peak_amps"]]
            for col in df.columns
        }, index=["peak_freqs", "peak_amps"])
    }
def welch_fft_segments_df(df, Fs, nperseg=256, noverlap=128, window='hann'):
    """
    Compute FFTs of each segment (Welch style) for multiple signals in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Time-domain signals. Each column is a separate signal.
    Fs : float
        Sampling frequency.
    nperseg : int
        Segment length.
    noverlap : int
        Overlap between segments.
    window : str or array-like
        Window type or array.

    Returns
    -------
    freqs : array
        Frequency vector for the FFTs.
    fft_segments : array, shape (n_segments, n_freqs, n_signals)
        FFT of each segment for each signal.
    columns : list
        List of DataFrame column names (signals).
    """

    # Convert DataFrame to numpy array
    x = df.values
    n_samples, n_signals = x.shape

    step = nperseg - noverlap
    n_segments = (n_samples - noverlap) // step

    # Window
    if isinstance(window, str):
        win = get_window(window, nperseg)
    else:
        win = np.array(window)

    fft_segments = np.zeros((n_segments, nperseg//2 + 1, n_signals), dtype=complex)

    for i in range(n_segments):
        start = i * step
        segment = x[start:start+nperseg, :]
        if segment.shape[0] < nperseg:
            segment = np.pad(segment, ((0, nperseg-segment.shape[0]), (0,0)))

        segment_win = segment * win[:, None]
        fft_segments[i, :, :] = np.fft.rfft(segment_win, axis=0)

    freqs = np.fft.rfftfreq(nperseg, 1/Fs)
    return freqs, fft_segments, df.columns.tolist()

def welch_fft_segments_df_peaks(df, Fs, nperseg=256, noverlap=128, window='hann',
                          peak_height=0.1, peak_prominence=None, max_peaks=5):
    """
    Compute FFTs of each segment (Welch style) for multiple signals in a DataFrame,
    and detect peaks in the average FFT magnitude.

    Parameters
    ----------
    df : pd.DataFrame
        Time-domain signals. Each column is a separate signal.
    Fs : float
        Sampling frequency.
    nperseg : int, optional
        Segment length.
    noverlap : int, optional
        Overlap between segments.
    window : str or array-like, optional
        Window type or array.
    peak_height : float, optional
        Minimum height of peaks to detect (passed to find_peaks).
    peak_prominence : float, optional
        Minimum prominence of peaks to detect.
    max_peaks : int, optional
        Maximum number of peaks to return per signal.

    Returns
    -------
    freqs : np.ndarray
        Frequency vector for the FFTs.
    fft_segments : np.ndarray
        Complex FFT of each segment (n_segments, n_freqs, n_signals).
    peak_info : dict
        Dictionary with detected peak frequencies and magnitudes for each signal.
        Example: {'Signal1': {'freqs': [...], 'mags': [...]}, ...}
    columns : list
        List of DataFrame column names (signals).
    """

    x = df.values
    n_samples, n_signals = x.shape

    step = nperseg - noverlap
    n_segments = (n_samples - noverlap) // step

    # Window
    win = get_window(window, nperseg) if isinstance(window, str) else np.array(window)

    fft_segments = np.zeros((n_segments, nperseg//2 + 1, n_signals), dtype=complex)

    for i in range(n_segments):
        start = i * step
        segment = x[start:start+nperseg, :]
        if segment.shape[0] < nperseg:
            segment = np.pad(segment, ((0, nperseg-segment.shape[0]), (0,0)))
        segment_win = segment * win[:, None]
        fft_segments[i, :, :] = np.fft.rfft(segment_win, axis=0)

    freqs = np.fft.rfftfreq(nperseg, 1/Fs)

    # --- Peak picking ---
    peak_info = {}
    for i, col in enumerate(df.columns):
        # Average magnitude across all segments
        avg_mag = np.mean(np.abs(fft_segments[:, :, i]), axis=0)

        peaks, props = find_peaks(avg_mag,
                                  height=peak_height,
                                  prominence=peak_prominence)

        # Sort peaks by height and keep top N
        if len(peaks) > 0:
            top_idx = np.argsort(props["peak_heights"])[::-1][:max_peaks]
            peaks = peaks[top_idx]
            freqs_peaks = freqs[peaks]
            mags_peaks = props["peak_heights"][top_idx]
        else:
            freqs_peaks, mags_peaks = [], []

        peak_info[col] = {
            "freqs": freqs_peaks,
            "mags": mags_peaks
        }

    return freqs, fft_segments, peak_info, df.columns.tolist()