
import pandas as pd
import numpy as np
from scipy.signal import welch, find_peaks,csd,spectrogram,get_window,coherence
from scipy.fft import fft, fftfreq,rfftfreq,rfft
from scipy.linalg import svd


def compute_coherence(sig1, sig2, fs, window_len, overlap, max_freq=20):
    """
    Computes and plots the magnitude squared coherence between two signals.
    Matches the visual style of the provided reference image.
    """
    # 1. Compute Coherence
    f_coh, Cxy = coherence(
        sig1, sig2,
        fs=fs,
        window='hann',
        nperseg=window_len,
        noverlap=overlap
    )
    
    # Filter for max_freq
    freq_mask = f_coh <= max_freq
    f_coh_filtered = f_coh[freq_mask]
    Cxy_filtered = Cxy[freq_mask]
    return f_coh_filtered, Cxy_filtered

def compute_snr(Cxy):
    """
    Computes and plots the Coherence-based SNR, identifying peaks above the noise threshold.
    """
    # 1. Compute SNR
    # Add a tiny epsilon to the denominator to prevent division by zero if Coherence == 1.0
    eps = np.finfo(float).eps
    snr = Cxy / (1.0 - Cxy + eps)
    
    # 2. Find Peaks (Only looking for peaks where SNR > 1, meaning Signal > Noise)
    peaks, _ = find_peaks(snr, height=1.0)
    
    return snr, peaks

def ffta_df(df: pd.DataFrame, Fs: float, columns: list = None) -> pd.DataFrame:
    cols = columns if columns is not None else df.columns
    y = df[cols].to_numpy()

    if y.ndim == 1:
        y = y[:, None]

    N = len(y)
    Y = np.fft.rfft(y, axis=0)
    amp = np.abs(Y) / N
    amp[1:-1] *= 2

    f = np.fft.rfftfreq(N, d=1.0 / Fs)

    result = pd.DataFrame(amp, index=f, columns=cols)
    result.index.name = "frequency_Hz"

    return result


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

def compute_and_plot_fft(signal_data, fs, max_freq=20):
    """
    Computes the FFT of a 1D signal and saves the frequency spectrum plot.
    
    Returns:
        xf (np.array): The positive frequencies.
        mag (np.array): The normalized magnitude of the FFT.
    """
    # 1. Setup variables
    N = len(signal_data)
    T = 1.0 / fs
    
    # 2. Compute FFT
    # Subtracting the mean removes the DC offset (0 Hz peak) which can skew the plot
    signal_centered = signal_data - np.mean(signal_data)
    yf = fft(signal_centered)
    xf = fftfreq(N, T)
    
    # 3. Extract positive frequencies and normalize the magnitude
    xf_pos = xf[:N//2]
    mag = 2.0 / N * np.abs(yf[:N//2])
    
    # Filter to only return and plot up to max_freq
    freq_mask = xf_pos <= max_freq
    xf_filtered = xf_pos[freq_mask]
    mag_filtered = mag[freq_mask]
    return xf_filtered, mag_filtered

def compute_spectrogram(cols,df_direction,Fs,window_len,overlap, window):
    """_summary_

    Args:
        cols (_type_): _description_
        df_direction (_type_): _description_
        Fs (_type_): _description_
        window_len (_type_): _description_
        overlap (_type_): _description_
        window (_type_): _description_

    Returns:
        _type_: _description_
    """
    
    # Select the first sensor in the list to represent this direction
    # (Alternatively, use the mean: signal_data = df_direction.mean(axis=1).values)
    rep_sensor = cols[0]
    signal_data = df_direction[rep_sensor].values
    
    # Calculate spectrogram using the same windowing parameters as your PSD
    f_spec, t_spec, Sxx = spectrogram(
        signal_data, 
        fs=Fs,
        nperseg=window_len, 
        noverlap=overlap,
        window=window
    )
    return f_spec, t_spec, Sxx
# ══════════════════════════════════════════════════════════════
# 1. cross-PSD matrix
# ══════════════════════════════════════════════════════════════

def compute_cpsd_matrix(data, fs, nperseg=None, noverlap=None, window='hann'):
    """
    Compute the cross-PSD matrix Gyy(f) for all sensor pairs.

    Gyy is an (n_sensors × n_sensors) matrix at each frequency line.
    The diagonal contains auto-PSDs; off-diagonals are cross-PSDs.

    Parameters
    ----------.
    data     : ndarray (n_sensors, N)
    fs       : float   Sampling frequency [Hz]
    nperseg  : int     Segment length for Welch method (default: N/8)
    noverlap : int     Overlap samples (default: nperseg//2)
    window   : str     Window function

    Returns
    -------
    freqs : ndarray (nf,)              Frequency vector [Hz]
    Gyy   : ndarray (nf, n, n) complex Cross-PSD matrix
    """
    # Convert DataFrame → NumPy (transpose to shape: n_sensors x N)
    data = data.to_numpy().T
    # cols = data.columns.tolist()

    n, N = data.shape

    if nperseg is None:
        nperseg = N // 8
    if noverlap is None:
        noverlap = nperseg // 2

    # Get frequency vector from a test call
    freqs, _ = welch(data[0], fs, nperseg=nperseg,
                            noverlap=noverlap, window=window)
    nf = len(freqs)

    Gyy = np.zeros((nf, n, n), dtype=complex)
    for i in range(n):
        for j in range(n):
            if i <= j:
                f, Pij = csd(data[i], data[j], fs,
                                nperseg=nperseg,
                                noverlap=noverlap,
                                window=window)
                Gyy[:, i, j] = Pij
                Gyy[:, j, i] = np.conj(Pij)   # Hermitian symmetry

    return freqs, Gyy

# ══════════════════════════════════════════════════════════════
# 2. PEAK PICKING (PP) — simplest method
# ══════════════════════════════════════════════════════════════

def peak_picking(freqs, Gyy, n_peaks=5, min_freq=0.5, prominence=0.5, min_distance_hz=0.5):
    """
    Identify natural frequencies from peaks in the averaged auto-PSD.

    Parameters
    ----------
    freqs           : ndarray  Frequency vector [Hz]
    Gyy             : ndarray  Cross-PSD matrix (nf, n, n)
    n_peaks         : int      Max number of peaks to return
    min_freq        : float    Ignore frequencies below this [Hz]
    prominence      : float    Minimum peak prominence [dB]
    min_distance_hz : float    Minimum separation between peaks [Hz]

    Returns
    -------
    peak_freqs : ndarray  Detected natural frequencies [Hz]
    avg_psd_db : ndarray  Averaged auto-PSD in dB (full vector)
    mask       : ndarray  Boolean mask for frequencies >= min_freq
    """
    avg_psd    = np.mean(np.real(np.diagonal(Gyy, axis1=1, axis2=2)), axis=1)
    avg_psd_db = 10 * np.log10(avg_psd + 1e-30)

    mask     = freqs >= min_freq
    f_masked = freqs[mask]
    p_masked = avg_psd_db[mask]

    # Convert min distance from Hz to samples
    df           = freqs[1] - freqs[0]
    min_dist_pts = max(1, int(min_distance_hz / df))

    peaks_idx, props = find_peaks(
        p_masked,
        prominence=prominence,
        distance=min_dist_pts       # <-- new
    )

    if len(peaks_idx) > n_peaks:
        prom_order = np.argsort(props['prominences'])[::-1]
        peaks_idx  = peaks_idx[prom_order[:n_peaks]]

    peaks_idx_sorted = np.sort(peaks_idx)
    peak_freqs       = f_masked[peaks_idx_sorted]

    return peak_freqs, avg_psd_db, mask
# ══════════════════════════════════════════════════════════════
# 3. FREQUENCY DOMAIN DECOMPOSITION (FDD)
# ══════════════════════════════════════════════════════════════

def fdd(freqs, Gyy, n_modes=None):
    """
    Perform FDD: SVD of Gyy at every frequency line.

    The first singular value curve shows peaks at natural frequencies.
    The corresponding first singular vector is the mode shape estimate.

    Parameters
    ----------
    freqs  : ndarray (nf,)
    Gyy    : ndarray (nf, n, n)
    n_modes: int  Number of singular value curves to keep (default: n)

    Returns
    -------
    s1     : ndarray (nf,)     First singular value (main SV curve)
    sv_all : ndarray (nf, n)   All singular values
    U1     : ndarray (nf, n)   First left singular vectors (mode shape estimates)
    """
    nf, n, _ = Gyy.shape
    if n_modes is None:
        n_modes = n

    sv_all = np.zeros((nf, n))
    U1     = np.zeros((nf, n), dtype=complex)

    for k in range(nf):
        U, s, Vh = svd(Gyy[k])
        sv_all[k] = s
        U1[k]     = U[:, 0]    # first left singular vector

    s1 = sv_all[:, 0]
    return s1, sv_all, U1


def fdd_identify_modes(freqs, s1, sv_all, U1, n_modes=3,
                       min_freq=0.5, prominence=0.3, min_distance_hz=0.5):
    """
    Find peaks in the first SV curve and extract mode shapes.

    Parameters
    ----------
    freqs           : ndarray  Frequency vector [Hz]
    s1              : ndarray  First singular values (nf,)
    sv_all          : ndarray  All singular values (nf, n)
    U1              : ndarray  First singular vectors (nf, n)
    n_modes         : int      Number of modes to extract
    min_freq        : float    Ignore frequencies below this [Hz]
    prominence      : float    Minimum peak prominence [dB]
    min_distance_hz : float    Minimum separation between peaks [Hz]

    Returns
    -------
    modal_freq   : ndarray (n_modes,)    Natural frequencies [Hz]
    mode_shapes  : ndarray (n, n_modes)  Mode shape matrix
    peak_indices : ndarray (n_modes,)    Frequency indices of peaks
    """
    s1_db = 10 * np.log10(s1 + 1e-30)
    mask  = freqs >= min_freq

    f_m  = freqs[mask]
    s1_m = s1_db[mask]

    df           = freqs[1] - freqs[0]
    min_dist_pts = max(1, int(min_distance_hz / df))

    peaks_idx, props = find_peaks(
        s1_m,
        prominence=prominence,
        distance=min_dist_pts       # <-- new
    )

    if len(peaks_idx) == 0:
        raise ValueError("No peaks found. Try lowering 'prominence' or 'min_distance_hz'.")

    order     = np.argsort(props['prominences'])[::-1]
    top_peaks = np.sort(peaks_idx[order[:n_modes]])

    full_mask_idx = np.where(mask)[0]
    peak_indices  = full_mask_idx[top_peaks]

    modal_freq  = freqs[peak_indices]
    n_sensors   = U1.shape[1]
    mode_shapes = np.zeros((n_sensors, n_modes))

    for m, ki in enumerate(peak_indices):
        phi = np.real(U1[ki])
        phi /= phi[np.argmax(np.abs(phi))]
        mode_shapes[:, m] = phi

    return modal_freq, mode_shapes, peak_indices

# ══════════════════════════════════════════════════════════════
# 4. ENHANCED FDD (EFDD) — adds damping estimation
# ══════════════════════════════════════════════════════════════

def efdd_damping(freqs, s1, U1, peak_indices, mac_threshold=0.7):
    """
    Estimate damping ratios using the EFDD technique:
        1. Isolate a frequency band around each peak using MAC criterion.
        2. Reconstruct the SDOF correlation function via IFFT.
        3. Fit an exponential decay to extract damping.

    Parameters
    ----------
    freqs         : ndarray (nf,)
    s1            : ndarray (nf,)   First singular values (linear scale)
    U1            : ndarray (nf, n) First singular vectors
    peak_indices  : ndarray (n_modes,)
    mac_threshold : float  Minimum MAC value to include a frequency line

    Returns
    -------
    damping : ndarray (n_modes,)  Estimated damping ratios
    """
    damping = np.zeros(len(peak_indices))

    for m, ki in enumerate(peak_indices):
        phi_peak = U1[ki]

        # --- Find frequency band via MAC ---
        band_mask = np.zeros(len(freqs), dtype=bool)
        for k in range(len(freqs)):
            u = U1[k]
            mac_val = (np.abs(np.dot(np.conj(phi_peak), u))**2 /
                       (np.dot(np.conj(phi_peak), phi_peak).real *
                        np.dot(np.conj(u), u).real + 1e-30))
            if mac_val >= mac_threshold:
                band_mask[k] = True

        # Reconstruct SDOF spectral density in band
        G_sdof = np.zeros(len(freqs))
        G_sdof[band_mask] = s1[band_mask]

        # --- IFFT to get autocorrelation function (free-decay estimate) ---
        corr = np.fft.irfft(G_sdof)
        corr = corr[:len(corr)//2]    # keep positive lags only

        # Find peaks of the autocorrelation (zero-crossing method)
        peaks_c, _ =  find_peaks(np.abs(corr))
        if len(peaks_c) < 3:
            damping[m] = np.nan
            continue

        # Fit log-decrement on the envelope (log of peak amplitudes vs time)
        dt       = 1.0 / (2 * freqs[-1])   # time step from freq resolution
        t_peaks  = peaks_c * dt
        log_env  = np.log(np.abs(corr[peaks_c]) + 1e-30)

        # Linear regression: log_env = log(A) - zeta*wn*t
        coeffs   = np.polyfit(t_peaks, log_env, 1)
        wn_est   = 2 * np.pi * freqs[ki]
        damping[m] = np.clip(-coeffs[0] / wn_est, 0.001, 0.20)

    return damping

# ══════════════════════════════════════════════════════════════
# 5. MAC (Modal Assurance Criterion) — validate mode shapes
# ══════════════════════════════════════════════════════════════
def mac_matrix(Phi1, Phi2):
    """
    Compute MAC matrix between two sets of mode shapes.
    MAC = 1.0 means identical; MAC = 0.0 means orthogonal.
    """
    n1 = Phi1.shape[1]
    n2 = Phi2.shape[1]
    mac = np.zeros((n1, n2))
    for i in range(n1):
        for j in range(n2):
            num   = np.abs(Phi1[:, i] @ Phi2[:, j])**2
            denom = (Phi1[:, i] @ Phi1[:, i]) * (Phi2[:, j] @ Phi2[:, j])
            mac[i, j] = num / (denom + 1e-30)
    return mac
# ══════════════════════════════════════════════════════════════
# 6. SAP2000 — load and compare
# ══════════════════════════════════════════════════════════════
def load_sap2000_modes(freq_csv, shapes_csv, sensor_joints, direction='UX', target_modes=None):
    """
    Load modal parameters exported from SAP2000.

    Parameters
    ----------
    freq_csv      : str   Path to exported Modal Periods and Frequencies table
    shapes_csv    : str   Path to exported Modal Displacements table
    sensor_joints : list  Joint names/IDs matching your sensor locations
                            e.g. ['Story1', 'Story2', 'Story3']
    direction     : str   Displacement direction to extract:
                            'UX', 'UY', 'UZ', 'RX', 'RY', 'RZ'
    target_modes  : list  Optional. A list specifying the exact modes to extract.
                            e.g. [1, 3, 5, 10] to load only those specific modes.

    Returns
    -------
    sap_freq        : ndarray (n_modes,)    Natural frequencies [Hz]
    sap_mode_shapes : ndarray (n_sensors, n_modes)  Mode shapes at sensor locations
    """
    # ── Frequencies ──────────────────────────────────────────
    df_freq = pd.read_excel(freq_csv, header=1)

    # Filter Frequencies by target_modes if provided
    if target_modes is not None:
        # Try to find a mode/stepnum column in the frequencies table
        mode_col_freq = next((c for c in df_freq.columns if 'mode' in c.lower() or 'stepnum' in c.lower()), None)
        
        if mode_col_freq:
            # Force to numeric to avoid text vs integer comparison errors
            df_freq[mode_col_freq] = pd.to_numeric(df_freq[mode_col_freq], errors='coerce')
            # Keep only rows where the mode number is in your target list
            df_freq = df_freq[df_freq[mode_col_freq].isin(target_modes)]
        else:
            # Fallback: assume rows are perfectly ordered (row 0 = Mode 1, row 1 = Mode 2, etc.)
            # Convert mode numbers to 0-based Python indices
            row_indices = [m - 1 for m in target_modes]
            df_freq = df_freq.iloc[row_indices]

    # SAP2000 column names vary by version — adjust if needed
    freq_col = next(c for c in df_freq.columns if 'freq' in c.lower() and 'circ' not in c.lower())
    sap_freq = df_freq[freq_col].values

    # ── Mode shapes ───────────────────────────────────────────
    df_shapes = pd.read_excel(shapes_csv, header=1)

    # Identify the mode column first so we can filter
    mode_col = next(c for c in df_shapes.columns if 'mode' in c.lower() or 'stepnum' in c.lower())

    # Force to numeric
    df_shapes[mode_col] = pd.to_numeric(df_shapes[mode_col], errors='coerce')

    # Filter Shapes by target_modes if provided
    if target_modes is not None:
        df_shapes = df_shapes[df_shapes[mode_col].isin(target_modes)]

    # Filter to only the joints where sensors were placed
    joint_col = next(c for c in df_shapes.columns if 'joint' in c.lower())
    df_sensor = df_shapes[df_shapes[joint_col].isin(sensor_joints)]

    # Pivot: rows = sensor joints, columns = mode numbers
    df_pivot  = df_sensor.pivot(index=joint_col, columns=mode_col, values=direction)

    # Reorder rows to match your sensor order
    df_pivot  = df_pivot.reindex(sensor_joints)
    sap_mode_shapes = df_pivot.values.astype(float)

    # Normalize: largest component = 1 (same convention as FDD output)
    for m in range(sap_mode_shapes.shape[1]):
        col   = sap_mode_shapes[:, m]
        idx   = np.argmax(np.abs(col))
        # Prevent division by zero
        if col[idx] != 0: 
            sap_mode_shapes[:, m] /= col[idx]

    print(f"Loaded {len(sap_freq)} modes from SAP2000")
    if target_modes:
        print(f"Extracted specific modes: {target_modes}")
    print(f"Sensor joints: {sensor_joints}")
    print(f"Frequencies: {sap_freq}")

    return sap_freq, sap_mode_shapes


def compare_sap2000_vs_fdd(modal_freq, mode_shapes, sap_freq, sap_mode_shapes):
    """
    Compare experimental (FDD) vs analytical (SAP2000) modal parameters.
    Prints frequency error table and computes MAC matrix.
    """
    n_exp = len(modal_freq)
    n_sap = len(sap_freq)
    n     = min(n_exp, n_sap)
    sap_freq=sap_freq[1:]

    print(f"\n{'='*68}")
    print("  Experimental (FDD) vs Analytical (SAP2000)")
    print(f"{'='*68}")
    print(f"  {'Mode':<6} {'SAP2000 [Hz]':>13} {'FDD [Hz]':>10} "
            f"{'Error [%]':>10}  Status")
    print(f"  {'-'*56}")

    for m in range(n):
        err    = (modal_freq[m] - sap_freq[m]) / sap_freq[m] * 100
        # Typical acceptance: < 10% frequency error, MAC > 0.8
        status = '✓ good' if abs(err) < 10 else '⚠ check model'
        print(f"  {m+1:<6} {sap_freq[m]:>13.4f} {modal_freq[m]:>10.4f} "
                f"{err:>9.1f}%  {status}")

    # MAC between FDD and SAP2000
    mac = mac_matrix(mode_shapes[:, :n], sap_mode_shapes[:, :n])

    print(f"\n  MAC matrix  (FDD rows vs SAP2000 columns)")
    print(f"  Diagonal > 0.8 = good shape correlation")
    print(f"  {'':6}", end='')
    for j in range(n):
        print(f"  SAP{j+1:>2}", end='')
    print()
    for i in range(n):
        print(f"  FDD{i+1:<3}", end='')
        for j in range(n):
            val  = mac[i, j]
            flag = '✓' if (i == j and val > 0.8) else ('⚠' if i == j else ' ')
            print(f"  {val:.3f}{flag}", end='')
        print()

    print(f"\n{'='*68}\n")
    return mac

def compute_fft_df(df, fs, max_freq=20):
    """
    Computes the normalized FFT for all columns in a DataFrame.
    
    Returns:
        pd.DataFrame: A DataFrame with 'Frequency_Hz' as index and FFT magnitudes as columns.
    """
    N = len(df)
    T = 1.0 / fs
    xf = fftfreq(N, T)
    xf_pos = xf[:N//2]
    
    # Filter frequencies early
    freq_mask = xf_pos <= max_freq
    xf_filtered = xf_pos[freq_mask]
    
    fft_results = {}
    
    # Iterate through every sensor column
    for sensor_name in df.columns:
        signal_data = df[sensor_name].values
        
        # Remove DC offset
        signal_centered = signal_data - np.mean(signal_data)
        yf = fft(signal_centered)
        
        # Normalize magnitude
        mag = 2.0 / N * np.abs(yf[:N//2])
        fft_results[sensor_name] = mag[freq_mask]
        
    # Convert to DataFrame
    df_fft = pd.DataFrame(fft_results, index=xf_filtered)
    df_fft.index.name = 'Frequency_Hz'
    
    return df_fft

def compute_spectrogram_df(signal_data, fs, window_len, overlap, window='hann', max_freq=20):
    """
    Computes the spectrogram of a 1D signal and returns a DataFrame.
    
    Returns:
        pd.DataFrame: Index = Frequencies (Hz), Columns = Time (sec), Values = Power (Sxx).
    """
    # 1. Calculate spectrogram
    f_spec, t_spec, Sxx = spectrogram(
        signal_data, 
        fs=fs, 
        nperseg=window_len, 
        noverlap=overlap,
        window=window
    )
    
    # 2. Filter data up to max_freq to save memory
    freq_mask = f_spec <= max_freq
    f_spec_filtered = f_spec[freq_mask]
    Sxx_filtered = Sxx[freq_mask, :]
    
    # 3. Convert to DataFrame
    df_spec = pd.DataFrame(Sxx_filtered, index=f_spec_filtered, columns=t_spec)
    df_spec.index.name = 'Frequency_Hz'
    df_spec.columns.name = 'Time_sec'
    
    return df_spec