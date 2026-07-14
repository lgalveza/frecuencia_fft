import numpy as np
from scipy.signal import detrend, butter, filtfilt, lfilter,welch, find_peaks,get_window,csd
from scipy.linalg import svd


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