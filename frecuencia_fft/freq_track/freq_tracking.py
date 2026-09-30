import matplotlib.pyplot as plt
import numpy as np


def filter_first_frequency_bounds(timestamps, freqs_history, low_threshold=0.5, high_threshold=1.95):
    """
    Removes the entire timestamp and all its associated frequencies 
    if the FIRST frequency is strictly below low_threshold OR strictly above high_threshold.
    """
    clean_timestamps = []
    clean_freqs = []
    
    # Loop through both lists at the same time
    for ts, freqs in zip(timestamps, freqs_history):
        
        # Ensure the list isn't completely empty before checking index 0
        if len(freqs) > 0:
            first_freq = freqs[0]
            
            # CRITICAL FIX: Skip if it's too low OR too high
            if first_freq < low_threshold or first_freq > high_threshold:
                continue 
                
        # If it passes both checks, keep the data
        clean_timestamps.append(ts)
        clean_freqs.append(list(freqs))
        
    # Pad any remaining rows with NaNs to ensure a perfect 2D shape for Matplotlib
    if clean_freqs:
        max_modes = max(len(row) for row in clean_freqs)
        for i in range(len(clean_freqs)):
            while len(clean_freqs[i]) < max_modes:
                clean_freqs[i].append(np.nan)
                
    return clean_timestamps, clean_freqs

def sort_and_filter_modes(timestamps, freqs_history):
    """
    Sorts raw frequencies into specific mode bins based on defined ranges.
    If a mode is not found in a specific measurement, it assigns NaN.
    """
    clean_timestamps = []
    mapped_history = []
    
    for ts, freqs in zip(timestamps, freqs_history):
        # Initialize an empty array for our 3 target modes (NaN = Not Found)
        mode_bins = [np.nan, np.nan, np.nan]
        
        for f in freqs:
            # Mode 1: strictly below 1.0
            if f < 1.0:
                mode_bins[0] = f
            # Mode 2: between 1.1 and 1.3
            elif 1.1 <= f <= 1.3:
                mode_bins[1] = f
            # Mode 3: between 2.2 and 2.4
            elif 2.2 <= f <= 2.4:
                mode_bins[2] = f
                
        # We append the timestamp and the sorted 3-mode array
        clean_timestamps.append(ts)
        mapped_history.append(mode_bins)
        
    return clean_timestamps, mapped_history

def calculate_interval_deltas(history_modal_freq, intervals):
    """
    Calculates percentage deviation relative to the boundaries of an interval.
    Safe against datasets that have more modes than defined intervals.
    """
    history_array = np.array(history_modal_freq)
    num_timestamps, num_modes = history_array.shape
    delta_matrix = np.zeros_like(history_array)
    
    # CRITICAL FIX: Only loop up to the number of intervals we actually provided
    modes_to_process = min(num_modes, len(intervals))
    
    for m in range(modes_to_process):
        lower_limit, upper_limit = intervals[m]
        
        for t in range(num_timestamps):
            f = history_array[t, m]
            
            if np.isnan(f):
                delta_matrix[t, m] = np.nan
            elif f > upper_limit:
                delta_matrix[t, m] = ((f - upper_limit) / upper_limit) * 100
            elif f < lower_limit:
                delta_matrix[t, m] = ((f - lower_limit) / lower_limit) * 100
            else:
                delta_matrix[t, m] = 0.0
                
    return delta_matrix

def combinar_npz(rutas_archivos, keys=('timestamp', 'X', 'Y', 'Z')):
    """
    Combina n archivos .npz concatenando los arrays de las mismas keys.

    Parámetros
    ----------
    rutas_archivos : list[str]
        Lista de rutas a los archivos .npz, en el orden en que se quieren concatenar.
    keys : tuple/list
        Nombres de los arrays a extraer y concatenar de cada archivo.

    Retorna
    -------
    dict con los arrays concatenados.
    """
    if not rutas_archivos:
        raise ValueError("Debe entregar al menos un archivo")

    arrays_por_key = {key: [] for key in keys}

    for ruta in rutas_archivos:
        with np.load(ruta) as datos:
            for key in keys:
                arrays_por_key[key].append(datos[key])

    datos_combinados = {
        key: np.concatenate(arrays_por_key[key])
        for key in keys
    }

    return datos_combinados