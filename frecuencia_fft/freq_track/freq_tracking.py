import numpy as np

def filter_invalid_measurements(timestamps, freqs_history, lower_bound=1.92, upper_bound=1.95):
    """
    Removes the entire timestamp and all its associated frequencies 
    if the FIRST frequency is within the specified bounds.
    """
    clean_timestamps = []
    clean_freqs = []
    
    # Loop through both lists at the same time
    for ts, freqs in zip(timestamps, freqs_history):
        
        # Ensure the list isn't completely empty before checking index 0
        if len(freqs) > 0:
            first_freq = freqs[0]
            
            # If the first frequency is inside the range, SKIP this entire measurement
            if lower_bound <= first_freq <= upper_bound:
                continue 
                
        # If it passes the check, keep the timestamp and the frequencies
        clean_timestamps.append(ts)
        
        # Make a copy of the list to avoid modifying the original data
        clean_freqs.append(list(freqs))
        
    # Pad any remaining rows with NaNs to ensure a perfect 2D shape for Matplotlib
    if clean_freqs:
        max_modes = max(len(row) for row in clean_freqs)
        for i in range(len(clean_freqs)):
            while len(clean_freqs[i]) < max_modes:
                clean_freqs[i].append(np.nan)
                
    return clean_timestamps, clean_freqs

def filter_high_first_frequency(timestamps, freqs_history, threshold=1.95):
    """
    Removes the entire timestamp and all its associated frequencies 
    if the FIRST frequency is strictly greater than the threshold.
    """
    clean_timestamps = []
    clean_freqs = []
    
    # Loop through both lists at the same time
    for ts, freqs in zip(timestamps, freqs_history):
        
        # Ensure the list isn't completely empty before checking index 0
        if len(freqs) > 0:
            first_freq = freqs[0]
            
            # If the first frequency is above 1.95, SKIP this entire measurement
            if first_freq > threshold:
                continue 
                
        # If it passes the check (first_freq <= 1.95), keep the data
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
    Returns 0% if the value is safely inside the interval.
    """
    history_array = np.array(history_modal_freq)
    num_timestamps, num_modes = history_array.shape
    delta_matrix = np.zeros_like(history_array)
    
    for m in range(num_modes):
        lower_limit, upper_limit = intervals[m]
        
        for t in range(num_timestamps):
            f = history_array[t, m]
            
            if np.isnan(f):
                delta_matrix[t, m] = np.nan
            elif f > upper_limit:
                # Crossed the upper boundary (positive deviation)
                delta_matrix[t, m] = ((f - upper_limit) / upper_limit) * 100
            elif f < lower_limit:
                # Crossed the lower boundary (negative deviation)
                delta_matrix[t, m] = ((f - lower_limit) / lower_limit) * 100
            else:
                # Safely inside the design/operational interval
                delta_matrix[t, m] = 0.0
                
    return delta_matrix