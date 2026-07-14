import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

def parse_timestamps(ts_list):
    """Parses 'E7_2026_05_01_080002' into '01-05 08:00' for the X-axis."""
    clean = []
    for ts in ts_list:
        try:
            parts = ts.split('_')
            clean.append(f"{parts[3]}-{parts[2]} {parts[4][:2]}:{parts[4][2:4]}")
        except:
            clean.append(ts)
    return clean

def plot_oma_history(timestamps, history_modal_freq, f_ref, direction="Este-Oeste"):
    """
    Plots the frequency variation using the captured modal_freq arrays.
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    clean_dates = parse_timestamps(timestamps)
    
    # Convert inputs to numpy arrays
    f_ref = np.array(f_ref)
    f_oma_series = np.array(history_modal_freq)
    
    # Number of modes to compare (limited by the length of your reference array)
    modes_to_plot = min(len(f_ref), f_oma_series.shape[1])
    
    # Calculate percentage difference: Delta f [%] = ((f_oma - f_ref) / f_ref) * 100
    delta_f_percent = ((f_oma_series[:, :modes_to_plot] - f_ref[:modes_to_plot]) / f_ref[:modes_to_plot]) * 100
    
    markers = ['o', 's', '^', 'D']
    colors = ['blue', 'green', 'purple', 'magenta']
    
    # Plot each mode
    for m in range(modes_to_plot):
        ax.scatter(clean_dates, delta_f_percent[:, m], 
                    c=colors[m % len(colors)], marker=markers[m % len(markers)], 
                    label=f'Modo {m+1} (Ref: {f_ref[m]:.4f} Hz)', zorder=3)
        
    # Warning Thresholds
    thresholds = [
        (-5, 'gold', 'Umbral del $\pm$5%'), (-10, 'orange', 'Umbral del $\pm$10%'), (-15, 'red', 'Umbral del $\pm$15%'),
        (5, 'gold', None), (10, 'orange', None), (15, 'red', None)
    ]
    
    for val, color, label in thresholds:
        if label:
            ax.axhline(y=val, color=color, linestyle='--', label=label, zorder=2)
        else:
            ax.axhline(y=val, color=color, linestyle='--', zorder=2)
            
    ax.set_title(f"Variación de la Frecuencia OMA - Dirección {direction.upper()}")
    ax.set_xlabel("Tiempo")
    ax.set_ylabel(r"Cambio de frecuencia $\Delta f$ [%]")
    ax.grid(True, zorder=1)
    
    plt.xticks(rotation=45, ha='right')
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
    plt.tight_layout()
    plt.show()