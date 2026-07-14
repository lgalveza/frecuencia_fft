import os
import numpy as np
import matplotlib.pyplot as plt

def plot_fft_segments_df(freqs, fft_segments, columns, xlim=None, ylim=None,
                            scale='linear', save_folder="FFT_segments", show=False):
    """
    Plot overlapping FFT segments for each signal in a DataFrame.

    Parameters
    ----------
    freqs : array
        Frequency vector returned by welch_fft_segments_df.
    fft_segments : array, shape (n_segments, n_freqs, n_signals)
        FFT of each segment for each signal.
    columns : list
        List of signal names (DataFrame columns).
    xlim : tuple, optional
        Frequency axis limits (min, max).
    ylim : tuple, optional
        Amplitude axis limits.
    scale : str, optional
        'linear' or 'dB' for magnitude scale.
    save_folder : str, optional
        Folder where plots will be saved.
    show : bool
        Whether to display the plots.
    """

    os.makedirs(save_folder, exist_ok=True)
    n_segments, n_freqs, n_signals = fft_segments.shape

    for i, col in enumerate(columns):
        plt.figure(figsize=(10, 5))
        for seg in range(n_segments):
            y = np.abs(fft_segments[seg, :, i])
            if scale.lower() == 'db':
                y = 20 * np.log10(y + 1e-12)
            plt.plot(freqs, y, alpha=0.7, label=f"Seg {seg+1}" if n_segments <= 10 else None)

        plt.xlabel("Frequency [Hz]")
        plt.ylabel("Magnitude" + (" [dB]" if scale.lower()=='db' else ""))
        plt.title(f"FFT Segments - {col}")
        plt.grid(True)

        if xlim:
            plt.xlim(xlim)
        if ylim:
            plt.ylim(ylim)

        if n_segments <= 10:
            plt.legend()

        plt.tight_layout()

        save_path = os.path.join(save_folder, f"{col}_FFT_segments.png")
        plt.savefig(save_path, dpi=300)
        print(f"[INFO] Saved figure: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

def plot_fft_peaks_df(freqs, fft_segments, peak_info, columns,
                        xlim=None, ylim=None, scale='dB',
                        save_folder="FFT_Peaks", show=False):
    """
    Plot average FFT magnitude for each signal with detected peaks.

    Parameters
    ----------
    freqs : array
        Frequency vector returned by welch_fft_segments_df.
    fft_segments : array
        FFT of each segment, shape (n_segments, n_freqs, n_signals).
    peak_info : dict
        Peak data from welch_fft_segments_df ({col: {'freqs':[], 'mags':[]}}).
    columns : list
        List of signal names (DataFrame columns).
    xlim : tuple, optional
        Frequency axis limits (min, max).
    ylim : tuple, optional
        Amplitude axis limits.
    scale : str, optional
        'linear' or 'dB' for magnitude scale.
    save_folder : str, optional
        Folder to save the plots.
    show : bool, optional
        Whether to display plots interactively.
    """

    os.makedirs(save_folder, exist_ok=True)

    n_segments, n_freqs, n_signals = fft_segments.shape

    for i, col in enumerate(columns):
        avg_mag = np.mean(np.abs(fft_segments[:, :, i]), axis=0)
        if scale.lower() == 'db':
            avg_mag = 20 * np.log10(avg_mag + 1e-12)

        plt.figure(figsize=(10, 5))
        plt.plot(freqs, avg_mag, label="Average FFT")
        
        # --- Plot peaks ---
        peaks_f = peak_info[col]["freqs"]
        peaks_m = peak_info[col]["mags"]
        if len(peaks_f) > 0:
            if scale.lower() == 'db':
                peaks_m = 20 * np.log10(peaks_m + 1e-12)
            plt.scatter(peaks_f, peaks_m, color='red', marker='o', label="Peaks")
            for f, m in zip(peaks_f, peaks_m):
                plt.text(f, m, f"{f:.1f} Hz", color='red', fontsize=8,
                            ha='center', va='bottom')

        plt.title(f"FFT Peaks - {col}")
        plt.xlabel("Frequency [Hz]")
        plt.ylabel("Magnitude" + (" [dB]" if scale.lower()=='db' else ""))
        plt.grid(True)
        plt.legend()

        if xlim:
            plt.xlim(xlim)
        if ylim:
            plt.ylim(ylim)

        plt.tight_layout()
        save_path = os.path.join(save_folder, f"{col}_FFT_peaks.png")
        plt.savefig(save_path, dpi=300)
        print(f"[INFO] Saved figure: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()
            
def plot_fft_df(df_fft, direction, folder, output_folder, max_freq=20):
    """
    Plots the FFT DataFrame and saves the image.
    """
    plt.figure(figsize=(12, 6))
    
    # The x-axis is just the index of the dataframe (Frequency_Hz)
    xf = df_fft.index
    
    # Plot each column (sensor)
    for sensor_name in df_fft.columns:
        plt.plot(xf, df_fft[sensor_name], linewidth=1.2, label=sensor_name, alpha=0.7)
        
    # Formatting
    plt.title(f'FFT Spectrum - Direction {direction} - File: {folder}')
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Amplitude')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.xlim(0, max_freq)
    plt.legend(loc='upper right', fontsize='small', ncol=2) 
    
    # Save the plot
    os.makedirs(output_folder, exist_ok=True)
    filename = f"{folder}_FFT_{direction}_All_Sensors.png"
    filepath = os.path.join(output_folder, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
def plot_spectrogram_df(df_spec, direction, sensor_name, folder, output_folder, max_freq=20):
    """
    Generates and saves a spectrogram plot from a spectrogram DataFrame.
    """
    # Extract data from the DataFrame
    f_spec = df_spec.index.values
    t_spec = df_spec.columns.values
    Sxx = df_spec.values
    
    # Convert to Decibels for plotting (adding eps to prevent log10(0) error)
    Sxx_db = 10 * np.log10(Sxx + np.finfo(float).eps)
    
    # Setup plot
    plt.figure(figsize=(12, 6))
    plt.pcolormesh(t_spec, f_spec, Sxx_db, shading='gouraud', cmap='viridis')
    
    # Formatting
    plt.ylabel('Frequency [Hz]')
    plt.xlabel('Time [sec]')
    plt.title(f'Spectrogram - Direction {direction} ({sensor_name}) - File: {folder}')
    plt.colorbar(label='Intensity [dB]')
    plt.ylim(0, max_freq)
    
    # Ensure the output directory exists and save
    os.makedirs(output_folder, exist_ok=True)
    filename = f"{folder}_spectrogram_{direction}_{sensor_name}.png"
    filepath = os.path.join(output_folder, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close() 

def plot_mode_shapes(mode_shapes, damping, modal_freq, direction, 
                    folder, output_folder, sap_mode_shapes=None, sap_freq=None):
    """
    Plots the structural mode shapes (normalized displacement vs. sensor/story)
    and saves the plot as a standalone PNG.
    """
    has_sap = (sap_mode_shapes is not None) and (sap_freq is not None)

    # 1. Setup Standalone Figure (Taller aspect ratio for building stories)
    plt.figure(figsize=(8, 8))
    
    n_sensors = mode_shapes.shape[0]
    stories = np.arange(n_sensors + 1)
    exp_colors = ['royalblue', 'orangered', 'seagreen', 'purple', 'brown']

    # 2. Plot Experimental (FDD) Mode Shapes
    for m in range(mode_shapes.shape[1]):
        phi = np.concatenate([[0], mode_shapes[:, m]])
        d_str = f', z={damping[m]*100:.1f}%' if not np.isnan(damping[m]) else ''
        
        plt.plot(phi, stories, marker='o',
                    color=exp_colors[m % len(exp_colors)], lw=2,
                    label=f'FDD Mode {m+1}: {modal_freq[m]:.3f} Hz{d_str}')

    # 3. Plot Numerical (SAP2000) Mode Shapes (if provided)
    if has_sap:
        n_sap_plot = min(sap_mode_shapes.shape[1], mode_shapes.shape[1])
        for m in range(n_sap_plot):
            phi_sap = np.concatenate([[0], sap_mode_shapes[:, m]])
            
            plt.plot(phi_sap, stories, marker='s', ls='--',
                        color=exp_colors[m % len(exp_colors)],
                        lw=1.2, alpha=0.6,
                        label=f'SAP Mode {m+1}: {sap_freq[m]:.3f} Hz')

    # 4. Formatting
    plt.axvline(0, color='gray', lw=0.8, ls='--')
    plt.yticks(stories, ['G'] + [str(i) for i in range(1, n_sensors + 1)])
    
    plt.xlabel('Normalized displacement')
    plt.ylabel('Sensor / story')
    
    title_text = f'Mode Shapes - {direction} Direction - File: {folder}\n' + \
                    ('(solid=FDD, dashed=SAP2000)' if has_sap else '(FDD Only)')
    plt.title(title_text, fontweight='bold')
    
    # Place legend slightly outside the plot if it overlaps with shapes, or just keep it small
    plt.legend(fontsize=8, loc='best') 
    plt.grid(True, alpha=0.3)
    
    # 5. Save and Close
    os.makedirs(output_folder, exist_ok=True)
    filename = f"{folder}_ModeShapes_{direction}.png"
    filepath = os.path.join(output_folder, filename)
    
    plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()