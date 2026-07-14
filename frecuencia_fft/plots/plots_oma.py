import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

def plot_peak_picking(freqs, psd_mask, avg_psd_db, pp_freqs, direction,  sap_mode_shapes,
                            folder, output_folder, sap_freq=None, max_freq=5.0):
    """
    Plots the Average PSD, overlays vertical lines for detected frequencies, 
    and saves the plot as a standalone PNG.
    """
    has_sap  = sap_freq is not None and sap_mode_shapes is not None
    n_rows   = 2 if (has_sap) else 1
    # 1. Setup Standalone Figure
    fig = plt.figure(figsize=(10, 5))
    gs  = gridspec.GridSpec(n_rows, 3, figure=fig, wspace=0.38, hspace=0.48)

    # ── (a) Peak Picking ──────────────────────────────────────
    plt.plot(freqs[psd_mask], avg_psd_db[psd_mask],
            color='royalblue', lw=1, label='Avg PSD')
    for f in pp_freqs:
        plt.axvline(f, color='red', lw=1, ls='--', alpha=0.8)
    if has_sap:
        sap_freq=sap_freq[1:]
        for f in sap_freq:
            plt.axvline(f, color='darkorange', lw=1, ls='-.', alpha=0.8)
    # 3. Formatting
    legend = ['Avg PSD', 'PP peaks']
    if has_sap:  legend.append('SAP2000')
    plt.xlabel('Frecuencia [Hz]')
    plt.ylabel('PSD [dB]')
    plt.title(f'Peak Picking - {direction} Direction - File: {folder}', fontweight='bold')
    plt.legend(legend, fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.xlim(0.5, max_freq)
    
    # 4. Save and Close
    os.makedirs(output_folder, exist_ok=True)
    filename = f"{folder}_PeakPicking_{direction}.png"
    filepath = os.path.join(output_folder, filename)
    
    plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

def plot_fdd_sv(freqs, sv_all, active_direction, modal_freq,
                        folder, output_folder, max_freq=5.0):
    """
    Plots the FDD Singular Value curves and saves the plot as a standalone PNG.
    """
    # 1. Setup Standalone Figure
    plt.figure(figsize=(10, 5))
    
    # 2. Data Prep & Plotting
    s1_db_plot = 10 * np.log10(sv_all + 1e-30)
    sv_colors = ['royalblue', 'steelblue', 'lightblue', 'skyblue', 'powderblue']
    
    for i in range(sv_all.shape[1]):
        plt.plot(freqs, s1_db_plot[:, i],
                color=sv_colors[i % len(sv_colors)], lw=1.2,
                label=f'SV {i+1}')

    for f in modal_freq:
        plt.axvline(f, color='red', lw=1, ls='--', alpha=0.8)
    # 3. Formatting
    plt.xlabel('Frecuencia [Hz]')
    plt.ylabel('Valores Singulares [dB]')
    plt.title(f'Frecuencias Detectadas - Dirección {active_direction} - File: {folder}', fontweight='bold')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.xlim(0.5, max_freq)
    
    # 4. Save and Close
    os.makedirs(output_folder, exist_ok=True)
    filename = f"{folder}_FDD_SingularValues_{active_direction}.png"
    filepath = os.path.join(output_folder, filename)
    
    plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    # if has_sap:
    #     for f in sap_freq:
    #         ax2.axvline(f, color='darkorange', lw=1, ls='-.', alpha=0.8)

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
    
def plot_mode_shapes_subplots(mode_shapes, damping, modal_freq, direction, 
                            folder, output_folder, sap_mode_shapes=None, sap_freq=None):
    """
    Plots the structural mode shapes in individual subplots within a single figure 
    and saves the plot as a standalone PNG.
    """
    has_sap = (sap_mode_shapes is not None) and (sap_freq is not None)
    n_modes = mode_shapes.shape[1]
    
    # 1. Setup Figure and Subplots
    # The figure width dynamically adjusts based on the number of modes (e.g., 3 inches per mode)
    fig, axes = plt.subplots(1, n_modes, figsize=(3 * n_modes, 7), sharey=True)
    
    # Ensure 'axes' is iterable even if only 1 mode was detected
    if n_modes == 1:
        axes = [axes]
        
    n_sensors = mode_shapes.shape[0]
    stories = np.arange(n_sensors + 1)
    exp_colors = ['royalblue', 'orangered', 'seagreen', 'purple', 'brown']

    # 2. Iterate through each mode and plot in its respective subplot
    for m, ax in enumerate(axes):
        # --- Experimental (FDD) ---
        phi = np.concatenate([[0], mode_shapes[:, m]])
        d_str = f'\n$\zeta$={damping[m]*100:.1f}%' if not np.isnan(damping[m]) else ''
        
        ax.plot(phi, stories, marker='o',
                color=exp_colors[m % len(exp_colors)], lw=2,
                label='FDD')

        # --- Numerical (SAP2000) ---
        if has_sap and m < sap_mode_shapes.shape[1]:
            phi_sap = np.concatenate([[0], sap_mode_shapes[:, m]])
            ax.plot(phi_sap, stories, marker='s', ls='--',
                    color=exp_colors[m % len(exp_colors)],
                    lw=1.2, alpha=0.6,
                    label='SAP')

        # --- Subplot Formatting ---
        ax.axvline(0, color='gray', lw=0.8, ls='--')
        
        # Center the X-axis around 0 for better visual symmetry
        max_val = max(np.abs(phi).max(), np.abs(phi_sap).max() if (has_sap and m < sap_mode_shapes.shape[1]) else 0)
        ax.set_xlim(-max_val * 1.2, max_val * 1.2)
        
        # Set individual titles with mode frequency and damping
        ax.set_title(f'Mode {m+1}\n{modal_freq[m]:.3f} Hz{d_str}', fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc='best')

    # 3. Global Formatting
    # Set y-ticks and labels only on the first axis (handled visually by sharey=True)
    axes[0].set_yticks(stories)
    axes[0].set_yticklabels(['G'] + [str(i) for i in range(1, n_sensors + 1)])
    axes[0].set_ylabel('Sensor / story')
    
    # Shared X-label across the bottom
    fig.text(0.5, -0.02, 'Normalized displacement', ha='center', va='center', fontsize=11)
    
    # Global Title
    title_text = f'Mode Shapes - {direction} Direction - File: {folder}'
    fig.suptitle(title_text, fontweight='bold', fontsize=14, y=1.05)
    
    # Adjust spacing so titles and labels don't overlap
    plt.tight_layout()

    # 4. Save and Close
    os.makedirs(output_folder, exist_ok=True)
    filename = f"{folder}_ModeShapes_Subplots_{direction}.png"
    filepath = os.path.join(output_folder, filename)
    
    plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()