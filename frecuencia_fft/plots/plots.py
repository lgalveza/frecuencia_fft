import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def plot_coherence(f_coh_filtered,Cxy_filtered,sensor1_name, sensor2_name, direction, 
                               folder, output_folder,
                               max_freq=20, threshold=0.8):
    """
    Computes and plots the magnitude squared coherence between two signals.
    Matches the visual style of the provided reference image.
    """
    
    # 2. Plotting
    plt.figure(figsize=(10, 5))
    
    # Plot coherence data
    plt.plot(f_coh_filtered, Cxy_filtered, color='tab:blue')
    
    # Plot confidence threshold
    plt.axhline(y=threshold, color='red', linestyle='--', label='Umbral de confianza')
    
    # Formatting to match your image
    plt.yscale('log')
    plt.ylim(bottom=1e-3, top=1.1) # Set limits to match the visual scale
    plt.xlim(0, max_freq)
    
    plt.title('Función de Coherencia entre Sensores')
    plt.xlabel('Frecuencia [Hz]')
    plt.ylabel('Coherencia')
    
    # Enable major and minor gridlines for the log scale
    plt.grid(True, which='major', color='darkgray', linestyle='-')
    plt.grid(True, which='minor', color='lightgray', linestyle='-')
    plt.legend(loc='lower left')
    
    # 3. Save the plot
    os.makedirs(output_folder, exist_ok=True)
    filename = f"{folder}_Coherence_{direction}_{sensor1_name}_vs_{sensor2_name}.png"
    filepath = os.path.join(output_folder, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()

def plot_snr(f_coh, snr,peaks, direction, sensor1_name, sensor2_name,
                         folder, output_folder, max_freq=20, snr_max_plot=50):
    """
    Computes and plots the Coherence-based SNR, identifying peaks above the noise threshold.
    """
    # 3. Plotting
    plt.figure(figsize=(10, 4.5))
    
    # Plot SNR curve
    plt.plot(f_coh, snr, color='tab:blue', label='SNR estimada')
    
    # Plot Threshold
    plt.axhline(y=1, color='red', linestyle='--', label='Umbral Señal=Ruido')
    
    # Plot Peaks (Orange 'x' markers)
    plt.plot(f_coh[peaks], snr[peaks], 'x', color='tab:orange')
    
    # Formatting to match your image
    plt.xlim(0, max_freq)
    plt.ylim(0, snr_max_plot) # Capped at 50 based on the reference image
    
    plt.title('Relación Señal-Ruido (SNR) basada en Coherencia')
    plt.xlabel('Frecuencia [Hz]')
    plt.ylabel('SNR (%)')
    
    plt.grid(True)
    plt.legend(loc='upper right')
    
    # 4. Save the plot
    os.makedirs(output_folder, exist_ok=True)
    filename = f"{folder}_SNR_{direction}_{sensor1_name}_vs_{sensor2_name}.png"
    filepath = os.path.join(output_folder, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    return snr, peaks



# ══════════════════════════════════════════════════════════════
# 7. PLOTTING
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

def plot_oma_results(freqs, s1, sv_all, avg_psd_db, psd_mask,
                     pp_freqs, modal_freq, mode_shapes, damping,
                     true_params=None,
                     sap_freq=None, sap_mode_shapes=None):
    """
    Plot full OMA results.

    Pass sap_freq / sap_mode_shapes to enable the SAP2000 comparison panel.
    Pass true_params to compare against synthetic ground truth instead.
    """
    sap_freq=sap_freq[1:]
    has_sap  = sap_freq is not None and sap_mode_shapes is not None
    has_true = true_params is not None
    n_rows   = 2 if (has_sap or has_true) else 1

    fig = plt.figure(figsize=(16, 10 if n_rows == 2 else 5), facecolor='white')
    gs  = gridspec.GridSpec(n_rows, 3, figure=fig, wspace=0.38, hspace=0.48)

    # ── (a) Peak Picking ──────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(freqs[psd_mask], avg_psd_db[psd_mask],
            color='royalblue', lw=1, label='Avg PSD')
    for f in pp_freqs:
        ax1.axvline(f, color='red', lw=1, ls='--', alpha=0.8)
    if has_true:
        for f in true_params['frequencies']:
            ax1.axvline(f, color='green', lw=1, ls=':', alpha=0.7)
    if has_sap:
        for f in sap_freq:
            ax1.axvline(f, color='darkorange', lw=1, ls='-.', alpha=0.8)
    legend = ['Avg PSD', 'PP peaks']
    if has_true: legend.append('True freq')
    if has_sap:  legend.append('SAP2000')
    ax1.set_xlabel('Frecuencia [Hz]')
    ax1.set_ylabel('PSD [dB]')
    ax1.set_title('Peak Picking', fontweight='bold')
    ax1.legend(legend, fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0.5, 5)

    # ── (b) FDD Singular Value curves ─────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    s1_db_plot = 10 * np.log10(sv_all + 1e-30)
    sv_colors  = ['royalblue', 'steelblue', 'lightblue', 'skyblue', 'powderblue']
    for i in range(sv_all.shape[1]):
        ax2.plot(freqs, s1_db_plot[:, i],
                 color=sv_colors[i % len(sv_colors)], lw=1.2,
                 label=f'SV {i+1}')
    # for f in modal_freq:
    #     ax2.axvline(f, color='red', lw=1, ls='--', alpha=0.8)
    # if has_true:
    #     for f in true_params['frequencies']:
    #         ax2.axvline(f, color='green', lw=1, ls=':', alpha=0.7)
    # if has_sap:
    #     for f in sap_freq:
    #         ax2.axvline(f, color='darkorange', lw=1, ls='-.', alpha=0.8)
    ax2.set_xlabel('Frecuencia [Hz]')
    ax2.set_ylabel('Valores Singulares [dB]')
    ax2.set_title(f'Frecuencia Detectadas - {ACTIVE}', fontweight='bold')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0.5, 5)

    # ── (c) Mode shapes ───────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    n_sensors  = mode_shapes.shape[0]
    stories    = np.arange(n_sensors + 1)
    exp_colors = ['royalblue', 'orangered', 'seagreen', 'purple', 'brown']

    for m in range(mode_shapes.shape[1]):
        phi   = np.concatenate([[0], mode_shapes[:, m]])
        d_str = (f', z={damping[m]*100:.1f}%'
                 if not np.isnan(damping[m]) else '')
        ax3.plot(phi, stories, marker='o',
                 color=exp_colors[m % len(exp_colors)], lw=2,
                 label=f'FDD Mode {m+1}: {modal_freq[m]:.3f} Hz{d_str}')

    if has_sap:
        n_sap_plot = min(sap_mode_shapes.shape[1], mode_shapes.shape[1])
        for m in range(n_sap_plot):
            phi_sap = np.concatenate([[0], sap_mode_shapes[:, m]])
            ax3.plot(phi_sap, stories, marker='s', ls='--',
                     color=exp_colors[m % len(exp_colors)],
                     lw=1.2, alpha=0.6,
                     label=f'SAP Mode {m+1}: {sap_freq[m]:.3f} Hz')

    ax3.axvline(0, color='gray', lw=0.8, ls='--')
    ax3.set_yticks(stories)
    ax3.set_yticklabels(['G'] + [str(i) for i in range(1, n_sensors + 1)])
    ax3.set_xlabel('Normalized displacement')
    ax3.set_ylabel('Sensor / story')
    title_c = '(c) Mode Shapes  (solid=FDD' + (', dashed=SAP2000)' if has_sap else ')')
    ax3.set_title(title_c, fontweight='bold')
    ax3.legend(fontsize=7)
    ax3.grid(True, alpha=0.3)

    if n_rows == 2:
        # ── (d) MAC matrix ────────────────────────────────────
        ax4 = fig.add_subplot(gs[1, 0])

        if has_sap:
            n_mac       = min(mode_shapes.shape[1], sap_mode_shapes.shape[1])
            Phi_ref     = sap_mode_shapes[:, :n_mac]
            xlabel_lbls = [f'SAP {i+1}' for i in range(n_mac)]
            ylabel_lbls = [f'FDD {i+1}' for i in range(n_mac)]
            mac_title   = '(d) MAC  FDD x SAP2000'
        else:
            Phi_ref = true_params['mode_shapes'].copy()
            for m in range(Phi_ref.shape[1]):
                Phi_ref[:, m] /= Phi_ref[np.argmax(np.abs(Phi_ref[:, m])), m]
            n_mac       = min(mode_shapes.shape[1], Phi_ref.shape[1])
            Phi_ref     = Phi_ref[:, :n_mac]
            xlabel_lbls = [f'True {i+1}' for i in range(n_mac)]
            ylabel_lbls = [f'ID {i+1}'   for i in range(n_mac)]
            mac_title   = '(d) MAC  FDD x True'

        mac = mac_matrix(mode_shapes[:, :n_mac], Phi_ref)
        im  = ax4.imshow(mac, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
        plt.colorbar(im, ax=ax4)
        ax4.set_xticks(range(n_mac))
        ax4.set_yticks(range(n_mac))
        ax4.set_xticklabels(xlabel_lbls)
        ax4.set_yticklabels(ylabel_lbls)
        ax4.set_title(mac_title, fontweight='bold')
        for i in range(n_mac):
            for j in range(n_mac):
                ax4.text(j, i, f'{mac[i, j]:.2f}', ha='center', va='center',
                         fontsize=9,
                         color='white' if mac[i, j] > 0.85 else 'black')

        # ── (e) Summary table ─────────────────────────────────
        ax5 = fig.add_subplot(gs[1, 1:])
        ax5.axis('off')

        if has_sap:
            n_tbl  = min(len(modal_freq), len(sap_freq))
            header = ['Mode', 'SAP2000 [Hz]', 'FDD [Hz]',
                      'Freq err [%]', 'FDD z [%]', 'MAC diag']
            rows   = []
            for m in range(n_tbl):
                err     = (modal_freq[m] - sap_freq[m]) / sap_freq[m] * 100
                d_str   = (f'{damping[m]*100:.2f}'
                           if not np.isnan(damping[m]) else 'N/A')
                mac_val = mac[m, m] if m < n_mac else float('nan')
                rows.append([
                    f'{m+1}',
                    f'{sap_freq[m]:.4f}',
                    f'{modal_freq[m]:.4f}',
                    f'{err:.1f}',
                    d_str,
                    f'{mac_val:.3f}'
                ])
            ax5.set_title('(e) FDD vs SAP2000 Summary', fontweight='bold')
        else:
            n_tbl  = len(modal_freq)
            header = ['Mode', 'True freq [Hz]', 'FDD [Hz]',
                      'Error [%]', 'True z [%]', 'FDD z [%]']
            rows   = []
            for m in range(n_tbl):
                f_true = true_params['frequencies'][m]
                z_true = true_params['damping'][m] * 100
                err    = abs(modal_freq[m] - f_true) / f_true * 100
                d_str  = (f'{damping[m]*100:.2f}'
                          if not np.isnan(damping[m]) else 'N/A')
                rows.append([f'{m+1}', f'{f_true:.3f}', f'{modal_freq[m]:.3f}',
                             f'{err:.2f}', f'{z_true:.2f}', d_str])
            ax5.set_title('(e) Identified vs. True Modal Parameters',
                          fontweight='bold')

        table = ax5.table(cellText=rows, colLabels=header,
                          cellLoc='center', loc='center',
                          bbox=[0.0, 0.15, 1.0, 0.72])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        for (r, c), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor('#d0d8e8')
                cell.set_text_props(fontweight='bold')

    suptitle = 'Operational Modal Analysis — FDD + EFDD'
    if has_sap:
        suptitle += '  |  SAP2000 comparison'
    plt.suptitle(suptitle, fontsize=14, fontweight='bold')
    plt.savefig('oma_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Plot saved to oma_results.png")
    
