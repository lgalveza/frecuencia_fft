import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# 2. Integrated Plotting Function
# ==========================================
def plot_stabilization_diagram(df, true_freqs=None, machine_freqs=None, max_freq=20):
    """Generates the plot directly from the results DataFrame."""
    stable_df = df[df['Is_Stable'] == True]
    unstable_df = df[df['Is_Stable'] == False]

    plt.figure(figsize=(12, 7))
    
    if not unstable_df.empty:
        plt.scatter(unstable_df['Frequency_Hz'], unstable_df['Model_Order'], 
                    marker='x', color='lightgrey', s=30, label='Mathematical/Unstable Pole')
    
    if not stable_df.empty:
        plt.scatter(stable_df['Frequency_Hz'], stable_df['Model_Order'], 
                    color='green', edgecolor='black', s=50, zorder=3, label='Stable Structural Pole')

    if true_freqs:
        for i, tf in enumerate(true_freqs):
            label = 'True Structural Freq' if i == 0 else ""
            plt.axvline(tf, color='blue', linestyle='--', alpha=0.5, label=label)
            
    if machine_freqs:
        for i, mf in enumerate(machine_freqs):
            label = 'Machine Harmonic' if i == 0 else ""
            plt.axvline(mf, color='red', linestyle='-.', alpha=0.8, linewidth=2, label=label)

    plt.title('SSI-COV Stabilization Diagram')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Model Order (n)')
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.xlim(0, max_freq)
    max_order = df['Model_Order'].max() if not df.empty else 50
    plt.ylim(0, max_order + 2)
    
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.show()

def plot_modal_forms(df, sensor_names):
    """
    Extracts the best representative mode shapes for each identified 
    structural mode and plots their normalized amplitudes.
    """
    # 1. Filter only stable poles
    stable_df = df[df['Is_Stable'] == True].copy()
    
    if stable_df.empty:
        print("No stable modes found to plot.")
        return

    # 2. Group identical modes (round frequency to 1 decimal to group columns)
    stable_df['Freq_Group'] = stable_df['Frequency_Hz'].round(1)
    
    # 3. Find the highest model order for each frequency group to get the best shape
    best_modes_idx = stable_df.groupby('Freq_Group')['Model_Order'].idxmax()
    best_modes = stable_df.loc[best_modes_idx]

    # 4. Plotting
    num_modes = len(best_modes)
    fig, axes = plt.subplots(1, num_modes, figsize=(4 * num_modes, 5), sharey=True)
    
    # Handle case where there is only 1 mode (axes is not an array)
    if num_modes == 1:
        axes = [axes]

    print("\n--- Extracted Modal Forms ---")
    for ax, (_, row) in zip(axes, best_modes.iterrows()):
        freq = row['Frequency_Hz']
        # Reconstruct the complex mode shape from stored real/imag lists
        phi_real = np.array(row['Mode_Shape_Real'])
        phi_imag = np.array(row['Mode_Shape_Imag'])
        phi = phi_real + 1j * phi_imag
        
        # Normalize the mode shape (divide by the element with max magnitude)
        max_idx = np.argmax(np.abs(phi))
        phi_normalized = phi / phi[max_idx]
        
        # For typical structures, we visualize the real part of the normalized shape
        amplitudes = np.real(phi_normalized)
        
        # Plot as a bar chart across sensors
        bars = ax.bar(sensor_names, amplitudes, color='teal', edgecolor='black')
        ax.set_title(f"Mode: {freq:.2f} Hz\n(Order: {row['Model_Order']})")
        ax.axhline(0, color='black', linewidth=1)
        ax.set_ylim(-1.2, 1.2)
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        
        # Print to console for verification
        print(f"Freq: {freq:.2f} Hz | Shape: {np.round(amplitudes, 3)}")

    plt.suptitle('Identified Mode Shapes (Normalized)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()