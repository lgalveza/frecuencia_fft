import os
import numpy as np
import matplotlib.pyplot as plt
import math


def plot_dataframe_all(df, Fs=1000, columns=None, lim=None, title_prefix=" ",save_folder=None ,save_file=None, show=True):
    """
    Plots all or selected columns of a DataFrame as individual subplots vs time,
    and optionally saves the figure to disk.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing numeric signals in columns.
    Fs : float
        Sampling frequency [Hz].
    columns : list, optional
        List of column names to plot (default: all numeric columns).
    lim : float, optional
        y-axis limit (±lim) for all subplots.
    title_prefix : str, optional
        Prefix for subplot titles (default: "Signal").
    save_folder : str, optional
        Folder path to save the figure. If None, does not save.
    save_file : str, optional
        Filename to save the figure (e.g., "my_plot.png"). If None, does not save.
    show : bool
        If True, display the figure.
    """

    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(columns) == 0:
        raise ValueError("No numeric columns found to plot.")

    # Time vector
    t = np.arange(len(df)) / Fs

    n = len(columns)
    rows = math.ceil(math.sqrt(n))
    cols = math.ceil(n / rows)

    _fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
    axes = np.array(axes).reshape(-1)

    for i, col in enumerate(columns):
        y = df[col].values
        axes[i].plot(t, y)
        axes[i].set_title(f"{title_prefix}: {col}")
        axes[i].set_xlabel("Tiempo [s]")
        axes[i].set_ylabel("Aceleracion [g]")
        axes[i].grid(True, which="both")

        if lim is not None:
            axes[i].set_ylim([-lim, lim])

    # Hide unused subplots
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()

    # Save figure if requested
    if save_file:
        # Ensure save directory exists
        os.makedirs(save_folder, exist_ok=True)
        plt.savefig(os.path.join(save_folder,save_file), dpi=300)
        print(f"[INFO] Figure saved as {save_file}")

    if show:
        plt.show()
    else:
        plt.close()

def plot_dataframe_singular(df, Fs=1000, columns=None, lim=None, title_prefix=" ", save_folder=None, save_file=None, show=True):
    """
    Plots all or selected columns of a DataFrame as individual subplots vs time,
    and optionally saves each column as a separate image.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing numeric signals in columns.
    Fs : float
        Sampling frequency [Hz].
    columns : list, optional
        List of column names to plot (default: all numeric columns).
    lim : float, optional
        y-axis limit (±lim) for all subplots.
    title_prefix : str, optional
        Prefix for subplot titles (default: " ").
    save_folder : str, optional
        Folder path to save individual images. If None, does not save.
    save_file : str, optional
        Base filename (without extension) used to name each saved image.
        Each file will be saved as: <save_file>_<column_name>.png
    show : bool
        If True, display each figure.
    """

    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(columns) == 0:
        raise ValueError("No numeric columns found to plot.")

    # Time vector
    t = np.arange(len(df)) / Fs

    # Ensure save directory exists once
    if save_folder and save_file:
        os.makedirs(save_folder, exist_ok=True)

    for col in columns:
        fig, ax = plt.subplots(figsize=(10, 4))

        y = df[col].values
        ax.plot(t, y)
        ax.set_title(f"{title_prefix}: {col}")
        ax.set_xlabel("Tiempo [s]")
        ax.set_ylabel("Aceleracion [g]")
        ax.grid(True, which="both")

        if lim is not None:
            ax.set_ylim([-lim, lim])

        plt.tight_layout()

        if save_folder and save_file:
            # Sanitize column name for use in filename
            safe_col = col.replace(" ", "_").replace("/", "-")
            # Strip extension from save_file if present, then build filename
            base = os.path.splitext(save_file)[0]
            filename = f"{base}_{safe_col}.png"
            filepath = os.path.join(save_folder, filename)
            plt.savefig(filepath, dpi=300)
            print(f"[INFO] Figure saved as {filepath}")

        if show:
            plt.show()
        else:
            plt.close(fig)

#### REPARAR PARA GRANDES CANTIDADES DE DATA#####
def plot_all_signals_comparison(df_raw, df_detrended, df_filt, Fs, f1=None, f2=None,lim=None, save_folder="plots", show=False):
    """
    Generate comparison plots for all columns in the DataFrames (raw, detrended, filtered)
    and save each figure to disk.

    Parameters
    ----------
    t : array-like
        Time vector.
    df_raw : pd.DataFrame
        Raw signal DataFrame.
    df_detrended : pd.DataFrame
        Detrended signal DataFrame.
    df_filt : pd.DataFrame
        Filtered signal DataFrame.
    f1, f2 : float, optional
        Filter frequency range to include in the title.
    save_folder : str
        Folder to save the figures.
    show : bool
        Whether to display the figures.
    """

    # Create folder if it doesn't exist
    os.makedirs(save_folder, exist_ok=True)
    # Time vector
    t = np.arange(len(df_raw)) / Fs
    columns = df_raw.columns
    df_raw = df_raw.iloc[::100]
    df_detrended= df_detrended.iloc[::100]
    df_filt=df_filt.iloc[::100]
    for col in columns:
        
        plt.figure(figsize=(10, 8))

        plt.subplot(3, 1, 1)
        plt.plot(t, df_raw[col])
        plt.title(f"Raw signal: {col}")
        plt.ylabel("Aceleracion [g]")
        plt.grid(True)

        plt.subplot(3, 1, 2)
        plt.plot(t, df_detrended[col])
        plt.title("Detrended signal")
        plt.ylabel("Aceleracion [g]")
        plt.grid(True)
        if lim is not None:
            plt.ylim([-lim, lim])

        plt.subplot(3, 1, 3)
        plt.plot(t, df_filt[col])
        if f1 is not None and f2 is not None:
            plt.title(f"Filtered signal ({f1}-{f2} Hz)")
        else:
            plt.title("Filtered signal")
        plt.xlabel("Time [s]")
        plt.ylabel("Aceleracion [g]")
        plt.grid(True)

        plt.tight_layout()

        # Save figure
        save_path = os.path.join(save_folder, f"{col}_comparison.png")
        plt.savefig(save_path, dpi=300)
        print(f"[INFO] Saved figure: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

def plot_all_overlapping_signals(df_raw, df_detrended, df_filt,Fs, f1=None, f2=None, save_folder="Overlapping_signals", show=False, lim=None):
    """
    Generate overlapping plots (raw, detrended, filtered) for all columns and save each figure.

    Parameters
    ----------
    t : array-like
        Time vector.
    df_raw : pd.DataFrame
        Raw signal DataFrame.
    df_detrended : pd.DataFrame
        Detrended signal DataFrame.
    df_filt : pd.DataFrame
        Filtered signal DataFrame.
    f1, f2 : float, optional
        Filter frequency range for title.
    save_folder : str
        Folder to save the figures.
    show : bool
        Whether to display the figures.
    lim : float, optional
        y-axis limit (±lim) for better comparison.
    """

    # Create folder if it doesn't exist
    os.makedirs(save_folder, exist_ok=True)
    # Time vector
    t = np.arange(len(df_raw)) / Fs
    columns = df_raw.columns

    for col in columns:
        plt.figure(figsize=(10, 5))
        plt.plot(t, df_raw[col], label="Raw", alpha=0.7)
        plt.plot(t, df_detrended[col], label="Detrended", alpha=0.7)
        plt.plot(t, df_filt[col], label="Filtered", alpha=0.7)

        plt.title(f"Overlapping signals: {col}" + (f" ({f1}-{f2} Hz)" if f1 and f2 else ""))
        plt.xlabel("Time [s]")
        plt.ylabel("Aceleracion [g]")
        plt.grid(True)
        plt.legend()

        if lim is not None:
            plt.ylim([-lim, lim])

        plt.tight_layout()

        save_path = os.path.join(save_folder, f"{col}_overlap.png")
        plt.savefig(save_path, dpi=300)
        print(f"[INFO] Saved figure: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()