"""
merge_dxd_channels.py
---------------------
Reads multiple .dxd files (Dewesoft) using dwdatareader (dw),
concatenates data in batches of BATCH_SIZE files, and exports
one file per channel per batch.
 
Output format options (set OUTPUT_FORMAT below):
    "parquet"  → fast, compressed, preserves dtypes (recommended)
    "csv"      → plain text, universally compatible
 
Output structure:
    OUTPUT_FOLDER/
        batch_001/sensor_data/Acceleration_X.parquet
                              Strain_1.parquet
                              ...
        batch_002/sensor_data/...
 
    dxd_processed/
        batch_001/   ← source .dxd files moved here after processing
        batch_002/
 
Loading output back into pandas:
    import pandas as pd
    df = pd.read_parquet("output_txt/batch_001/sensor_data/Acceleration_X.parquet")
    # or for CSV:
    df = pd.read_csv("output_txt/batch_001/sensor_data/Acceleration_X.csv")
 
Requirements:
    pip install dwdatareader pandas fastparquet
 
Usage:
    python merge_dxd_channels.py
"""
 
import os
import glob
import math
import shutil
import pandas as pd
try:
    import dwdatareader as dw
except ImportError as exc:
    raise ImportError(
        "The 'dwdatareader' library is required. Install it with: pip install dwdatareader"
    ) from exc

# ──────────────────────────────────────────────────────────────────────────────
def dxd_reader(file_path, sensor_columns):
    """Reads a single .dxd file and extracts specified sensor columns.
 
    Args:
        file_path      (str) : Path to the .dxd file.
        sensor_columns (list): List of channel/column names to extract.
 
    Returns:
        pd.DataFrame: DataFrame with the requested sensor columns.
    """
    with dw.open_file(str(file_path)) as dxd:
        data = dxd.dataframe()
    data = data[~data.index.duplicated(keep='first')] ### Hay data repetida en los archivos .dxd
    return data[sensor_columns]
 
 
def get_sorted_dxd_files(folder: str) -> list:
    """Return .dxd files in the given folder, sorted by filename."""
    pattern = os.path.join(folder, "*.dxd")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No .dxd files found in: {folder}")
    print(f"Found {len(files)} .dxd file(s):")
    for f in files:
        print(f"  {os.path.basename(f)}")
    return files
 
 
def make_batches(filepaths: list, batch_size: int) -> list:
    """Split a list of file paths into chunks of batch_size."""
    return [filepaths[i:i + batch_size] for i in range(0, len(filepaths), batch_size)]
 
 
def merge_dxd_files(filepaths: list, sensor_columns: list) -> pd.DataFrame:
    """Read and concatenate sensor data from a list of .dxd files.
 
    Args:
        filepaths      (list): List of .dxd file paths for this batch.
        sensor_columns (list): Channel names to extract from each file.
 
    Returns:
        pd.DataFrame: Concatenated data, index reset.
    """
    frames = []
    for i, fp in enumerate(filepaths):
        print(f"  [{i+1}/{len(filepaths)}] Reading: {os.path.basename(fp)}")
        df = dxd_reader(fp, sensor_columns)
        frames.append(df)
        print(f"    Rows read: {len(df):,}")
 
    merged = pd.concat(frames, ignore_index=True)
    print(f"  Total rows in batch: {len(merged):,}")
    return merged
 
 
def sanitise_dtypes(df):
    """Convert all columns to plain numpy-backed dtypes.
 
    Fastparquet cannot serialise pandas extension types such as ArrowDtype
    or PeriodDtype. This helper normalises every column so the DataFrame
    can be saved without errors.
    """
    df = df.copy()
    for c in df.columns:
        try:
            dtype = df[c].dtype
            if hasattr(dtype, "numpy_dtype"):
                df[c] = df[c].astype(dtype.numpy_dtype)
            elif pd.api.types.is_period_dtype(dtype):
                df[c] = df[c].dt.to_timestamp().astype("int64")
            elif pd.api.types.is_datetime64_any_dtype(dtype):
                df[c] = df[c].astype("int64")
            elif pd.api.types.is_float_dtype(dtype):
                df[c] = df[c].astype("float64")
            elif pd.api.types.is_integer_dtype(dtype):
                df[c] = df[c].astype("int64")
            elif pd.api.types.is_bool_dtype(dtype):
                df[c] = df[c].astype("bool")
            else:
                df[c] = df[c].astype(str)
        except Exception as e:
            print(f"    [WARN] dtype conversion failed for '{c}': {e}. Using string.")
            df[c] = df[c].astype(str)
    return df
 
 
def save_dataframe(df, out_path, fmt):
    """Save a DataFrame to disk in the chosen format."""
    if fmt == "parquet":
        df.to_parquet(out_path, index=False, engine="fastparquet", compression="snappy")
    elif fmt == "csv":
        df.to_csv(out_path, index=False)
    else:
        raise ValueError(f"Unsupported OUTPUT_FORMAT: '{fmt}'. Use 'parquet' or 'csv'.")
 
 
def export_channels(merged: pd.DataFrame, output_folder: str, fmt: str) -> None:
    """Write one file per channel AND one combined all-sensors file.
 
    Output layout:
        output_folder/
            all_sensors.{fmt}          <- all channels in a single file
            sensor_data/
                Acceleration_X.{fmt}   <- one file per channel
                Strain_1.{fmt}
                ...
 
    Args:
        merged        (pd.DataFrame): Merged sensor data.
        output_folder (str)         : Destination batch folder.
        fmt           (str)         : "parquet" or "csv".
    """
    sensor_data_folder = os.path.join(output_folder, "sensor_data")
    os.makedirs(sensor_data_folder, exist_ok=True)
 
    # 1. Combined file with all sensors
    all_clean = sanitise_dtypes(merged)
    all_path  = os.path.join(output_folder, f"all_sensors.{fmt}")
    save_dataframe(all_clean, all_path, fmt)
    print(f"    Saved (combined): {all_path}  ({len(all_clean):,} rows x {len(all_clean.columns)} cols)")
 
    # 2. One file per channel
    for col in merged.columns:
        col_data = sanitise_dtypes(merged[[col]].dropna().reset_index(drop=True))
        out_path = os.path.join(sensor_data_folder, f"{col}.{fmt}")
        save_dataframe(col_data, out_path, fmt)
        print(f"    Saved (channel): {out_path}  ({len(col_data):,} samples)")
 
 
 
def move_batch_files(filepaths: list, processed_folder: str, batch_label: str) -> None:
    """Move processed .dxd files to a subfolder inside PROCESSED_FOLDER.
 
    Args:
        filepaths        (list): File paths that were part of this batch.
        processed_folder (str) : Root folder to move files into.
        batch_label      (str) : Subfolder name (e.g. 'batch_001').
    """
    dest_folder = os.path.join(processed_folder, batch_label)
    os.makedirs(dest_folder, exist_ok=True)
 
    for fp in filepaths:
        filename = os.path.basename(fp)
        dest_path = os.path.join(dest_folder, filename)
        shutil.move(fp, dest_path)
        print(f"    Moved: {filename} → {dest_folder}")
