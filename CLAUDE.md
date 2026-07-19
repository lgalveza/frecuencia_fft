# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project purpose

Structural/vibration monitoring for the "apilador N°1" (stacker) at site E7, CMP. Raw
accelerometer, strain-gauge, and inclinometer data recorded by Dewesoft (`.dxd`) and Senseive
loggers are processed into frequency-domain and modal-analysis results (FFT peak-picking,
Operational Modal Analysis / SSI-COV, frequency tracking over time, fatigue/inclinometer limits).
This is a data-science analysis project (cookiecutter-data-science layout), not a deployed
application — there is no test suite, CI, or web/API surface.

## Environment & commands

Dependency management is via `uv` (see `uv.lock`, `pyproject.toml`). A `.venv` already exists at
the repo root.

```
make requirements   # uv sync — install/update dependencies
make lint            # ruff format --check && ruff check
make format           # ruff check --fix && ruff format
make clean            # remove __pycache__ / *.pyc
```

There are no automated tests in this repo. Verifying a change generally means re-running the
relevant notebook end-to-end and inspecting the resulting plots/CSVs in `reports/` or
`notebooks/figures/`.

`frecuencia_fft/config.py` loads `.env` (via `python-dotenv`) and defines the standard
cookiecutter-data-science paths (`DATA_DIR`, `RAW_DATA_DIR`, `INTERIM_DATA_DIR`,
`PROCESSED_DATA_DIR`, `MODELS_DIR`, `REPORTS_DIR`, `FIGURES_DIR`), all relative to `PROJ_ROOT`.
Import from here rather than hardcoding paths — though several scripts under
`frecuencia_fft/features` and `frecuencia_fft/io` still hardcode absolute Windows paths
(e.g. `C:\Proyectos\0_data\...`) at the top of the file as a config block; when editing those,
follow the existing pattern of an all-caps constants section rather than introducing a new config
mechanism.

`data/`, `.venv`, and `.env` are git-ignored (data is never committed). `notebooks/figures`,
`notebooks/Inclinacion`, `notebooks/limites`, and `notebooks/Reporte_Estructuras` are also
git-ignored — these are regenerated output directories, not source.

## Architecture

The real "application" lives in the Jupyter notebooks under `notebooks/`; `frecuencia_fft/` is a
library of building blocks imported by those notebooks (`from frecuencia_fft.<pkg> import
<module>`). Each subpackage under `frecuencia_fft/` is a loosely-coupled stage of the pipeline —
there is no central orchestrator; notebooks compose the stages explicitly:

1. **Ingest** (`frecuencia_fft/io/`) — `merge_dxd_channels.py` reads batches of Dewesoft `.dxd`
   files via `dwdatareader`, concatenates them, and exports one parquet/csv per channel plus a
   combined file. `copy_and_compress.py` is a standalone CLI (argparse) that copies/zips raw files
   whose filename embeds a timestamp (`<prefix>_YYYY_MM_DD_HHMMSS`) within given time windows.
   `frecuencia_fft/inclinometro/Read_data.py` reads inclinometer CSVs exported from Senseive.

2. **Sensor orientation** (`frecuencia_fft/rotations/rotations.py`) — sensors are physically
   mounted at arbitrary angles; `apply_rotations()` takes a dict of per-sensor angle
   configs (alpha/beta/gamma + theta_x/y/z, two composed rotation stages) and rotates raw X/Y/Z
   channels into a consistent global frame. Sensor geometry/angles for site E7 are stored in
   `docs/sensor_info_E7.json` (per-sensor `directions` + the 6 rotation angles) and loaded by
   notebooks, not hardcoded in the rotation module itself.

3. **Filtering** (`frecuencia_fft/filters/filters.py`) — `detrend_dataframe` and
   `butter_filter_df` apply detrending / Butterworth low/high/band-pass filters to every numeric
   column of a DataFrame at once (ported from MATLAB routines).

4. **Frequency-domain analysis**:
   - `frecuencia_fft/oma/Oma_acc.py` — Welch PSD (`pwelch_df`), FFT peak-picking
     (`analyze_fft_dataframe`), coherence/SNR between sensor pairs. Used by the FFT/peak-picking
     workflow (`notebooks/FDD_main.ipynb`, `notebooks/analisis_fatiga.ipynb`).
   - `frecuencia_fft/oma/SSi_COV.py` — Stochastic Subspace Identification (SSI-COV) for
     Operational Modal Analysis: builds a block-Toeplitz covariance matrix, does an SVD to get the
     observability matrix, extracts modal frequencies/damping/mode shapes via eigendecomposition,
     then filters poles by a hardcoded damping band (`ssi_cov_mining`: 0.8–8%; `ssi_cov_df`:
     0.5–8%, configurable `f_min`/`f_max`) to reject non-structural machine-harmonic poles. Also
     provides `calculate_mac` (Modal Assurance Criterion) to compare mode shapes. Used by
     `notebooks/SSI-COV_MAC_main.ipynb`.
   - `frecuencia_fft/features/extract_features.py` — a heavier per-channel feature pipeline (raw →
     high-pass → band-pass → envelope) producing statistical/temporal/spectral features per file;
     configured via an all-caps constants block at the top of the file rather than function
     arguments.
   - `frecuencia_fft/features/signal_correlation.py` — auto/cross-correlation utilities and their
     matplotlib plots, independent of the rest of the pipeline.

5. **Frequency tracking over time** (`frecuencia_fft/freq_track/freq_tracking.py`) — once a
   history of per-measurement modal frequencies exists, these functions filter out invalid
   readings (`filter_invalid_measurements`, `filter_high_first_frequency` — both keyed on hardcoded
   frequency bounds specific to this stacker's known modes), bin raw frequencies into named
   structural modes (`sort_and_filter_modes`), and compute percentage deviation from a
   design/operational frequency interval (`calculate_interval_deltas`). This is the data layer
   behind the long-running frequency-trend plots.

6. **Plotting** (`frecuencia_fft/plots/`) — one module per concern, all pure
   matplotlib/gridspec functions that take already-computed arrays/DataFrames and either `show`
   or save PNGs to a folder: `plots.py` (coherence), `plots_fft.py` (FFT segments),
   `plots_oma.py` (peak-picking, optionally overlaid with SAP2000 reference mode shapes),
   `plots_SSI_COV.py` (stabilization diagrams), `plots_signals.py` (raw time-domain signals),
   `plots_tracking_freq.py` (long-term frequency trend, `parse_timestamps` expects the
   `E7_YYYY_MM_DD_HHMMSS` filename convention used throughout this project).

7. **Reporting** — `reports/` holds generated CSVs (e.g. `freqs_informe_*.csv`) consumed by /
   produced from the notebooks; `notebooks/figures/` accumulates one FFT-window PNG per
   measurement timestamp (`Medicion_E7_<timestamp>_ventanas_FFT.png`), used to eyeball the FFT
   peak-picking result over time.

`frecuencia_fft/dataset.py` and `frecuencia_fft/modeling/{train,predict}.py` are unmodified
cookiecutter-data-science scaffolding (typer CLI stubs) — no real dataset-download or ML-training
logic has been implemented there yet.

## Conventions to follow

- Filenames and timestamps throughout the pipeline follow `<prefix>_YYYY_MM_DD_HHMMSS`
  (e.g. `E7_2026_05_01_080002`); several modules parse this pattern with fixed string slicing or
  regex (`copy_and_compress.extract_timestamp`, `plots_tracking_freq.parse_timestamps`) — keep new
  code consistent with it rather than inventing another timestamp format.
- DataFrame-wide signal-processing functions (`detrend_dataframe`, `butter_filter_df`,
  `pwelch_df`, etc.) operate on `df.select_dtypes(include=[np.number])` and return a DataFrame
  with the same shape/columns as the input — follow this signature style (DataFrame in, DataFrame
  out, non-numeric columns preserved) when adding similar per-channel transforms.
- Ruff is configured with `line-length = 99` and import sorting (`I`) with `frecuencia_fft` as
  first-party; run `make format` before considering a change to `frecuencia_fft/**/*.py` done.
- Spanish is used throughout for domain terms, comments, and notebook prose (fatiga, apilador,
  inclinación, medición); match this when touching existing files.
