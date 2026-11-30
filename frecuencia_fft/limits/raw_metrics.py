"""
Métricas por registro calculadas sobre la señal CRUDA de los acelerómetros.

"Cruda" significa que no se aplica rotación, detrend, decimación ni depuración de registros/atípicos.
Las únicas operaciones son las imprescindibles para calcular cada parámetro:

* se descartan las filas sin dato del acelerómetro (huecos NaN que deja la unión con los strain gauges);
* PGA y CAV: filtro pasa-banda Butterworth (orden 4, fase cero) para aislar cada banda;
* frecuencias: PSD de Welch del canal crudo (sin filtro), leída dentro de cada banda.

Un canal sin señal (todo NaN o desviación ~0, p. ej. LW441029-Z antes del 27-oct) queda ``valid=False``:
no es una depuración estadística, es que no hay dato que medir.

El cálculo recorre cada medición una sola vez y deja cinco cachés en ``OUT_DIR``. Al re-ejecutar solo se
procesan las mediciones nuevas.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

from frecuencia_fft.config import PROJ_ROOT

# ── Configuración ────────────────────────────────────────────────────────────
STATION = "E7"
DATA_DIR = PROJ_ROOT / "data" / "processed" / STATION   # <DATA_DIR>/<E7_YYYY_MM_DD_HHMMSS>/all_sensors.parquet
SENSOR_COLUMNS = [                                      # los 15 canales de aceleración, ejes propios del sensor
    "LW440872-X", "LW440872-Y", "LW440872-Z",
    "LW440873-X", "LW440873-Y", "LW440873-Z",
    "LW440875-X", "LW440875-Y", "LW440875-Z",           # no participa en el FDD (01_FDD_main.ipynb)
    "LW441029-X", "LW441029-Y", "LW441029-Z",
    "LW441610-X", "LW441610-Y", "LW441610-Z",
]
SENSORS = sorted({c.rsplit("-", 1)[0] for c in SENSOR_COLUMNS})
AXES = ["X", "Y", "Z"]
FS = 500                       # Hz

BANDS = {                      # bandas de análisis [Hz]
    "0.5-7.5": (0.5, 7.5),     # banda del FDD
    "5-15": (5.0, 15.0),
    "15-30": (15.0, 30.0),
    "0.5-30": (0.5, 30.0),     # las tres bandas juntas
}
BAND_LABEL = {b: f"{lo:g}–{hi:g} Hz" for b, (lo, hi) in BANDS.items()}

FILTER_ORDER = 4               # Butterworth pasa-banda, sosfiltfilt (fase cero)
CAV_WIN_S = 60                 # CAV en ventanas no traslapadas de 1 min
PSD_WIN_S = 60                 # ventana Welch → Δf = 1/60 Hz (igual que el FDD)
DF_PSD = 1 / PSD_WIN_S
PSD_FMAX = 30.0                # se guarda la PSD hasta 30 Hz
PEAK_PROM_DB = 3.0             # prominencia mínima de un pico de la PSD [dB]
PEAK_DIST_HZ = 0.10            # separación mínima entre picos [Hz]
DEAD_STD = 1e-9                # σ por debajo de este valor = canal sin señal [g]

OUT_DIR = PROJ_ROOT / "reports" / "output_data" / "limites_raw"
REC_CSV = OUT_DIR / f"raw_pga_cav_{STATION}.csv"            # PGA y CAV del registro completo
WIN_CSV = OUT_DIR / f"raw_cav{CAV_WIN_S}s_{STATION}.csv"    # CAV por ventana de 1 min
FDOM_CSV = OUT_DIR / f"raw_freq_dominante_{STATION}.csv"    # frecuencia dominante por banda
PEAKS_CSV = OUT_DIR / f"raw_picos_psd_{STATION}.csv"        # todos los picos de la PSD (0.5–30 Hz)
PSD_NPZ = OUT_DIR / f"raw_psd_{STATION}.npz"                # PSD por registro y canal (0–30 Hz)


# ── Utilidades ───────────────────────────────────────────────────────────────
def folder_to_datetime(folder):
    return pd.to_datetime(folder.split("_", 1)[1], format="%Y_%m_%d_%H%M%S")


def list_records(data_dir=DATA_DIR):
    """Mediciones disponibles (carpetas con un .parquet), en orden cronológico."""
    folders = [os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(data_dir, "*", "*.parquet"))]
    return sorted(set(folders), key=folder_to_datetime)


def read_raw(folder, data_dir=DATA_DIR):
    """Lee los canales de aceleración y descarta solo las filas sin ningún dato de aceleración."""
    path = sorted(glob.glob(os.path.join(data_dir, folder, "*.parquet")))[0]
    return pd.read_parquet(path, columns=SENSOR_COLUMNS).dropna(how="all")


def _sos(band):
    return butter(FILTER_ORDER, BANDS[band], btype="bandpass", fs=FS, output="sos")


_SOS = {b: _sos(b) for b in BANDS}
_NPER = int(PSD_WIN_S * FS)


# ── Cálculo por medición ─────────────────────────────────────────────────────
def process_record(folder):
    """Devuelve (filas PGA/CAV, filas CAV 1 min, filas f. dominante, filas picos, psd[canal, f])."""
    df = read_raw(folder)
    t0 = folder_to_datetime(folder)
    rec, win, fdom, peaks = [], [], [], []
    f_psd = np.arange(0, PSD_FMAX + DF_PSD / 2, DF_PSD)
    psd = np.full((len(SENSOR_COLUMNS), len(f_psd)), np.nan)

    for j, ch in enumerate(SENSOR_COLUMNS):
        x = df[ch].to_numpy(float)
        n_nan = int(np.isnan(x).sum())
        x = x[~np.isnan(x)]
        valid = len(x) >= _NPER and np.std(x) > DEAD_STD
        base = {"timestamp": t0, "registro": folder, "channel": ch, "sensor": ch.rsplit("-", 1)[0],
                "axis": ch.rsplit("-", 1)[1], "duration_s": len(x) / FS, "n_nan": n_nan, "valid": valid}

        if not valid:
            for b in BANDS:
                rec.append({**base, "band": b, "PGA": np.nan, "CAV": np.nan})
                fdom.append({**base, "band": b, "f_dom": np.nan, "psd_dom": np.nan})
            continue

        # PGA y CAV por banda
        n_win = int(CAV_WIN_S * FS)
        for b in BANDS:
            a = np.abs(sosfiltfilt(_SOS[b], x))
            rec.append({**base, "band": b, "PGA": a.max(), "CAV": a.sum() / FS})
            m = len(a) // n_win
            cav_w = a[: m * n_win].reshape(m, n_win).sum(axis=1) / FS
            win += [{"timestamp": t0, "registro": folder, "channel": ch, "band": b, "ventana": i,
                     "t_ini_s": i * CAV_WIN_S, "CAV_1min": c} for i, c in enumerate(cav_w)]

        # PSD de Welch del canal crudo
        f, p = welch(x, fs=FS, window="hamming", nperseg=_NPER, noverlap=_NPER // 2, detrend=False)
        keep = f <= PSD_FMAX + DF_PSD / 2
        psd[j, : keep.sum()] = p[keep]
        for b, (lo, hi) in BANDS.items():
            mb = (f >= lo) & (f <= hi)
            i = np.argmax(p[mb])
            fdom.append({**base, "band": b, "f_dom": f[mb][i], "psd_dom": p[mb][i]})
        mp = (f >= min(lo for lo, _ in BANDS.values())) & (f <= PSD_FMAX)
        p_db = 10 * np.log10(p[mp] + 1e-30)
        idx, props = find_peaks(p_db, prominence=PEAK_PROM_DB, distance=max(1, int(PEAK_DIST_HZ / DF_PSD)))
        peaks += [{"timestamp": t0, "registro": folder, "channel": ch, "freq": f[mp][i],
                   "psd_db": p_db[i], "prom_db": pr} for i, pr in zip(idx, props["prominences"])]

    return rec, win, fdom, peaks, psd, f_psd


def _append(rows, path):
    if rows:
        pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def _read(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["timestamp"])


def _channels_changed(path):
    """True si la caché existe y sus canales (y bandas, si tiene) no coinciden con la configuración."""
    if not os.path.exists(path):
        return False
    cols = pd.read_csv(path, nrows=0).columns
    d = pd.read_csv(path, usecols=[c for c in ("channel", "band") if c in cols])
    if set(d["channel"]) != set(SENSOR_COLUMNS):
        return True
    return "band" in d and set(d["band"]) != set(BANDS)


def ensure_cache(force=False, verbose=True):
    """
    Procesa las mediciones que aún no están en caché y devuelve un dict con los DataFrames
    ``rec`` (PGA/CAV), ``win`` (CAV 1 min), ``fdom`` (f. dominante), ``peaks`` y la PSD (``psd``, ``f_psd``,
    ``psd_registros``).  ``force=True`` borra las cachés y recalcula todo.
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    caches = [REC_CSV, WIN_CSV, FDOM_CSV, PEAKS_CSV, PSD_NPZ]
    if not force and _channels_changed(REC_CSV):
        print("Los canales o bandas de la caché no coinciden con la configuración: se recalcula todo.")
        force = True
    if force:
        for p in caches:
            if os.path.exists(p):
                os.remove(p)

    done = set(_read(REC_CSV)["registro"]) if os.path.exists(REC_CSV) else set()
    if os.path.exists(PSD_NPZ):
        z = np.load(PSD_NPZ, allow_pickle=False)
        psd_all, f_psd, psd_regs = list(z["psd"]), z["f"], list(z["registros"])
    else:
        psd_all, f_psd, psd_regs = [], None, []
    # coherencia entre cachés: solo se considera hecho lo que está en PGA/CAV y en la PSD
    done &= set(psd_regs)

    todo = [r for r in list_records() if r not in done]
    if verbose:
        print(f"Mediciones: {len(done) + len(todo)} | en caché: {len(done)} | por procesar: {len(todo)}")
    if todo:
        # descarta filas parciales de mediciones no completadas en una corrida anterior
        for p in caches[:4]:
            d = _read(p)
            if len(d) and (~d["registro"].isin(done)).any():
                d[d["registro"].isin(done)].to_csv(p, index=False)
        keep = [i for i, r in enumerate(psd_regs) if r in done]
        psd_all, psd_regs = [psd_all[i] for i in keep], [psd_regs[i] for i in keep]

    for k, folder in enumerate(todo, 1):
        try:
            rec, win, fdom, peaks, psd, f_psd = process_record(folder)
        except Exception as e:  # registro ilegible: se informa y se sigue
            print(f"  [{folder}] ERROR: {e}")
            continue
        _append(win, WIN_CSV)
        _append(fdom, FDOM_CSV)
        _append(peaks, PEAKS_CSV)
        psd_all.append(psd.astype(np.float32))
        psd_regs.append(folder)
        _append(rec, REC_CSV)            # se escribe al final: marca la medición como completa
        if k % 10 == 0 or k == len(todo):  # la PSD se guarda por lotes (si se corta, se recalcula el lote)
            np.savez_compressed(PSD_NPZ, psd=np.array(psd_all), f=f_psd, registros=np.array(psd_regs),
                                channels=np.array(SENSOR_COLUMNS))
            if verbose:
                print(f"  {k}/{len(todo)} {folder}")

    if not os.path.exists(PSD_NPZ):
        raise RuntimeError("No se pudo procesar ninguna medición (ver errores arriba).")
    z = np.load(PSD_NPZ, allow_pickle=False)
    return {"rec": _read(REC_CSV), "win": _read(WIN_CSV), "fdom": _read(FDOM_CSV), "peaks": _read(PEAKS_CSV),
            "psd": z["psd"], "f_psd": z["f"], "psd_registros": [str(r) for r in z["registros"]]}


def quality_table(rec):
    """Resumen por canal: mediciones con señal, sin señal y duración."""
    r = rec.drop_duplicates(["registro", "channel"])
    g = r.groupby("channel", sort=False)
    return pd.DataFrame({
        "mediciones": g.size(),
        "con_senal": g["valid"].sum(),
        "sin_senal": g.size() - g["valid"].sum(),
        "duracion_min_s": g["duration_s"].min(),
        "duracion_mediana_s": g["duration_s"].median(),
        "n_cortas_<90%": g["duration_s"].apply(lambda d: int((d < 0.9 * 1800).sum())),
        "primera": g["timestamp"].min(),
        "ultima": g["timestamp"].max(),
    }).reindex(SENSOR_COLUMNS)


def sort_band_channel(df):
    """Ordena por banda (orden de BANDS) y canal (orden de SENSOR_COLUMNS)."""
    key = {"band": lambda s: s.map({b: i for i, b in enumerate(BANDS)}),
           "channel": lambda s: s.map({c: i for i, c in enumerate(SENSOR_COLUMNS)})}
    cols = [c for c in ("band", "channel") if c in df.columns]
    return df.sort_values(cols, key=lambda s: key[s.name](s), kind="stable").reset_index(drop=True)


# ── PGA de la señal completa (sin filtro de banda) ───────────────────────────
PGA_SF_CSV = OUT_DIR / f"raw_pga_sin_filtro_{STATION}.csv"


def pga_sin_filtro(force=False, verbose=True):
    """
    PGA = max|a| de la señal cruda completa, sin filtro de banda, por medición y canal.

    Columnas de diagnóstico:
    * ``offset``: media de la señal [g];
    * ``PGA_centrado``: max|a − media|, el PGA si se quitara el offset.

    Caché propia (``PGA_SF_CSV``), incremental.
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    if not force and _channels_changed(PGA_SF_CSV):
        print("Los canales de la caché no coinciden con SENSOR_COLUMNS: se recalcula todo.")
        force = True
    if force and os.path.exists(PGA_SF_CSV):
        os.remove(PGA_SF_CSV)
    done = set(_read(PGA_SF_CSV)["registro"]) if os.path.exists(PGA_SF_CSV) else set()
    todo = [r for r in list_records() if r not in done]
    if verbose:
        print(f"PGA sin filtro · mediciones: {len(done) + len(todo)} | en caché: {len(done)} | por procesar: {len(todo)}")
    for k, folder in enumerate(todo, 1):
        try:
            df = read_raw(folder)
        except Exception as e:
            print(f"  [{folder}] ERROR: {e}")
            continue
        t0, rows = folder_to_datetime(folder), []
        for ch in SENSOR_COLUMNS:
            x = df[ch].to_numpy(float)
            x = x[~np.isnan(x)]
            valid = len(x) > 0 and np.std(x) > DEAD_STD
            rows.append({"timestamp": t0, "registro": folder, "channel": ch, "sensor": ch.rsplit("-", 1)[0],
                         "axis": ch.rsplit("-", 1)[1], "duration_s": len(x) / FS, "valid": valid,
                         "PGA": np.abs(x).max() if valid else np.nan,
                         "offset": x.mean() if valid else np.nan,
                         "PGA_centrado": np.abs(x - x.mean()).max() if valid else np.nan})
        _append(rows, PGA_SF_CSV)
        if verbose and (k % 20 == 0 or k == len(todo)):
            print(f"  {k}/{len(todo)} {folder}")
    return _read(PGA_SF_CSV)


# ── CAV de la señal completa (sin filtro de banda) ───────────────────────────
CAV_SF_CSV = OUT_DIR / f"raw_cav_sin_filtro_{STATION}.csv"
CAV_SF_WIN_CSV = OUT_DIR / f"raw_cav{CAV_WIN_S}s_sin_filtro_{STATION}.csv"


def cav_sin_filtro(force=False, verbose=True):
    """
    CAV = Σ|a| / Fs de la señal cruda completa, sin filtro de banda, por medición y canal [g·s].

    Devuelve ``(rec, win)``:

    * ``rec``: CAV de la medición completa, con las columnas de diagnóstico ``offset`` (media de la señal [g])
      y ``CAV_centrado`` (Σ|a − media| / Fs, el CAV si se quitara el offset);
    * ``win``: CAV por ventana no traslapada de ``CAV_WIN_S`` s (``CAV_1min``), como en ``ensure_cache``.

    Cachés propias (``CAV_SF_CSV`` y ``CAV_SF_WIN_CSV``), incrementales.
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    if not force and (_channels_changed(CAV_SF_CSV) or _channels_changed(CAV_SF_WIN_CSV)):
        print("Los canales de la caché no coinciden con SENSOR_COLUMNS: se recalcula todo.")
        force = True
    if force:
        for p in (CAV_SF_CSV, CAV_SF_WIN_CSV):
            if os.path.exists(p):
                os.remove(p)
    done = set(_read(CAV_SF_CSV)["registro"]) if os.path.exists(CAV_SF_CSV) else set()
    todo = [r for r in list_records() if r not in done]
    if verbose:
        print(f"CAV sin filtro · mediciones: {len(done) + len(todo)} | en caché: {len(done)} | por procesar: {len(todo)}")
    n_win = int(CAV_WIN_S * FS)
    for k, folder in enumerate(todo, 1):
        try:
            df = read_raw(folder)
        except Exception as e:
            print(f"  [{folder}] ERROR: {e}")
            continue
        t0, rows, win = folder_to_datetime(folder), [], []
        for ch in SENSOR_COLUMNS:
            x = df[ch].to_numpy(float)
            x = x[~np.isnan(x)]
            valid = len(x) > 0 and np.std(x) > DEAD_STD
            a = np.abs(x)
            rows.append({"timestamp": t0, "registro": folder, "channel": ch, "sensor": ch.rsplit("-", 1)[0],
                         "axis": ch.rsplit("-", 1)[1], "duration_s": len(x) / FS, "valid": valid,
                         "CAV": a.sum() / FS if valid else np.nan,
                         "offset": x.mean() if valid else np.nan,
                         "CAV_centrado": np.abs(x - x.mean()).sum() / FS if valid else np.nan})
            if valid:
                m = len(a) // n_win
                cav_w = a[: m * n_win].reshape(m, n_win).sum(axis=1) / FS
                win += [{"timestamp": t0, "registro": folder, "channel": ch, "ventana": i,
                         "t_ini_s": i * CAV_WIN_S, "CAV_1min": c} for i, c in enumerate(cav_w)]
        _append(rows, CAV_SF_CSV)
        _append(win, CAV_SF_WIN_CSV)
        if verbose and (k % 20 == 0 or k == len(todo)):
            print(f"  {k}/{len(todo)} {folder}")
    return _read(CAV_SF_CSV), _read(CAV_SF_WIN_CSV)
