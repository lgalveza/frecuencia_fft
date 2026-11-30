"""
evento_dxd.py
-------------
Procesa por bloques una carpeta de registros .dxd de 1 min (Dewesoft) para el análisis de un evento,
sin cargar toda la señal en memoria (24 h a 500 Hz y 15 canales son ~2.6 GB).

Cada bloque tiene ``archivos_por_bloque`` archivos (30 = 30 min, igual que las mediciones de
``01_FDD_main.ipynb``) más un archivo de margen a cada lado, para que los filtros no tengan efecto de borde.
De cada bloque se guarda solo el tramo central (sin márgenes):

* ``metricas_minuto``: PGA = max|a| y CAV = Σ|a|/Fs por minuto, canal y banda (sin filtro y bandas
  Butterworth orden 4 de fase cero), con la señal cruda en ejes propios del sensor;
* ``envolvente_1s``: max|a| por segundo y canal (para graficar el registro completo);
* ``fdd_100Hz``: señal para el FDD (decimada a ``fs_fdd``, rotada a ejes globales, sin media y filtrada
  ``f1``–``f2``), igual que el preproceso de ``01_FDD_main.ipynb``;
* ``zoom_raw``: señal cruda a 500 Hz dentro de ``ventanas_zoom``;
* ``strain_gauges``: canales SG a su frecuencia propia (10 Hz).

La hora de los .dxd está en UTC y se convierte a ``zona`` (hora local sin zona). Los resultados quedan en
parquet en ``carpeta_cache``; si los parámetros no cambian, la siguiente vez se leen de ahí.
"""
import glob
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.signal import butter, decimate, sosfiltfilt

import dwdatareader as dw

from frecuencia_fft.filters import filters
from frecuencia_fft.rotations import rotations

PRODUCTOS = ["metricas_minuto", "envolvente_1s", "fdd_100Hz", "zoom_raw", "strain_gauges"]


def _leer_dxd(path, columnas, zona):
    """Lee un .dxd y devuelve las columnas pedidas con índice de tiempo local."""
    with dw.open_file(str(path)) as d:
        t_ref = pd.Timestamp(d.info.start_measure_time)   # UTC; el índice son segundos desde aquí
        df = d.dataframe()
    df = df[~df.index.duplicated(keep="first")][columnas].astype("float32")
    df.index = (t_ref + pd.to_timedelta(df.index.to_numpy(), unit="s")).tz_convert(zona).tz_localize(None)
    return df


def _inicio_archivo(path, zona):
    with dw.open_file(str(path)) as d:
        return pd.Timestamp(d.info.start_store_time).tz_convert(zona).tz_localize(None)


def _procesar_bloque(datos, nucleo, acc_cols, sg_cols, fdd_cols, sensors_angles, fs, fs_fdd, f1, f2,
                     sos_bandas, ventanas_zoom):
    ini, fin = nucleo
    acc = datos[acc_cols].dropna(how="all")
    en_nucleo = (acc.index >= ini) & (acc.index < fin)
    out = {}

    # PGA y CAV por minuto (filtro sobre el bloque con márgenes; métricas solo en el núcleo)
    minuto = acc.index[en_nucleo].floor("min")
    filas = []
    for ch in acc_cols:
        x = acc[ch].to_numpy(float)
        senales = {"sin filtro": x, **{b: sosfiltfilt(sos, x) for b, sos in sos_bandas.items()}}
        for b, s in senales.items():
            g = pd.Series(np.abs(s[en_nucleo]), index=minuto).groupby(level=0)
            filas.append(pd.DataFrame({"minuto": g.max().index, "channel": ch, "band": b, "PGA": g.max().values,
                                       "CAV_1min": g.sum().values / fs, "n": g.size().values}))
    out["metricas_minuto"] = pd.concat(filas, ignore_index=True)

    # Envolvente por segundo
    out["envolvente_1s"] = acc[en_nucleo].abs().resample("1s").max().astype("float32")

    # Señal para FDD: decimar → rotar → sin media → pasa-banda, sobre el bloque con márgenes
    q = fs // fs_fdd
    dec = pd.DataFrame({c: decimate(acc[c].to_numpy(float), q, ftype="fir", zero_phase=True) for c in fdd_cols})
    dec.index = acc.index[::q][:len(dec)]
    rot = rotations.apply_rotations(dec, sensors_angles)
    rot.index = dec.index[:len(rot)]
    fil = filters.butter_filter_df(filters.detrend_dataframe(rot), fs_fdd, N=4, f1=f1, f2=f2)
    out["fdd_100Hz"] = fil[(fil.index >= ini) & (fil.index < fin)].astype("float32")

    # Señal cruda en las ventanas de zoom
    trozos = [acc[(acc.index >= max(ini, a)) & (acc.index < min(fin, b))] for a, b in ventanas_zoom
              if a < fin and b > ini]
    out["zoom_raw"] = pd.concat(trozos) if trozos else acc.iloc[:0]

    sg = datos[sg_cols].dropna(how="all")
    out["strain_gauges"] = sg[(sg.index >= ini) & (sg.index < fin)]
    return out


def procesar_evento_dxd(carpeta, carpeta_cache, acc_cols, sg_cols, fdd_cols, sensors_angles, bandas,
                        zona="America/Santiago", fs=500, fs_fdd=100, f1=0.5, f2=7.5, ventanas_zoom=(),
                        archivos_por_bloque=30, forzar=False, verbose=True):
    """Procesa (o lee de la caché) los .dxd de ``carpeta``. Devuelve un dict {producto: DataFrame}."""
    archivos = sorted(glob.glob(os.path.join(carpeta, "*.dxd")))
    if not archivos:
        raise FileNotFoundError(f"No hay archivos .dxd en {carpeta}")
    ventanas_zoom = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in ventanas_zoom]
    meta = {"archivos": len(archivos), "primero": os.path.basename(archivos[0]),
            "ultimo": os.path.basename(archivos[-1]), "acc_cols": list(acc_cols), "sg_cols": list(sg_cols),
            "fdd_cols": list(fdd_cols), "bandas": {k: list(v) for k, v in bandas.items()}, "fs": fs,
            "fs_fdd": fs_fdd, "f1": f1, "f2": f2, "zona": zona,
            "ventanas_zoom": [[str(a), str(b)] for a, b in ventanas_zoom], "archivos_por_bloque": archivos_por_bloque}
    rutas = {p: os.path.join(carpeta_cache, f"{p}.parquet") for p in PRODUCTOS}
    ruta_meta = os.path.join(carpeta_cache, "meta.json")

    if not forzar and os.path.exists(ruta_meta) and all(os.path.exists(r) for r in rutas.values()):
        with open(ruta_meta, encoding="utf-8") as f:
            if json.load(f) == meta:
                if verbose:
                    print(f"Leyendo caché de {carpeta_cache}")
                return {p: pd.read_parquet(r) for p, r in rutas.items()}
        if verbose:
            print("Los parámetros o los archivos cambiaron: se recalcula la caché.")

    sos_bandas = {b: butter(4, lims, btype="bandpass", fs=fs, output="sos") for b, lims in bandas.items()}
    columnas = list(acc_cols) + list(sg_cols)
    n_bloques = int(np.ceil(len(archivos) / archivos_por_bloque))
    partes = {p: [] for p in PRODUCTOS}
    t0 = time.time()
    for k in range(n_bloques):
        lo, hi = k * archivos_por_bloque, min((k + 1) * archivos_por_bloque, len(archivos))
        ini = _inicio_archivo(archivos[lo], zona).floor("min")
        fin = _inicio_archivo(archivos[hi], zona).floor("min") if hi < len(archivos) else pd.Timestamp.max
        datos = pd.concat([_leer_dxd(f, columnas, zona) for f in archivos[max(lo - 1, 0):hi + 1]]).sort_index()
        datos = datos[~datos.index.duplicated(keep="first")]          # los archivos se traslapan ~1 s
        res = _procesar_bloque(datos, (ini, fin), acc_cols, sg_cols, fdd_cols, sensors_angles, fs, fs_fdd,
                               f1, f2, sos_bandas, ventanas_zoom)
        for p in PRODUCTOS:
            partes[p].append(res[p])
        if verbose:
            print(f"  bloque {k + 1}/{n_bloques} · {ini:%d-%m %H:%M} · {time.time() - t0:.0f} s")

    os.makedirs(carpeta_cache, exist_ok=True)
    resultado = {}
    for p in PRODUCTOS:
        df = pd.concat(partes[p], ignore_index=(p == "metricas_minuto"))
        if p != "metricas_minuto":
            df = df[~df.index.duplicated(keep="first")].sort_index()
            df.index.name = "tiempo"
        df.to_parquet(rutas[p])
        resultado[p] = df
    with open(ruta_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    if verbose:
        print(f"Caché guardada en {carpeta_cache} ({time.time() - t0:.0f} s)")
    return resultado
