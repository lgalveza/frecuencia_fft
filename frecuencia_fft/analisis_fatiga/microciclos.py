"""
Conteo de micro ciclos en registros de esfuerzo (strain gauges).

Micro ciclo = ciclo rainflow de la componente dinámica de la señal:
    s_dyn = s - sf
donde sf es la señal cuasi-estática (pasa-bajos fc) que usa macrociclos.py.
Es decir, las vibraciones que se montan sobre los macro ciclos de carga.

Para no recalcular el filtro, se parte del resultado de macrociclos.analizar_fatiga_df()
(su 'detalle' guarda s y sf de cada canal).

Uso desde un notebook:
    from frecuencia_fft.analisis_fatiga import macrociclos, microciclos
    res_mic = None
    for folder in subfolders:
        res_med = macrociclos.analizar_fatiga_df(df_stress, fs=Fs)
        res_mic_med = microciclos.analizar_microciclos(res_med)
        res_mic = microciclos.acumular_microciclos(res_mic, res_mic_med, folder)
    res_mic["resumen"]
    microciclos.exportar_microciclos_excel(res_mic, "reports/fatiga_microciclos.xlsx")

Además del conteo se entrega el rango equivalente de Miner
    Δσ_eq = (Σ nᵢ·Δσᵢ^m / Σ nᵢ)^(1/m)
y la suma Σ nᵢ·Δσᵢ^m (proporcional al daño, sin curva S-N).
"""
import numpy as np
import pandas as pd

from frecuencia_fft.analisis_fatiga.macrociclos import extraer_inversiones, conteo_rainflow

# Bordes de los rangos Δσ [MPa] del histograma (fijos para poder sumar mediciones)
BINS_DSIG = (0.5, 1, 2, 5, 10, 20, 50, 100, np.inf)


def _etiquetas_bins(bins):
    return [f"{a:g}-{b:g}" if np.isfinite(b) else f">={a:g}" for a, b in zip(bins[:-1], bins[1:])]


# ---------------------------------------------------------------- una señal
def contar_microciclos(s, sf, dsig_min=0.5, m=3.0, bins=BINS_DSIG):
    """
    Rainflow de la componente dinámica s - sf.

    dsig_min : rango mínimo [MPa] para contar un micro ciclo (bajo esto se considera ruido).
    m        : pendiente S-N para el rango equivalente de Miner.
    bins     : bordes del histograma de rangos [MPa].

    Devuelve (fila_resumen: dict, histograma: dict {etiqueta: conteo}).
    """
    x = np.asarray(s, float) - np.asarray(sf, float)
    rf = conteo_rainflow(extraer_inversiones(x, histeresis=0.1 * dsig_min))
    rf = rf[rf["dsig"] >= dsig_min]
    n, d = rf["conteo"].to_numpy(), rf["dsig"].to_numpy()

    n_tot = n.sum()
    suma_m = float((n * d ** m).sum())
    fila = dict(
        std_dyn=x.std(),                                   # desviación de la componente dinámica
        n_micro=n_tot,
        n_completos=int((n == 1).sum()),
        n_medios=int((n == 0.5).sum()),
        dsig_max_micro=d.max() if len(d) else np.nan,
        dsig_medio_micro=(n * d).sum() / n_tot if n_tot else np.nan,
        dsig_eq_micro=(suma_m / n_tot) ** (1 / m) if n_tot else np.nan,
        suma_n_dsig_m=suma_m,
        dsig_min_filtro=dsig_min,
    )
    idx = np.digitize(d, bins[1:-1]) if len(d) else np.array([], int)
    hist = {e: float(n[idx == i].sum()) for i, e in enumerate(_etiquetas_bins(bins))}
    return fila, hist


# ---------------------------------------------------------------- una medición
def analizar_microciclos(res_macro, dsig_min=0.5, m=3.0, bins=BINS_DSIG):
    """
    Micro ciclos de todos los canales de una medición.

    res_macro : salida de macrociclos.analizar_fatiga_df() (usa res_macro["detalle"]).
    Devuelve dict con:
      resumen    : una fila por señal
      histograma : una fila por señal, una columna por rango de Δσ [MPa]
    """
    filas, hists = [], []
    for col, det in res_macro["detalle"].items():
        fila, hist = contar_microciclos(det["s"], det["sf"], dsig_min=dsig_min, m=m, bins=bins)
        filas.append(dict(senal=col, **fila))
        hists.append(dict(senal=col, **hist))
    return dict(resumen=pd.DataFrame(filas), histograma=pd.DataFrame(hists), m=m)


# ---------------------------------------------------------------- acumulado
def acumular_microciclos(res, res_med, medicion):
    """
    Agrega una medición (salida de analizar_microciclos) al acumulado 'res' (None la primera vez).

    Devuelve dict con:
      resumen          : total por sensor de todas las mediciones
      por_medicion     : resumen de cada medición, con columna 'medicion'
      histograma       : histograma de cada medición, con columna 'medicion'
      histograma_total : histograma sumado por sensor
    """
    res = dict(res) if res is not None else {}
    res["m"] = res_med["m"]
    for k in ("resumen", "histograma"):
        clave = "por_medicion" if k == "resumen" else k
        df = res_med[k]
        if len(df):
            df = df.assign(medicion=medicion)
            df = df[["medicion"] + [c for c in df.columns if c != "medicion"]]
            previo = res.get(clave, pd.DataFrame())
            res[clave] = df if previo.empty else pd.concat([previo, df], ignore_index=True)
    res["resumen"] = resumir_microciclos_total(res["por_medicion"], m=res["m"])
    h = res["histograma"]
    res["histograma_total"] = h.drop(columns="medicion").groupby("senal", sort=False).sum().reset_index()
    return res


def resumir_microciclos_total(por_medicion, m=3.0):
    """
    Resumen por sensor de todas las mediciones:
      n_micro            : micro ciclos sumados
      dsig_max_micro     : mayor rango de micro ciclo y la medición donde ocurrió
      dsig_medio_micro   : rango medio ponderado por número de ciclos
      dsig_eq_micro      : rango equivalente de Miner de todo el período
      suma_n_dsig_m      : Σ n·Δσ^m (proporcional al daño)
      std_dyn_max        : mayor desviación de la componente dinámica en una medición
    """
    pm = por_medicion
    if pm.empty:
        return pd.DataFrame()
    pm = pm.assign(_suma_d=pm["n_micro"] * pm["dsig_medio_micro"].fillna(0))
    g = pm.groupby("senal", sort=False)
    n = g["n_micro"].sum()
    suma_m = g["suma_n_dsig_m"].sum()
    validos = pm.dropna(subset=["dsig_max_micro"])
    gv = validos.groupby("senal", sort=False)
    total = pd.DataFrame({
        "n_mediciones": g.size(),
        "n_micro": n,
        "dsig_max_micro": gv["dsig_max_micro"].max(),
        "medicion_dsig_max": validos.loc[gv["dsig_max_micro"].idxmax(), ["senal", "medicion"]]
                                    .set_index("senal")["medicion"],
        "dsig_medio_micro": g["_suma_d"].sum() / n.replace(0, np.nan),
        "dsig_eq_micro": (suma_m / n.replace(0, np.nan)) ** (1 / m),
        "suma_n_dsig_m": suma_m,
        "std_dyn_max": g["std_dyn"].max(),
    })
    return total.rename_axis("senal").reset_index()


def exportar_microciclos_excel(res, ruta):
    """Guarda las tablas de acumular_microciclos() en un Excel (una hoja c/u)."""
    with pd.ExcelWriter(ruta) as xw:
        for hoja in ("resumen", "histograma_total", "por_medicion", "histograma"):
            if hoja in res and len(res[hoja]):
                res[hoja].round(3).to_excel(xw, sheet_name=hoja, index=False)
