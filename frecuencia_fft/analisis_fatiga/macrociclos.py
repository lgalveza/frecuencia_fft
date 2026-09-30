"""
Conteo de macro ciclos en registros de esfuerzo (strain gauges).
 
Dos métodos complementarios:
  1) Histéresis (Schmitt trigger) sobre la señal filtrada: cuenta "eventos de carga"
     que salen del reposo, superan un umbral alto y regresan bajo un umbral bajo.
  2) Rainflow (ASTM E1049) sobre la señal filtrada: ciclos completos y medios ciclos,
     descartando los de rango menor a un mínimo (útil para fatiga).
 
Uso desde un notebook:
    from frecuencia_fft.analisis_fatiga import macrociclos
    res = macrociclos.analizar_fatiga_df(df_stress, fs=Fs)   # o col_t="Tiempo"
    res["resumen"], res["ciclos"], res["rainflow"], res["abiertos"], res["detalle"]

Varias mediciones (acumulado):
    res = None
    for folder in subfolders:
        res_med = macrociclos.analizar_fatiga_df(df_stress, fs=Fs)
        res = macrociclos.acumular_fatiga(res, res_med, folder)
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
 
 
 
# ---------------------------------------------------------------- preprocesamiento
def filtrar_cuasiestatico(t, s, fc=0.3, orden=4):
    """Pasa-bajos Butterworth de fase cero: deja solo la componente cuasi-estática."""
    fs = 1.0 / np.median(np.diff(t))
    sos = butter(orden, fc, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, s), fs
 
 
def estimar_esfuerzo_reposo(s, bins=200):
    """Nivel de reposo = moda del histograma (el sensor pasa la mayor parte del tiempo ahí)."""
    h, e = np.histogram(s, bins=bins)
    i = np.argmax(h)
    return 0.5 * (e[i] + e[i + 1])
 
 
# ---------------------------------------------------------------- método 1: histéresis
def detectar_macrociclos_histeresis(t, sf, base, f_alto=0.6, f_bajo=0.3, dur_min=5.0,
                                    amp=None, ventana_valle=30.0, amp_min=1.0):
    """
    Umbrales relativos a la amplitud A = percentil 99.5 del |sf - base|.
    Un macro ciclo = cruce hacia afuera del umbral alto + retorno bajo el umbral bajo.
    Funciona para excursiones positivas o negativas respecto a la base.
 
    Salida por ciclo:
      s_ext        esfuerzo extremo del ciclo (pico)
      s_valle_ini  valle previo (reposo antes de cargar)
      s_valle_fin  valle posterior (reposo después de descargar)
      dsig_base    |s_ext - base|         -> diferencia respecto al reposo nominal
      dsig_carga   |s_ext - s_valle_ini|  -> rango de la subida
      dsig_descarga|s_ext - s_valle_fin|  -> rango de la bajada
      dsig         min(carga, descarga)   -> rango del macro ciclo cerrado
    Los valles se buscan como máximo 'ventana_valle' segundos antes/después del ciclo.
    """
    d = sf - base
    signo = 1.0 if np.percentile(d, 99.5) >= -np.percentile(d, 0.5) else -1.0
    d = signo * d
    A = amp if amp is not None else np.percentile(d, 99.5)
    u_alto, u_bajo = f_alto * A, f_bajo * A
    if A < amp_min:   # señal sin macro ciclos (solo ruido/vibración): no contar
        return pd.DataFrame(), None, (base + signo * u_alto, base + signo * u_bajo)
 
    # 1) detectar eventos (índices de inicio y fin)
    eventos, estado, k_ini = [], "reposo", None
    for k in range(len(d)):
        if estado == "reposo" and d[k] > u_alto:
            j = k
            while j > 0 and d[j] > u_bajo:   # retroceder al inicio real del evento
                j -= 1
            estado, k_ini = "cargado", j
        elif estado == "cargado" and d[k] < u_bajo:
            if t[k] - t[k_ini] >= dur_min:
                eventos.append((k_ini, k))
            estado = "reposo"
    k_abierto = k_ini if estado == "cargado" else None
 
    # 2) picos y valles de cada evento
    dt = np.median(np.diff(t))
    nv = max(1, int(ventana_valle / dt))
    lims = [ini for ini, _ in eventos] + ([k_abierto] if k_abierto is not None else [])
    ciclos = []
    for n, (ini, fin) in enumerate(eventos):
        prev_fin = max(eventos[n - 1][1] if n > 0 else 0, ini - nv)
        sig_ini = min(lims[n + 1] if n + 1 < len(lims) else len(d), fin + nv)
        v_ini = d[prev_fin:ini + 1].min()          # valle antes de cargar
        v_fin = d[fin:max(sig_ini, fin + 1)].min() # valle después de descargar
        pk = d[ini:fin + 1].max()
        ciclos.append(dict(
            t_ini=t[ini], t_fin=t[fin],
            s_ext=base + signo * pk,
            s_valle_ini=base + signo * v_ini,
            s_valle_fin=base + signo * v_fin,
            dsig_base=pk,
            dsig_carga=pk - v_ini,
            dsig_descarga=pk - v_fin,
            dsig=min(pk - v_ini, pk - v_fin),
        ))
 
    abierto = None
    if k_abierto is not None:   # el registro terminó con la estructura cargada
        prev_fin = max(eventos[-1][1] if eventos else 0, k_abierto - nv)
        v_ini = d[prev_fin:k_abierto + 1].min()
        pk = d[k_abierto:].max()
        abierto = dict(t_ini=t[k_abierto], t_fin=t[-1], s_ext=base + signo * pk,
                       s_valle_ini=base + signo * v_ini,
                       dsig_base=pk, dsig_carga=pk - v_ini)
 
    umbrales = (base + signo * u_alto, base + signo * u_bajo)
    return pd.DataFrame(ciclos), abierto, umbrales
 
 
# ---------------------------------------------------------------- método 2: rainflow
def extraer_inversiones(x, histeresis=0.0):
    """Extrae picos y valles, ignorando oscilaciones menores a 'histeresis'."""
    rev, dir_ = [x[0]], 0
    for v in x[1:]:
        if dir_ == 0:
            if v - rev[0] > histeresis:   rev.append(v); dir_ = 1
            elif rev[0] - v > histeresis: rev.append(v); dir_ = -1
        elif dir_ == 1:
            if v > rev[-1]:                  rev[-1] = v
            elif rev[-1] - v > histeresis:   rev.append(v); dir_ = -1
        else:
            if v < rev[-1]:                  rev[-1] = v
            elif v - rev[-1] > histeresis:   rev.append(v); dir_ = 1
    return np.array(rev)
 
 
def conteo_rainflow(rev):
    """Rainflow de 3 puntos (ASTM E1049-85). Devuelve lista (rango, media, conteo)."""
    pila, out = [], []
    for p in rev:
        pila.append(p)
        while len(pila) >= 3:
            X = abs(pila[-1] - pila[-2])
            Y = abs(pila[-2] - pila[-3])
            if X < Y:
                break
            if len(pila) == 3:
                out.append((Y, 0.5 * (pila[-2] + pila[-3]), 0.5))
                pila.pop(0)
            else:
                out.append((Y, 0.5 * (pila[-2] + pila[-3]), 1.0))
                del pila[-3:-1]
    for i in range(len(pila) - 1):
        out.append((abs(pila[i + 1] - pila[i]), 0.5 * (pila[i + 1] + pila[i]), 0.5))
    return pd.DataFrame(out, columns=["dsig", "s_media", "conteo"])
 
 
def contar_macrociclos_rainflow(sf, rango_min):
    rev = extraer_inversiones(sf, histeresis=0.1 * rango_min)
    rf = conteo_rainflow(rev)
    rf["s_max"] = rf["s_media"] + rf["dsig"] / 2
    rf["s_min"] = rf["s_media"] - rf["dsig"] / 2
    macro = rf[rf["dsig"] >= rango_min][["dsig", "s_max", "s_min", "s_media", "conteo"]]
    return macro, macro["conteo"].sum()
 
 
# ---------------------------------------------------------------- análisis completo
def analizar_fatiga_senal(t, s, fc=0.3, f_alto=0.6, f_bajo=0.3, rango_min_frac=0.3,
                          amp_min=1.0, amp=None, titulo="", graficar=True, verbose=True):
    """
    amp_min : amplitud mínima [MPa] para considerar que hay macro ciclos.
              Evita contar ruido en canales sin carga.
    amp     : amplitud fija por sensor (opcional); si None se estima del registro.
    """
    t, s = np.asarray(t, float), np.asarray(s, float)
    # NaN: recortar extremos e interpolar huecos interiores (el filtro requiere
    # muestreo uniforme, así que no se eliminan muestras intermedias)
    ok = np.isfinite(s) & np.isfinite(t)
    if ok.sum() < 10:
        raise ValueError("señal vacía o casi sin datos válidos")
    i0, i1 = np.argmax(ok), len(ok) - np.argmax(ok[::-1])
    t, s, ok = t[i0:i1], s[i0:i1], ok[i0:i1]
    if not ok.all():
        s = np.interp(t, t[ok], s[ok])
    sf, fs = filtrar_cuasiestatico(t, s, fc)
    # remuestreo a ~20·fc Hz: la señal filtrada no tiene contenido sobre fc
    paso = max(1, int(fs / (20 * fc)))
    t_d, sf_d = t[::paso], sf[::paso]
    base = estimar_esfuerzo_reposo(sf_d)
 
    ciclos, abierto, (u_alto, u_bajo) = detectar_macrociclos_histeresis(
        t_d, sf_d, base, f_alto, f_bajo, amp=amp, amp_min=amp_min)
    rango_total = np.percentile(sf_d, 99.5) - np.percentile(sf_d, 0.5)
    rango_min = max(rango_min_frac * rango_total, amp_min)
    rf_macro, n_rf = contar_macrociclos_rainflow(sf_d, rango_min)
 
    if verbose:
        print(f"\n=== {titulo} ===")
        print(f"fs = {fs:.1f} Hz | base = {base:.2f} MPa | rango total ≈ {rango_total:.2f} MPa")
        print(f"[Histéresis] macro ciclos completos: {len(ciclos)}"
              + (f"  (+1 abierto desde t={abierto['t_ini']:.0f} s)" if abierto else ""))
        if len(ciclos):
            print(ciclos.round(2).to_string(index=False))
        if abierto:
            print(f"  Ciclo abierto: Δσ_carga = {abierto['dsig_carga']:.2f} MPa, "
                  f"Δσ_base = {abierto['dsig_base']:.2f} MPa (sin descarga registrada)")
        print(f"[Rainflow]  ciclos con Δσ ≥ {rango_min:.2f} MPa: {n_rf:.1f} "
              f"({(rf_macro.conteo == 1).sum()} completos, {(rf_macro.conteo == 0.5).sum()} medios)")
        if len(rf_macro):
            print(rf_macro.sort_values("dsig", ascending=False).round(2).to_string(index=False))
 
    if graficar:
        fig, ax = plt.subplots(figsize=(13, 4.5))
        ax.plot(t, s, lw=0.5, color="0.7", label="Señal original")
        ax.plot(t, sf, lw=1.4, color="C0", label=f"Filtrada ({fc} Hz)")
        ax.axhline(base, ls=":", c="k", lw=1, label=f"Base {base:.2f} MPa")
        ax.axhline(u_alto, ls="--", c="C3", lw=1, label="Umbral alto")
        ax.axhline(u_bajo, ls="--", c="C2", lw=1, label="Umbral bajo")
        for i, c in ciclos.iterrows():
            ax.axvspan(c.t_ini, c.t_fin, color="C1", alpha=0.2)
            ax.text(0.5 * (c.t_ini + c.t_fin), u_alto,
                    f"{i + 1}\nΔσ={c.dsig:.2f}",
                    ha="center", va="bottom", fontsize=10, weight="bold")
        if abierto:
            ax.axvspan(abierto["t_ini"], abierto["t_fin"], color="C1", alpha=0.08, hatch="//")
        ax.set(xlabel="Tiempo [s]", ylabel="Esfuerzo [MPa]",
               title=f"{titulo} | {len(ciclos)} macro ciclos (histéresis), "
                     f"{n_rf:.1f} (rainflow)")
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
    else:
        fig = None
    return dict(ciclos=ciclos, abierto=abierto, rainflow=rf_macro, n_rf=n_rf, fig=fig,
                fs=fs, base=base, rango_total=rango_total, rango_min=rango_min,
                t=t, s=s, sf=sf, umbrales=(u_alto, u_bajo))
 
 
 
# ---------------------------------------------------------------- DataFrame multicanal
def analizar_fatiga_df(df, col_t=None, columnas=None, fs=None, carpeta_fig=None,
                       verbose=False, **kw):
    """
    Analiza cada columna de 'df' como una señal de esfuerzo independiente.
 
    df         : DataFrame con una columna por sensor.
    col_t      : nombre de la columna de tiempo [s]. Si None, se usa el índice;
                 si el índice no es numérico/tiempo, se construye con 'fs'.
    columnas   : lista de columnas a analizar (por defecto todas las numéricas salvo col_t).
    fs         : frecuencia de muestreo [Hz], solo si no hay columna/índice de tiempo.
    carpeta_fig: si se entrega, guarda un PNG por señal en esa carpeta.
    **kw       : parámetros de analizar_fatiga_senal() (fc, f_alto, f_bajo, rango_min_frac, amp_min, ...).
                 'amp' puede ser un dict {columna: amplitud} para fijarla por sensor.
 
    Devuelve dict con:
      resumen   : una fila por señal (conteos, tensiones máx/mín y Δσ máx/medio)
      ciclos    : todos los ciclos de histéresis, con columna 'senal'
      rainflow  : todos los ciclos rainflow, con columna 'senal'
      abiertos  : ciclos abiertos al final del registro, con columna 'senal'
    """
    # ---- vector de tiempo
    if col_t is not None:
        t = df[col_t].to_numpy(float)
    elif isinstance(df.index, pd.DatetimeIndex):
        t = (df.index - df.index[0]).total_seconds().to_numpy()
    elif pd.api.types.is_numeric_dtype(df.index) and fs is None:
        t = df.index.to_numpy(float)
    else:
        if fs is None:
            raise ValueError("Entregar col_t, un índice de tiempo o fs.")
        t = np.arange(len(df)) / fs
 
    if columnas is None:
        columnas = [c for c in df.select_dtypes("number").columns if c != col_t]
 
    amp_por_col = kw.pop("amp", None)
    if carpeta_fig:
        os.makedirs(carpeta_fig, exist_ok=True)
 
    filas, l_ciclos, l_rf, l_abiertos = [], [], [], []
    detalle = {}   # señales y umbrales por canal, para graficar_macrociclos_medicion()
    for col in columnas:
        amp = amp_por_col.get(col) if isinstance(amp_por_col, dict) else amp_por_col
        try:
            r = analizar_fatiga_senal(t, df[col].to_numpy(float), titulo=str(col), amp=amp,
                                      graficar=bool(carpeta_fig), verbose=verbose, **kw)
        except Exception as e:                      # canal vacío, constante, etc.
            filas.append(dict(senal=col, error=str(e)))
            continue
 
        c, rf = r["ciclos"], r["rainflow"]
        detalle[col] = {k: r[k] for k in ("t", "s", "sf", "base", "umbrales", "ciclos",
                                          "abierto", "n_rf")}
        filas.append(dict(
            senal=col,
            base=r["base"],
            s_max=np.max(r["s"]),       # tensión máxima registrada (señal original)
            s_min=np.min(r["s"]),       # tensión mínima registrada (señal original)
            n_histeresis=len(c),
            ciclo_abierto=r["abierto"] is not None,
            dsig_max_hist=c["dsig"].max() if len(c) else np.nan,
            dsig_medio_hist=c["dsig"].mean() if len(c) else np.nan,
            n_rainflow=r["n_rf"],
            dsig_max_rf=rf["dsig"].max() if len(rf) else np.nan,
            dsig_min_rf_filtro=r["rango_min"],
            error=None,
        ))
        if len(c):
            l_ciclos.append(c.assign(senal=col))
        if len(rf):
            l_rf.append(rf.assign(senal=col))
        if r["abierto"]:
            l_abiertos.append(dict(senal=col, **r["abierto"]))
        if r["fig"] is not None:
            r["fig"].savefig(os.path.join(carpeta_fig, f"{col}_macrociclos.png"), dpi=150)
            plt.close(r["fig"])
 
    def _cat(lst):
        if not lst:
            return pd.DataFrame()
        out = pd.concat(lst, ignore_index=True)
        return out[["senal"] + [x for x in out.columns if x != "senal"]]
 
    resumen = pd.DataFrame(filas)
    if "error" in resumen and resumen["error"].isna().all():
        resumen = resumen.drop(columns="error")
    return dict(resumen=resumen, ciclos=_cat(l_ciclos), rainflow=_cat(l_rf),
                abiertos=pd.DataFrame(l_abiertos), detalle=detalle)
 
 
# ---------------------------------------------------------------- acumulado de mediciones
def acumular_fatiga(res, res_med, medicion):
    """
    Agrega el resultado de una medición (salida de analizar_fatiga_df) al acumulado 'res'.

    res      : acumulado previo (None en la primera medición).
    res_med  : resultado de analizar_fatiga_df() para la medición actual.
    medicion : identificador de la medición (p. ej. "E7_2026_08_13_080002").

    Devuelve un nuevo dict con:
      resumen      : una fila por sensor con el total de todas las mediciones
                     (ciclos sumados; tensiones y Δσ con el máximo o mínimo registrado)
      por_medicion : el resumen de cada medición, con columna 'medicion'
      ciclos, rainflow, abiertos : tablas de todas las mediciones, con columna 'medicion'
    """
    res = dict(res) if res is not None else {}
    nuevas = {"por_medicion": res_med["resumen"], "ciclos": res_med["ciclos"],
              "rainflow": res_med["rainflow"], "abiertos": res_med["abiertos"]}
    for k, df in nuevas.items():
        previo = res.get(k, pd.DataFrame())
        if len(df):
            df = df.assign(medicion=medicion)
            df = df[["medicion"] + [c for c in df.columns if c != "medicion"]]
            previo = df if previo.empty else pd.concat([previo, df], ignore_index=True)
        res[k] = previo
    res["resumen"] = resumir_fatiga_total(res["por_medicion"])
    return res


def resumir_fatiga_total(por_medicion):
    """
    Resumen por sensor de todas las mediciones:
      n_histeresis, n_rainflow, n_ciclos_abiertos : suma de ciclos
      s_max / s_min         : tensión máxima / mínima registrada y la medición donde ocurrió
      dsig_max_hist / _rf   : mayor rango de macro ciclo (histéresis / rainflow)
    """
    pm = por_medicion
    if pm.empty:
        return pd.DataFrame()
    err = pm["error"].notna() if "error" in pm else pd.Series(False, index=pm.index)
    ok = pm[~err]
    g = ok.groupby("senal", sort=False)
    total = pd.DataFrame({
        "n_mediciones": g.size(),
        "n_histeresis": g["n_histeresis"].sum().astype(int),
        "n_rainflow": g["n_rainflow"].sum(),
        "n_ciclos_abiertos": g["ciclo_abierto"].apply(lambda x: int(x.astype(bool).sum())),
        "s_max": g["s_max"].max(),
        "medicion_s_max": ok.loc[g["s_max"].idxmax(), "medicion"].values,
        "s_min": g["s_min"].min(),
        "medicion_s_min": ok.loc[g["s_min"].idxmin(), "medicion"].values,
        "dsig_max_hist": g["dsig_max_hist"].max(),
        "dsig_max_rf": g["dsig_max_rf"].max(),
    })
    total["n_errores"] = pm[err].groupby("senal").size().reindex(total.index, fill_value=0)
    return total.rename_axis("senal").reset_index()


def exportar_fatiga_excel(res, ruta):
    """Guarda las tablas de analizar_fatiga_df() o acumular_fatiga() en un Excel (una hoja c/u)."""
    with pd.ExcelWriter(ruta) as xw:
        for hoja in ("resumen", "por_medicion", "ciclos", "rainflow", "abiertos"):
            if hoja in res and len(res[hoja]):
                res[hoja].round(3).to_excel(xw, sheet_name=hoja, index=False)
