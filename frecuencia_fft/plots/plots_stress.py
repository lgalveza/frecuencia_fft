import os
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch, Rectangle
from pathlib import Path

def _per_column(value, columns, default=None):
    """Turn a scalar / list / dict option into one value per column."""
    if value is None or np.isscalar(value) or isinstance(value, str):
        return [value if value is not None else default] * len(columns)
    if isinstance(value, dict):
        return [value.get(c, default) for c in columns]
    value = list(value)
    if len(value) != len(columns):
        raise ValueError(f"Got {len(value)} values for {len(columns)} columns.")
    return value
 
 
def plot_columns(df, time=None, ncols=3, subplot_size=(5, 3), sharex=True,
                 quantity=None, xlabel=None, ylabel=None, suptitle=None,
                 window=None, window_limit=None, window_factor=1.2,
                 symmetric_ylim=True, ylim_margin=1.1,
                 line_kwargs=None, save_path=None, dpi=300,show=True):
    """
    Plot every column of a DataFrame in its own subplot, `ncols` plots per row,
    optionally highlighting a time window with a shaded band and a ±limit box.
 
    Parameters
    ----------
    df : pd.DataFrame
        Data to plot.
    time : str or array-like, optional
        What to use as the x-axis:
          - None        -> the DataFrame index
          - str         -> name of a column in df (that column is not plotted)
          - array-like  -> values of the same length as df
    ncols : int
        Subplots per row (default 3).
    subplot_size : tuple
        (width, height) in inches of each subplot.
    sharex : bool
        Share the x-axis across subplots.
    quantity : str, optional
        Added to each title as "<column> | <quantity>", e.g. "esfuerzo".
    xlabel : str, optional
        X label for every subplot. Defaults to the index name.
    ylabel : str, list or dict, optional
        Y label(s). str -> all subplots; list -> one per column;
        dict -> {column: label}. Defaults to the column name.
    suptitle : str, optional
        Title for the whole figure.
    window : (t_start, t_end), optional
        Time window to highlight. If None, nothing is drawn.
    window_limit : float, list or dict, optional
        Half-height of the red box (box goes from -limit to +limit).
        If None, it is computed per subplot as window_factor * max(|y|).
    window_factor : float
        Factor used for the automatic window_limit (default 1.2).
    symmetric_ylim : bool
        Make the y-axis symmetric about zero.
    ylim_margin : float
        Y-limits = ylim_margin * max(|y|, window_limit) when symmetric.
    line_kwargs : dict, optional
        Passed to ax.plot for the signal (e.g. {"lw": 0.8, "color": "C0"}).
    save_path : str or Path, optional
        If given, the figure is saved there (format from the extension).
    dpi : int
        Resolution used when saving.
 
    Returns
    -------
    fig, axes : matplotlib Figure and flat array of Axes (one per column)
    """
    # Resolve the time (x-axis) variable
    if time is None:
        t = df.index.values
        time_name = df.index.name
        cols = list(df.columns)
    elif isinstance(time, str):
        if time not in df.columns:
            raise KeyError(f"Column '{time}' not found in df.")
        t = df[time].values
        time_name = time
        cols = [c for c in df.columns if c != time]
    else:
        t = np.asarray(time)
        if len(t) != len(df):
            raise ValueError(f"time has {len(t)} values but df has {len(df)} rows.")
        time_name = getattr(time, "name", None)
        cols = list(df.columns)
 
    n = len(cols)
    if n == 0:
        raise ValueError("DataFrame has no columns to plot.")
 
    if xlabel is None:
        xlabel = str(time_name) if time_name is not None else ""
    ylabels = [yl if yl is not None else str(c)
               for yl, c in zip(_per_column(ylabel, cols), cols)]
    limits = _per_column(window_limit, cols)
    line_kwargs = {"lw": 0.8, **(line_kwargs or {})}
 
    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(subplot_size[0] * ncols, subplot_size[1] * nrows),
        sharex=sharex, squeeze=False,
    )
    axes = axes.ravel()
 
    for ax, col, yl, lim in zip(axes, cols, ylabels, limits):
        y = df[col]
        ax.plot(t, y, **line_kwargs)
 
        ymax = np.nanmax(np.abs(y.values)) if y.notna().any() else 1.0
        top = ymax
 
        if window is not None:
            t0, t1 = window
            if lim is None:
                lim = window_factor * ymax
            ax.axvspan(t0, t1, color="red", alpha=0.15, lw=0, zorder=0)
            ax.add_patch(Rectangle((t0, -lim), t1 - t0, 2 * lim,
                                   fill=False, edgecolor="red", lw=1.5, zorder=3))
            top = max(top, lim)
 
        if symmetric_ylim and top > 0:
            ax.set_ylim(-ylim_margin * top, ylim_margin * top)
 
        ax.set_title(f"{col} | {quantity}" if quantity else str(col))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(yl)
        ax.xaxis.set_tick_params(labelbottom=True)
        ax.grid(True, alpha=0.3)
 
    for ax in axes[n:]:
        ax.set_visible(False)
 
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
 
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    if not show:
        plt.close(fig)
 
    return fig, axes[:n]
 

def graficar_sensores_con_picos(df_stress, time, sensores, folder, datos_procesados, 
                                sensores_por_fila=2, save_file=False, output_dir=".",
                                show=True):
    """
    VISUALIZACIÓN: Toma los datos calculados previamente y genera el reporte gráfico.
    """
    num_sensores = len(sensores)
    nrows = int(np.ceil(num_sensores / sensores_por_fila))
    ncols = 2 * sensores_por_fila
    figsize = (18 * sensores_por_fila, 5.5 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, constrained_layout=True)
    axes = np.atleast_2d(axes)

    for idx, sensor in enumerate(sensores):
        fila = idx // sensores_por_fila
        par = idx % sensores_por_fila

        ax_time = axes[fila, 2 * par]
        ax_fft = axes[fila, 2 * par + 1]

        info = datos_procesados.get(sensor, {"valido": False})

        # Si el procesamiento previo falló o no es válido, apagar ejes
        if not info["valido"]:
            ax_time.axis("off")
            ax_fft.axis("off")
            continue

        # Recorrer datos del diccionario
        ti, tf = info["ti"], info["tf"]
        amp_max = info["amp_max_win"]
        freq = info["freq_fft"]
        amp = info["amp_fft"]
        freq_picos = info["frecuencias_hz"]
        amp_picos = info["amplitudes"]

        # -----------------------------
        # Gráfico de Tiempo
        # -----------------------------
        y = df_stress[sensor].values
        ax_time.plot(time, y, linewidth=0.6)
        ax_time.axvspan(ti, tf, color="red", alpha=0.15)
        ax_time.plot([ti, tf, tf, ti, ti], [-1.2*amp_max, -1.2*amp_max, 1.2*amp_max, 1.2*amp_max, -1.2*amp_max], color="red", linewidth=1.0)

        ax_time.set_title(f"{sensor} | esfuerzo", fontsize=9)
        ax_time.set_xlabel("Tiempo [s]", fontsize=8)
        ax_time.set_ylabel("Esfuerzo [MPa]", fontsize=8)
        ax_time.grid(True)

        # -----------------------------
        # Gráfico de FFT y Picos
        # -----------------------------
        ax_fft.plot(freq, amp, linewidth=0.6, color="tab:blue")
        ax_fft.set_yscale("log")
        ax_fft.set_xlim(0.5, 5)

        # Graficar y anotar los picos que ya vienen calculados
        if freq_picos:
            ax_fft.plot(freq_picos, amp_picos, "ro", markersize=5)
            for f, a in zip(freq_picos, amp_picos):
                ax_fft.annotate(
                    f"{f:.2f} Hz", 
                    xy=(f, a), 
                    xytext=(0, 8), 
                    textcoords="offset points", 
                    ha="center", 
                    fontsize=8, 
                    color="red",
                    weight="bold"
                )

        ax_fft.set_title(f"{sensor} | FFT", fontsize=9)
        ax_fft.set_xlabel("Frecuencia [Hz]", fontsize=8)
        ax_fft.set_ylabel("Amplitud", fontsize=8)
        ax_fft.grid(True)

    # Apagar ejes sobrantes en el grid
    for idx in range(num_sensores, nrows * sensores_por_fila):
        fila = idx // sensores_por_fila
        par = idx % sensores_por_fila
        axes[fila, 2 * par].axis("off")
        axes[fila, 2 * par + 1].axis("off")

    fig.suptitle(f"Medición {folder}: esfuerzo filtrado y FFT por ventana", fontsize=18)

    if save_file:
        os.makedirs(output_dir, exist_ok=True)
        ruta_salida = os.path.join(output_dir, f"Medicion_{folder}_ventanas_FFT.png")
        plt.savefig(ruta_salida, dpi=300, bbox_inches="tight")
        print(f"[OK] Figura guardada en: {ruta_salida}")
    if not show:
        plt.close(fig)

def graficar_ventana_zoom(df_stress, time, sensor, info, titulo=None,
                          save_path=None, show=True, dpi=200):
    """
    Replica la figura: señal completa + ventana destacada + zoom con
    Δσ, frecuencia dominante, σ_max y σ_min.
 
    df_stress : DataFrame con esfuerzos [MPa]
    time      : array de tiempo [s]
    sensor    : nombre de la columna a graficar
    info      : dict de calcular_fft_y_picos para ese sensor
                (usa ti, tf, tension_max, tension_min, tension_diff,
                 frecuencias_hz, amplitudes)
    """
    time = np.asarray(time)
    y = df_stress[sensor].to_numpy()
    ti, tf = info["ti"], info["tf"]
 
    # ── Datos de la ventana ──────────────────────────────────────
    mask = (time >= ti) & (time <= tf)
    t_w, y_w = time[mask], y[mask]
    i_max, i_min = np.nanargmax(y_w), np.nanargmin(y_w)
 
    s_max = info.get("tension_max", y_w[i_max])
    s_min = info.get("tension_min", y_w[i_min])
    ds = info.get("tension_diff", s_max - s_min)
 
    freqs = np.atleast_1d(info.get("frecuencias_hz", []))
    amps = np.atleast_1d(info.get("amplitudes", []))
    if len(freqs) and len(amps) == len(freqs):
        f_dom = freqs[np.nanargmax(amps)]
    elif len(freqs):
        f_dom = freqs[0]
    else:
        f_dom = np.nan
 
    titulo = titulo or sensor
 
    # ── Figura ───────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 4.8),
        gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.28})
    fig.suptitle(titulo, fontsize=14)
 
    # Panel izquierdo: señal completa
    ax1.plot(time, y, lw=0.6, color="tab:blue")
    ax1.axvspan(ti, tf, color="red", alpha=0.15, lw=0)
    ax1.set_title(f"{titulo} | Esfuerzo en el tiempo")
    ax1.set_xlabel("Tiempo [s]")
    ax1.set_ylabel("Esfuerzo [MPa]")
    ax1.set_xlim(time[0] - 0.05 * time[-1], time[-1] * 1.05)
 
    rng = np.nanmax(y_w) - np.nanmin(y_w)
    y0, y1 = np.nanmin(y_w) - 0.05 * rng, np.nanmax(y_w) + 0.05 * rng
    ax1.add_patch(Rectangle((ti, y0), tf - ti, y1 - y0,
                            fill=False, ec="red", lw=1))
 
    # Panel derecho: zoom
    ax2.plot(t_w, y_w, lw=0.6, color="tab:blue")
    ax2.set_xlim(ti, tf)
    ax2.set_ylim(np.nanmin(y_w) - 0.12 * rng, np.nanmax(y_w) + 0.12 * rng)
    ax2.set_title("Zoom ventana estudiada")
    ax2.set_xlabel("Tiempo [s]")
    ax2.set_ylabel("Esfuerzo [MPa]")
 
    # Marcadores y etiquetas σ_max / σ_min
    for idx, val, lab, dy, va in [(i_max, s_max, r"$\sigma_{max}$", 6, "bottom"),
                                  (i_min, s_min, r"$\sigma_{min}$", -6, "top")]:
        tx = t_w[idx]
        ax2.plot(tx, y_w[idx], "o", color="orange", ms=5, zorder=5)
        frac = (tx - ti) / (tf - ti)
        ha = "right" if frac > 0.75 else ("left" if frac < 0.25 else "center")
        ax2.annotate(f"{lab} = {val:.2f} MPa", (tx, y_w[idx]),
                     xytext=(0, dy), textcoords="offset points",
                     ha=ha, va=va, fontsize=10)
 
    # Cuadro de texto
    ax2.text(0.02, 0.97,
             f"Δσ = {ds:.2f} MPa\nf dominante = {f_dom:.2f} Hz",
             transform=ax2.transAxes, va="top", ha="left", fontsize=10,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.3"))
 
    # Líneas de conexión rectángulo → zoom
    for (xa, ya), yb in [((tf, y1), 1), ((tf, y0), 0)]:
        con = ConnectionPatch(xyA=(xa, ya), coordsA=ax1.transData,
                              xyB=(0, yb), coordsB=ax2.transAxes,
                              color="red", lw=1)
        fig.add_artist(con)
 
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def graficar_macrociclos_medicion(res, titulo="", ncols=4, subplot_size=(4.2, 2.4),
                          save_path=None, show=True):
    """
    Figura resumen de analizar_fatiga_df(): un panel por sensor con el registro completo.

    Cada panel muestra la señal original (gris), la filtrada (azul), la base de reposo,
    los umbrales de histéresis y los macro ciclos detectados (bandas naranjas, numeradas).
    El título del panel resume: n° ciclos por histéresis, n° por rainflow y Δσ máx.
    Canales sin macro ciclos se muestran atenuados; canales con error, con un aviso.
    """
    C_RAW, C_FILT, C_CICLO, C_TXT, C_MUTED = "#b5b4ae", "#2a78d6", "#eb6834", "#0b0b0b", "#8a8984"

    resumen = res["resumen"].set_index("senal")
    senales = resumen.index.tolist()
    nrows = int(np.ceil(len(senales) / ncols))
    fig, axes = plt.subplots(nrows, ncols, sharex=True, squeeze=False,
                             figsize=(subplot_size[0] * ncols, subplot_size[1] * nrows))

    for ax, col in zip(axes.flat, senales):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(True, color="0.92", lw=0.6)
        ax.tick_params(labelsize=7, colors=C_MUTED)

        d = res["detalle"].get(col)
        if d is None:   # canal con error (vacío, constante, etc.)
            err = resumen.loc[col].get("error", "")
            ax.text(0.5, 0.5, f"Sin análisis: {err}", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8, color=C_MUTED)
            ax.set_title(str(col), fontsize=9, loc="left", color=C_MUTED)
            continue

        t, ciclos, abierto = d["t"], d["ciclos"], d["abierto"]
        u_alto, u_bajo = d["umbrales"]
        hay_ciclos = len(ciclos) > 0

        ax.plot(t, d["s"], lw=0.4, color=C_RAW)
        ax.plot(t, d["sf"], lw=1.2, color=C_FILT if hay_ciclos else "#52514e")
        ax.axhline(d["base"], ls=":", c=C_TXT, lw=0.8)
        ax.axhline(u_alto, ls="--", c=C_MUTED, lw=0.8)
        ax.axhline(u_bajo, ls="--", c=C_MUTED, lw=0.8, dashes=(2, 2))

        for i, c in ciclos.reset_index(drop=True).iterrows():
            ax.axvspan(c.t_ini, c.t_fin, color=C_CICLO, alpha=0.18, lw=0)
            ax.annotate(f"{i + 1}", xy=(0.5 * (c.t_ini + c.t_fin), 1), xycoords=("data", "axes fraction"),
                        ha="center", va="top", fontsize=7, color=C_TXT, weight="bold")
        if abierto:
            ax.axvspan(abierto["t_ini"], abierto["t_fin"], color=C_CICLO, alpha=0.08,
                       hatch="//", lw=0)

        fila = resumen.loc[col]
        dmax = fila["dsig_max_hist"]
        txt = f"{len(ciclos)} hist · {d['n_rf']:.1f} rf"
        if np.isfinite(dmax):
            txt += f" · Δσmáx {dmax:.1f} MPa"
        ax.set_title(f"{col}   {txt}", fontsize=8.5, loc="left",
                     color=C_TXT if hay_ciclos else C_MUTED)

    for ax in axes.flat[len(senales):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Tiempo [s]", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Esfuerzo [MPa]", fontsize=8)

    # leyenda única para toda la figura
    handles = [
        Line2D([], [], color=C_RAW, lw=1, label="Señal original"),
        Line2D([], [], color=C_FILT, lw=1.5, label="Filtrada (pasa-bajos)"),
        Line2D([], [], color=C_TXT, ls=":", lw=1, label="Base (reposo)"),
        Line2D([], [], color=C_MUTED, ls="--", lw=1, label="Umbral alto"),
        Line2D([], [], color=C_MUTED, lw=1, dashes=(2, 2), label="Umbral bajo"),
        Patch(facecolor=C_CICLO, alpha=0.3, label="Macro ciclo (histéresis)"),
        Patch(facecolor=C_CICLO, alpha=0.1, hatch="//", label="Ciclo abierto"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, 0))

    n_tot = int(resumen["n_histeresis"].sum()) if "n_histeresis" in resumen else 0
    fig.suptitle(f"{titulo}  |  {n_tot} macro ciclos (histéresis) en {len(senales)} sensores",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
