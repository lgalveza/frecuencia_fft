from datetime import datetime
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from frecuencia_fft.freq_track.freq_tracking import calculate_interval_deltas


def parse_timestamps_to_datetimes(ts_list):
    """
    Convierte 'E2_2026_09_01_080053' (<prefijo>_YYYY_MM_DD_HHMMSS) en datetime.
    Devuelve None para las entradas que no siguen el patrón.
    """
    dts = []
    for ts in ts_list:
        try:
            dts.append(datetime.strptime("_".join(ts.split("_")[-4:]), "%Y_%m_%d_%H%M%S"))
        except ValueError:
            dts.append(None)
    return dts


DIRECTION_LABELS = {"X": "E-O", "Y": "N-S", "Z": "Arriba-Abajo"}


def plot_tracked_modal_freqs(tracked_modal_freqs, directions=("X", "Y", "Z"),
                             max_freq=30, title="Frecuencias modales identificadas (FDD)",
                             direction_labels=DIRECTION_LABELS, save_folder=None,
                             save_prefix="tracking_frecuencias_FDD", show=True):
    """
    Grafica la evolución temporal de las frecuencias identificadas por FDD.

    Una figura independiente por dirección (fecha de medición en el eje X), un punto
    por cada frecuencia identificada en cada medición. Los modos no se colorean por
    índice porque el orden de FDD es por frecuencia, no por modo estructural.

    Parameters
    ----------
    tracked_modal_freqs : dict
        {'X': [[f1, f2, ...], ...], 'Y': [...], 'Z': [...], 'timestamps': [...]}
        Una lista de frecuencias por medición y dirección; 'timestamps' con el
        formato <prefijo>_YYYY_MM_DD_HHMMSS.
    directions : iterable of str
        Direcciones a graficar (una figura cada una).
    max_freq : float, optional
        Límite superior del eje Y [Hz] (None = automático).
    direction_labels : dict
        Nombre mostrado para cada dirección, p.ej. {'X': 'E-O'}.
    save_folder : str, optional
        Carpeta donde guardar las figuras; si es None no se guardan.
    save_prefix : str
        Prefijo del archivo; se guarda como <save_prefix>_<etiqueta>.png.
    show : bool
        Si True muestra las figuras, si False las cierra.

    Returns
    -------
    dict
        {dirección: (fig, ax)}
    """
    timestamps = list(tracked_modal_freqs["timestamps"])
    dts = parse_timestamps_to_datetimes(timestamps)
    use_dates = all(d is not None for d in dts)
    x_vals = dts if use_dates else np.arange(len(timestamps))

    directions = [d for d in directions if len(tracked_modal_freqs.get(d, [])) > 0]
    figures = {}

    for direction in directions:
        label = direction_labels.get(direction, direction)
        fig, ax = plt.subplots(figsize=(12, 4.5))
        per_meas = tracked_modal_freqs[direction]
        if len(per_meas) != len(timestamps):
            print(f"[WARN] Dirección {direction}: {len(per_meas)} mediciones vs "
                  f"{len(timestamps)} timestamps — se usa el mínimo.")
        xs, ys = [], []
        for x, freqs in zip(x_vals, per_meas):
            freqs = np.asarray(freqs, dtype=float)
            freqs = freqs[np.isfinite(freqs)]
            xs.extend([x] * len(freqs))
            ys.extend(freqs)

        ax.scatter(xs, ys, s=36, color="#2a78d6", edgecolors="#fcfcfb",
                   linewidths=1.0, zorder=3)
        ax.set_title(f"{title} | Dirección {label}", loc="left", fontsize=12,
                     color="#0b0b0b")
        ax.set_ylabel("Frecuencia [Hz]", color="#52514e")
        if max_freq is not None:
            ax.set_ylim(0, max_freq)
        ax.grid(True, axis="y", color="#e4e3df", linewidth=0.8, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#b5b4ae")
        ax.tick_params(colors="#52514e")

        if use_dates:
            locator = mdates.AutoDateLocator()
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
            ax.set_xlabel("Fecha de medición", color="#52514e")
        else:
            ax.set_xticks(x_vals)
            ax.set_xticklabels(timestamps, rotation=45, ha="right")
            ax.set_xlabel("Medición", color="#52514e")

        fig.tight_layout()

        if save_folder is not None:
            os.makedirs(save_folder, exist_ok=True)
            save_path = os.path.join(save_folder, f"{save_prefix}_{label}.png")
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"[INFO] Saved figure: {save_path}")

        if show:
            plt.show()
        else:
            plt.close(fig)
        figures[direction] = (fig, ax)

    return figures


def parse_timestamps_to_labels(ts_list):
    """
    Formatea 'E7_2026_05_01_080002' en '01-05' (solo Día-Mes, sin hora).
    """
    clean_labels = []
    for ts in ts_list:
        try:
            parts = ts.split('_')
            # parts[3] es el Día, parts[2] es el Mes
            label = f"{parts[3]}-{parts[2]}"
            clean_labels.append(label)
        except Exception:
            clean_labels.append(ts)
    return clean_labels

def plot_oma_modes_by_interval(timestamps, history_modal_freq, intervals, direction="Este-Oeste", save_folder=None):
    """
    Plots structural variations and safely saves the figures if a save_folder is provided.
    Filters out extreme deviations past -5%, flattens positive ones to 0, 
    and omits hours from labels.
    """
    x_positions = np.arange(len(timestamps))
    clean_labels = np.array(parse_timestamps_to_labels(timestamps))
    
    # Calculate the deviations relative to the limit bounds
    delta_f_percent = calculate_interval_deltas(history_modal_freq, intervals)
    modes_to_plot = min(len(intervals), delta_f_percent.shape[1])
    
    markers = ['o', 's', '^', 'D']
    thresholds = [
        (-5, 'gold', 'Exceso del -5%'), (-10, 'orange', 'Exceso del -10%'), (-15, 'red', 'Exceso del -15%')
    ]
    
    max_visible_labels = 15 
    step = max(1, len(timestamps) // max_visible_labels)
    
    for m in range(modes_to_plot):
        fig, ax = plt.subplots(figsize=(12, 5))
        lower_lim, upper_lim = intervals[m]
        
        # 1. Copia de las variaciones del modo actual
        mode_delta = delta_f_percent[:, m].copy()
        
        # ─── FILTRO DE ANOMALÍAS por debajo de -5% ───────────────────
        # Si el drop es un artefacto numérico masivo por debajo de -5%, se limpia con NaN
        mode_delta[mode_delta < -5.0] = np.nan
        
        # 2. Definir colores: Negativos en Azul, Seguros/Positivos en Celeste
        point_colors = np.where(mode_delta <= 0, 'blue', 'skyblue')
        
        # 3. Aplanar variaciones positivas remanentes a exactamente 0.0
        mode_delta[mode_delta >= 0] = 0.0
        
        # Graficar línea de tendencia (gris claro neutro)
        ax.scatter(x_positions, mode_delta, color='lightgray', linestyle='-', alpha=0.7, zorder=2)
        
        # Graficar los puntos (los NaNs se ignoran automáticamente)
        ax.scatter(x_positions, mode_delta, 
                   c=point_colors, marker=markers[m % len(markers)], s=50, zorder=3)
        
        # Líneas de límites/umbrales
        for val, color, label in thresholds:
            ax.axhline(y=val, color=color, linestyle='--', label=label, zorder=1)
        
        # Línea base en 0%
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5, label='Zona Segura (Dentro de Límites)', zorder=1)
                
        ax.set_title(f"Desviación Externa de Frecuencia - MODO {m+1} | Dirección {direction.upper()}")
        ax.set_xlabel("Mediciones Consecutivas")
        ax.set_ylabel("Desviación Fuera de Límites Delta f [%]")
        
        ax.set_xticks(x_positions[::step])
        ax.set_xticklabels(clean_labels[::step], rotation=45, ha='right')
        
        # Límites del eje Y ajustados
        min_y = min(-16, np.nanmin(mode_delta) - 2) if not np.isnan(np.nanmin(mode_delta)) else -16
        ax.set_ylim(min_y, 1) 
        
        ax.grid(True, linestyle=':', alpha=0.6, zorder=0)
        ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
        
        plt.tight_layout()
        
        # ─── SECCIÓN PARA GUARDAR LA FIGURA ──────────────────────────────────
        if save_folder is not None:
            # Asegura que la carpeta exista en tu directorio de trabajo
            os.makedirs(save_folder, exist_ok=True)
            
            # Genera un nombre de archivo dinámico e inequívoco
            filename = f"Desviacion_Modo_{m+1}_{direction.replace(' ', '_')}.png"
            filepath = os.path.join(save_folder, filename)
            
            # Guarda el gráfico antes de mostrarlo
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"✔ Gráfico guardado exitosamente en: {filepath}")
        # ─────────────────────────────────────────────────────────────────────
        
        plt.show()