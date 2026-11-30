"""Figuras para los límites μ ± kσ de acelerómetros (una grilla sensor × eje por banda)."""
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from frecuencia_fft.limits.sigma_limits import LEVEL_COLOR, LEVEL_LABEL, LEVELS

C_DATA, C_MED, C_GRID, C_MUTED = "#2a78d6", "#52514e", "#e4e3df", "#a3a29c"


def _grid(sensors, axes, title, sharex=False):
    fig, ax = plt.subplots(len(sensors), len(axes), figsize=(4.3 * len(axes), 2.7 * len(sensors)),
                           sharex=sharex, constrained_layout=True)
    fig.suptitle(title, fontsize=13)
    return fig, np.atleast_2d(ax)


def _style(a):
    a.grid(True, color=C_GRID, lw=0.6)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.tick_params(labelsize=8)


def _legend(fig, side, extra=None):
    h = [Line2D([], [], color=C_MED, ls="--", lw=1.5, label="media")]
    h += [Line2D([], [], color=LEVEL_COLOR[l], lw=2, label=LEVEL_LABEL[l]) for l in LEVELS]
    h += extra or []
    fig.legend(handles=h, loc="lower center", ncol=len(h), frameon=False, bbox_to_anchor=(0.5, -0.03), fontsize=9)


def _lines(a, row, side, orient="v"):
    draw = a.axvline if orient == "v" else a.axhline
    draw(row["media"], color=C_MED, ls="--", lw=1.3)
    for lvl in LEVELS:
        if side in ("both", "upper"):
            draw(row[f"{lvl}_sup"], color=LEVEL_COLOR[lvl], lw=1.8)
        if side in ("both", "lower"):
            draw(row[f"{lvl}_inf"], color=LEVEL_COLOR[lvl], lw=1.8)


def _save(fig, fname):
    if fname:
        os.makedirs(os.path.dirname(fname), exist_ok=True)
        fig.savefig(fname, dpi=150, bbox_inches="tight")


def plot_hist_grid(df, value, lim, sensors, axes, title, xlabel, side="upper", logx=False, bins=40, fname=None):
    """Histograma por canal con la media y los límites. ``df`` y ``lim`` ya filtrados a una banda."""
    fig, ax = _grid(sensors, axes, title)
    lim = lim.set_index("channel")
    for i, s in enumerate(sensors):
        for j, d in enumerate(axes):
            a, ch = ax[i, j], f"{s}-{d}"
            _style(a)
            x = df.loc[df["channel"] == ch, value].dropna().to_numpy()
            a.set_title(ch, fontsize=10)
            if len(x) < 2 or ch not in lim.index:
                a.text(0.5, 0.5, "sin señal", ha="center", va="center", transform=a.transAxes, color=C_MUTED)
                continue
            row = lim.loc[ch]
            hi = max(x.max(), row["critico_sup"])
            if logx and x.min() > 0:
                b = np.geomspace(x.min(), hi, bins)
                a.set_xscale("log")
            else:
                lo = min(x.min(), row["critico_inf"]) if side == "both" else x.min()
                b = np.linspace(lo, hi, bins)
            a.hist(x, bins=b, color=C_DATA, alpha=0.85, edgecolor="white", lw=0.4)
            _lines(a, row, side, "v")
            a.text(0.98, 0.95, f"n={len(x)}", ha="right", va="top", transform=a.transAxes, fontsize=8,
                   color=C_MED)
            if i == len(sensors) - 1:
                a.set_xlabel(xlabel, fontsize=9)
            if j == 0:
                a.set_ylabel("cantidad", fontsize=9)
    _legend(fig, side)
    _save(fig, fname)
    return fig


def plot_series_grid(df, value, lim, sensors, axes, title, ylabel, side="upper", logy=False, s=8, alpha=0.8,
                     fname=None):
    """Serie temporal por canal con la media y los límites. ``df`` y ``lim`` ya filtrados a una banda."""
    fig, ax = _grid(sensors, axes, title, sharex=True)
    lim = lim.set_index("channel")
    for i, sn in enumerate(sensors):
        for j, d in enumerate(axes):
            a, ch = ax[i, j], f"{sn}-{d}"
            _style(a)
            g = df.loc[df["channel"] == ch].dropna(subset=[value])
            a.set_title(ch, fontsize=10)
            if len(g) < 2 or ch not in lim.index:
                a.text(0.5, 0.5, "sin señal", ha="center", va="center", transform=a.transAxes, color=C_MUTED)
                continue
            a.scatter(g["timestamp"], g[value], s=s, color=C_DATA, alpha=alpha, lw=0)
            _lines(a, lim.loc[ch], side, "h")
            if logy:
                a.set_yscale("log")
            a.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
            if j == 0:
                a.set_ylabel(ylabel, fontsize=9)
    for a in ax[-1]:
        plt.setp(a.get_xticklabels(), rotation=30, ha="right")
    _legend(fig, side)
    _save(fig, fname)
    return fig


def plot_psd_grid(psd, f, channels, sensors, axes, bands, title, f_marks=None, fname=None):
    """PSD mediana por canal (banda P10–P90 sombreada) y las bandas de análisis."""
    fig, ax = _grid(sensors, axes, title, sharex=True)
    shades = ["#f1f0ec", "#e7eef9", "#f6efe0"]
    for i, sn in enumerate(sensors):
        for j, d in enumerate(axes):
            a, ch = ax[i, j], f"{sn}-{d}"
            _style(a)
            a.set_title(ch, fontsize=10)
            p = psd[:, channels.index(ch), :]
            p = p[np.isfinite(p).all(axis=1)]
            if not len(p):
                a.text(0.5, 0.5, "sin señal", ha="center", va="center", transform=a.transAxes, color=C_MUTED)
                continue
            narrow = [v for v in bands.values() if v[1] - v[0] < 25]   # la banda que reúne todas no se sombrea
            for k, (lo, hi) in enumerate(narrow):
                a.axvspan(lo, hi, color=shades[k % 3], zorder=0)
            m = f >= 0.3
            a.fill_between(f[m], np.percentile(p[:, m], 10, axis=0), np.percentile(p[:, m], 90, axis=0),
                           color=C_DATA, alpha=0.2, lw=0)
            a.semilogy(f[m], np.median(p[:, m], axis=0), color=C_DATA, lw=1.0)
            for fm in (f_marks or {}).get(ch, []):
                a.axvline(fm, color=C_MED, lw=0.5, alpha=0.6)
            if i == len(sensors) - 1:
                a.set_xlabel("frecuencia [Hz]", fontsize=9)
            if j == 0:
                a.set_ylabel("PSD [g²/Hz]", fontsize=9)
    _save(fig, fname)
    return fig


def plot_occurrence_grid(curves, sensors, axes, title, min_occ, fname=None):
    """Curva de ocurrencia de picos por canal; ``curves[ch] = (grid, occ, f_tipo)``."""
    fig, ax = _grid(sensors, axes, title, sharex=True)
    for i, sn in enumerate(sensors):
        for j, d in enumerate(axes):
            a, ch = ax[i, j], f"{sn}-{d}"
            _style(a)
            a.set_title(ch, fontsize=10)
            if ch not in curves:
                a.text(0.5, 0.5, "sin señal", ha="center", va="center", transform=a.transAxes, color=C_MUTED)
                continue
            grid, occ, ftip = curves[ch]
            a.plot(grid, 100 * occ, color=C_DATA, lw=1.0)
            a.axhline(100 * min_occ, color=C_MED, ls="--", lw=1)
            for ft in ftip:
                a.plot(ft, 100 * occ[np.argmin(np.abs(grid - ft))], "o", ms=5, color=C_MED,
                       markeredgecolor="white", markeredgewidth=1)
            a.set_ylim(0, 105)
            if i == len(sensors) - 1:
                a.set_xlabel("frecuencia [Hz]", fontsize=9)
            if j == 0:
                a.set_ylabel("ocurrencia [%]", fontsize=9)
    h = [Line2D([], [], color=C_DATA, lw=1.2, label="ocurrencia de picos"),
         Line2D([], [], color=C_MED, ls="--", lw=1, label=f"umbral {100 * min_occ:.0f} %"),
         Line2D([], [], color=C_MED, marker="o", ls="", label="frecuencia tipo")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03), fontsize=9)
    _save(fig, fname)
    return fig


# ── Grilla por canal (strain gauges: un canal por sensor, sin ejes) ─────────────
def _channel_grid(channels, ncols, title, sharex=False):
    nrows = int(np.ceil(len(channels) / ncols))
    fig, ax = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 2.6 * nrows), sharex=sharex,
                           constrained_layout=True)
    fig.suptitle(title, fontsize=13)
    ax = np.atleast_2d(ax)
    for a in ax.flat[len(channels):]:
        a.set_visible(False)
    return fig, ax


def plot_hist_channels(df, value, lim, channels, title, xlabel, side="upper", ncols=4, bins=40, fname=None):
    """Histograma por canal (columna ``channel``) con la media y los límites del lado ``side``."""
    fig, ax = _channel_grid(channels, ncols, title)
    lim = lim.set_index("channel")
    for k, ch in enumerate(channels):
        a = ax.flat[k]
        _style(a)
        a.set_title(ch, fontsize=10)
        x = df.loc[df["channel"] == ch, value].dropna().to_numpy()
        if len(x) < 2 or ch not in lim.index:
            a.text(0.5, 0.5, "sin señal", ha="center", va="center", transform=a.transAxes, color=C_MUTED)
            continue
        row = lim.loc[ch]
        lo = min(x.min(), row["critico_inf"]) if side in ("both", "lower") else x.min()
        hi = max(x.max(), row["critico_sup"]) if side in ("both", "upper") else x.max()
        a.hist(x, bins=np.linspace(lo, hi, bins), color=C_DATA, alpha=0.85, edgecolor="white", lw=0.4)
        _lines(a, row, side, "v")
        a.text(0.98, 0.95, f"n={len(x)}", ha="right", va="top", transform=a.transAxes, fontsize=8, color=C_MED)
        if k >= len(channels) - ncols:
            a.set_xlabel(xlabel, fontsize=9)
        if k % ncols == 0:
            a.set_ylabel("cantidad", fontsize=9)
    _legend(fig, side)
    _save(fig, fname)
    return fig


def plot_series_channels(df, series, channels, title, ylabel, ncols=4, s=8, alpha=0.8, fname=None):
    """
    Serie temporal por canal con la media y los límites.  ``series`` es una lista de
    ``(value, lim, side, color)``: p. ej. σ_max con sus límites superiores y σ_min con los inferiores
    en el mismo panel.
    """
    fig, ax = _channel_grid(channels, ncols, title, sharex=True)
    for k, ch in enumerate(channels):
        a = ax.flat[k]
        _style(a)
        a.set_title(ch, fontsize=10)
        drawn = False
        for value, lim, side, color in series:
            li = lim.set_index("channel")
            g = df.loc[df["channel"] == ch].dropna(subset=[value])
            if len(g) < 2 or ch not in li.index:
                continue
            a.scatter(g["timestamp"], g[value], s=s, color=color or C_DATA, alpha=alpha, lw=0)
            _lines(a, li.loc[ch], side, "h")
            drawn = True
        if not drawn:
            a.text(0.5, 0.5, "sin señal", ha="center", va="center", transform=a.transAxes, color=C_MUTED)
        a.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
        if k % ncols == 0:
            a.set_ylabel(ylabel, fontsize=9)
    for a in ax.flat:
        if a.get_visible():
            plt.setp(a.get_xticklabels(), rotation=30, ha="right")
    _legend(fig, "both")
    _save(fig, fname)
    return fig
