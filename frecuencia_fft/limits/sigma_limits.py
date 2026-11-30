"""
Límites estadísticos μ ± k·σ sobre la serie completa de mediciones (sin depuración de atípicos).

Niveles: Alerta = 2σ, Alarma = 3σ, Crítico = 4σ.  μ y σ son la media y la desviación estándar muestral
(ddof=1) de todos los valores disponibles.  Para cada límite se informa además el porcentaje de valores
observados que lo superan, para comparar con lo que esperaría una distribución normal.
"""
import numpy as np
import pandas as pd
from scipy import stats

LEVELS = {"alerta": 2, "alarma": 3, "critico": 4}
LEVEL_COLOR = {"alerta": "#fab219", "alarma": "#ec835a", "critico": "#d03b3b"}
LEVEL_LABEL = {"alerta": "Alerta (2σ)", "alarma": "Alarma (3σ)", "critico": "Crítico (4σ)"}
# % esperado sobre μ+kσ (una cola) si la variable fuera normal
P_EXC_NORMAL = {lvl: 100 * stats.norm.sf(k) for lvl, k in LEVELS.items()}


def sigma_limits(x, side="upper"):
    """
    Estadísticos y límites de una serie.  ``side``: "upper" (solo μ+kσ, PGA/CAV), "lower" (solo μ−kσ,
    p. ej. tensión mínima) o "both" (μ±kσ, frecuencias).  Columnas de exceso: % de valores observados
    fuera del límite.
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    out = {"n": n}
    if n < 2:
        return out
    mu, sd = x.mean(), x.std(ddof=1)
    out.update({"media": mu, "sigma": sd, "cv_%": 100 * sd / mu if mu else np.nan,
                "min": x.min(), "p50": np.median(x), "max": x.max(), "asimetria": stats.skew(x)})
    for lvl, k in LEVELS.items():
        if side in ("both", "lower"):
            out[f"{lvl}_inf"] = mu - k * sd
        if side in ("both", "upper"):
            out[f"{lvl}_sup"] = mu + k * sd
    for lvl, k in LEVELS.items():
        exc = np.zeros(n, bool)
        if side in ("both", "upper"):
            exc |= x > mu + k * sd
        if side in ("both", "lower"):
            exc |= x < mu - k * sd
        out[f"exc_{lvl}_%"] = 100 * exc.mean()
    return out


def limits_table(df, value, by=("band", "channel"), side="upper"):
    """Aplica ``sigma_limits`` a cada grupo ``by`` (respeta el orden de aparición)."""
    by = list(by)
    rows = [{**dict(zip(by, key if isinstance(key, tuple) else (key,))), **sigma_limits(g[value], side)}
            for key, g in df.groupby(by, sort=False)]
    return pd.DataFrame(rows)


def classify(df, value, lim, by=("band", "channel"), side="upper"):
    """Nivel alcanzado por cada fila de ``df`` ("normal", "alerta", "alarma", "critico")."""
    by = list(by)
    cols = [c for c in lim.columns if c.endswith("_sup") or c.endswith("_inf")]
    m = df[by + [value]].merge(lim[by + cols], on=by, how="left")
    level = np.full(len(m), "normal", dtype=object)
    for lvl in LEVELS:                       # de menor a mayor: el último que se cumple prevalece
        exc = np.zeros(len(m), bool)
        if side in ("both", "upper"):
            exc |= m[value].to_numpy() > m[f"{lvl}_sup"].to_numpy()
        if side in ("both", "lower"):
            exc |= m[value].to_numpy() < m[f"{lvl}_inf"].to_numpy()
        level[exc] = lvl
    level[~np.isfinite(m[value].to_numpy(float))] = "sin_dato"
    return pd.Series(level, index=df.index, name="nivel")


def level_counts(df, by=("band", "channel")):
    """Cantidad de valores por nivel (la columna ``nivel`` debe existir)."""
    t = df.groupby(list(by) + ["nivel"], sort=False).size().unstack("nivel", fill_value=0)
    cols = [c for c in ["normal", *LEVELS, "sin_dato"] if c in t.columns]
    return t[cols]


def pivot_limits(lim, levels=("alerta", "alarma", "critico"), side="sup", index="channel", columns="band"):
    """Tabla compacta canal × (banda, nivel) con los límites."""
    p = lim.pivot(index=index, columns=columns, values=[f"{lvl}_{side}" for lvl in levels])
    p.columns = pd.MultiIndex.from_tuples([(b, c.rsplit("_", 1)[0]) for c, b in p.columns])
    bands = list(dict.fromkeys(lim[columns]))
    return p.reindex(columns=[(b, lvl) for b in bands for lvl in levels])


# ── Frecuencias tipo ─────────────────────────────────────────────────────────
def typical_frequencies(peaks, registros, lo, hi, tol, min_occ, df_grid):
    """
    Frecuencias que aparecen como pico en ≥ ``min_occ`` de los ``registros``.

    Para cada frecuencia de una grilla (paso ``df_grid``) se calcula la ocurrencia = fracción de registros
    con un pico a ≤ ``tol``.  Se eligen, de mayor a menor ocurrencia, las frecuencias separadas al menos
    2·tol entre sí.  Devuelve (lista de frecuencias tipo, grilla, ocurrencia).
    """
    by_rec = {r: g["freq"].to_numpy() for r, g in peaks.groupby("registro")}
    grid = np.arange(lo, hi + df_grid / 2, df_grid)
    occ = np.zeros(len(grid))
    for r in registros:
        f = by_rec.get(r)
        if f is None or not len(f):
            continue
        occ += (np.abs(grid[:, None] - f[None, :]) <= tol).any(axis=1)
    occ /= max(len(registros), 1)
    picked = []
    for i in np.argsort(-occ, kind="stable"):
        if occ[i] < min_occ:
            break
        if all(abs(grid[i] - p) >= 2 * tol for p in picked):
            picked.append(grid[i])
    return sorted(picked), grid, occ


def track_frequency(peaks, registros, f0, tol):
    """Pico más cercano a ``f0`` (dentro de ±tol) en cada registro; NaN si no aparece."""
    by_rec = {r: g["freq"].to_numpy() for r, g in peaks.groupby("registro")}
    out = []
    for r in registros:
        f = by_rec.get(r)
        if f is None or not len(f):
            out.append(np.nan)
            continue
        d = np.abs(f - f0)
        out.append(f[d.argmin()] if d.min() <= tol else np.nan)
    return np.array(out)
