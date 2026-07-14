"""
Signal Correlation Utilities
=============================
Autocorrelation and cross-correlation functions for signals stored in a pandas DataFrame.

Dependencies: numpy, pandas, matplotlib, scipy (optional)
Install:      pip install numpy pandas matplotlib scipy
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Literal


# ──────────────────────────────────────────────
# Core computation functions
# ──────────────────────────────────────────────

def autocorrelation(
    df: pd.DataFrame,
    signal: str,
    max_lag: int = None,
    normalization: Literal["biased", "unbiased", "none"] = "biased",
) -> pd.DataFrame:
    """
    Compute the autocorrelation of a single signal column.

    Parameters
    ----------
    df           : DataFrame containing the signal.
    signal       : Column name of the signal to analyze.
    max_lag      : Maximum lag (positive). Defaults to N//2 - 1.
    normalization: 'biased'   → divide by N  (stable, slightly biased)
                   'unbiased' → divide by N-|lag|  (unbiased, noisy at large lags)
                   'none'     → raw sum (unnormalized covariance)

    Returns
    -------
    DataFrame with columns: lag, raw, normalized
    """
    x = df[signal].to_numpy(dtype=float)
    return _correlate(x, x, max_lag, normalization, label=f"autocorr({signal})")


def crosscorrelation(
    df: pd.DataFrame,
    signal_a: str,
    signal_b: str,
    max_lag: int = None,
    normalization: Literal["biased", "unbiased", "none"] = "biased",
) -> pd.DataFrame:
    """
    Compute the cross-correlation between two signal columns.

    A positive peak lag means signal_b leads signal_a (signal_a is delayed).

    Parameters
    ----------
    df           : DataFrame containing both signals.
    signal_a     : Column name of signal A (reference).
    signal_b     : Column name of signal B (compared).
    max_lag      : Maximum lag (positive). Defaults to N//2 - 1.
    normalization: Same options as autocorrelation().

    Returns
    -------
    DataFrame with columns: lag, raw, normalized
    """
    x = df[signal_a].to_numpy(dtype=float)
    y = df[signal_b].to_numpy(dtype=float)
    return _correlate(x, y, max_lag, normalization, label=f"xcorr({signal_a}, {signal_b})")


def _correlate(
    x: np.ndarray,
    y: np.ndarray,
    max_lag: int,
    normalization: str,
    label: str,
) -> pd.DataFrame:
    """Internal: compute correlation for lags in [-max_lag, +max_lag]."""
    n = len(x)
    if max_lag is None:
        max_lag = n // 2 - 1
    max_lag = min(max_lag, n - 2)

    xc = x - x.mean()
    yc = y - y.mean()

    lags, raw_vals = [], []
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            xi, yi = xc[lag:], yc[: n - lag]
        else:
            xi, yi = xc[: n + lag], yc[-lag:]
        count = len(xi)
        s = float(xi @ yi)
        if normalization == "biased":
            s /= n
        elif normalization == "unbiased":
            s /= count if count > 0 else 1
        lags.append(lag)
        raw_vals.append(s)

    raw_arr = np.array(raw_vals)
    peak = np.abs(raw_arr).max()
    norm_arr = raw_arr / peak if peak > 0 else raw_arr

    result = pd.DataFrame({"lag": lags, "raw": raw_vals, "normalized": norm_arr})
    result.attrs["label"] = label
    result.attrs["peak_lag"] = int(result.loc[result["normalized"].abs().idxmax(), "lag"])
    result.attrs["peak_value"] = float(result["normalized"].abs().max())
    return result


# ──────────────────────────────────────────────
# Batch helpers
# ──────────────────────────────────────────────

def all_autocorrelations(
    df: pd.DataFrame,
    signals: list[str] = None,
    max_lag: int = None,
    normalization: str = "biased",
) -> dict[str, pd.DataFrame]:
    """
    Compute autocorrelation for every signal column (or a provided list).

    Returns
    -------
    dict mapping column name → correlation DataFrame
    """
    if signals is None:
        signals = df.select_dtypes(include="number").columns.tolist()
    return {s: autocorrelation(df, s, max_lag, normalization) for s in signals}


def all_crosscorrelations(
    df: pd.DataFrame,
    signals: list[str] = None,
    max_lag: int = None,
    normalization: str = "biased",
) -> dict[tuple[str, str], pd.DataFrame]:
    """
    Compute cross-correlation for every unique pair of signal columns.

    Returns
    -------
    dict mapping (signal_a, signal_b) → correlation DataFrame
    """
    if signals is None:
        signals = df.select_dtypes(include="number").columns.tolist()
    results = {}
    for i, a in enumerate(signals):
        for b in signals[i + 1 :]:
            results[(a, b)] = crosscorrelation(df, a, b, max_lag, normalization)
    return results


# ──────────────────────────────────────────────
# Summary table
# ──────────────────────────────────────────────

def correlation_summary(
    df: pd.DataFrame,
    signals: list[str] = None,
    max_lag: int = None,
) -> pd.DataFrame:
    """
    Return a tidy summary table of peak lag and peak correlation for every
    auto- and cross-correlation pair.

    Returns
    -------
    DataFrame with columns: type, signal_a, signal_b, peak_lag, peak_value
    """
    if signals is None:
        signals = df.select_dtypes(include="number").columns.tolist()

    rows = []
    for s in signals:
        r = autocorrelation(df, s, max_lag)
        rows.append(
            dict(type="auto", signal_a=s, signal_b=s,
                 peak_lag=r.attrs["peak_lag"], peak_value=round(r.attrs["peak_value"], 4))
        )
    for i, a in enumerate(signals):
        for b in signals[i + 1:]:
            r = crosscorrelation(df, a, b, max_lag)
            rows.append(
                dict(type="cross", signal_a=a, signal_b=b,
                     peak_lag=r.attrs["peak_lag"], peak_value=round(r.attrs["peak_value"], 4))
            )
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────

def plot_correlation(
    result: pd.DataFrame,
    title: str = None,
    ax: plt.Axes = None,
    color: str = "#3266ad",
    peak_color: str = "#e24b4a",
) -> plt.Axes:
    """
    Bar plot of a single correlation result DataFrame.

    Parameters
    ----------
    result     : Output of autocorrelation() or crosscorrelation().
    title      : Plot title. Defaults to the label stored in result.attrs.
    ax         : Existing matplotlib Axes to draw on (optional).
    color      : Bar color.
    peak_color : Highlight color for the peak lag bar.

    Returns
    -------
    matplotlib Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3))

    lags = result["lag"].to_numpy()
    vals = result["normalized"].to_numpy()
    peak_lag = result.attrs.get("peak_lag", lags[np.argmax(np.abs(vals))])
    colors = [peak_color if l == peak_lag else color for l in lags]

    ax.bar(lags, vals, color=colors, width=0.8, linewidth=0)
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.axvline(peak_lag, color=peak_color, linewidth=0.8, linestyle=":")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Normalized correlation")
    ax.set_title(title or result.attrs.get("label", "Correlation"))
    ax.set_ylim(-1.1, 1.1)
    ax.annotate(
        f" peak lag = {peak_lag}",
        xy=(peak_lag, vals[np.argmax(np.abs(vals))]),
        fontsize=9, color=peak_color,
    )
    return ax


def plot_all_autocorrelations(
    df: pd.DataFrame,
    signals: list[str] = None,
    max_lag: int = None,
    normalization: str = "biased",
) -> plt.Figure:
    """
    Grid of autocorrelation plots for every signal (or provided list).

    Returns
    -------
    matplotlib Figure
    """
    if signals is None:
        signals = df.select_dtypes(include="number").columns.tolist()
    results = all_autocorrelations(df, signals, max_lag, normalization)
    n = len(results)
    fig, axes = plt.subplots(n, 1, figsize=(10, 3 * n), constrained_layout=True)
    if n == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, results.items()):
        plot_correlation(res, title=f"Autocorrelation — {name}", ax=ax)
    fig.suptitle("Autocorrelations", fontsize=13, fontweight="bold", y=1.01)
    return fig


def plot_crosscorrelation_matrix(
    df: pd.DataFrame,
    signals: list[str] = None,
    max_lag: int = None,
    normalization: str = "biased",
) -> plt.Figure:
    """
    Grid of cross-correlation plots for every unique pair of signals.

    Returns
    -------
    matplotlib Figure
    """
    if signals is None:
        signals = df.select_dtypes(include="number").columns.tolist()
    results = all_crosscorrelations(df, signals, max_lag, normalization)
    n = len(results)
    if n == 0:
        raise ValueError("Need at least 2 signals to compute cross-correlations.")
    fig, axes = plt.subplots(n, 1, figsize=(10, 3 * n), constrained_layout=True)
    if n == 1:
        axes = [axes]
    for ax, ((a, b), res) in zip(axes, results.items()):
        plot_correlation(res, title=f"Cross-correlation — {a} × {b}", ax=ax)
    fig.suptitle("Cross-correlations", fontsize=13, fontweight="bold", y=1.01)
    return fig


# ──────────────────────────────────────────────
# Quick usage example
# ──────────────────────────────────────────────

if __name__ == "__main__":
    # Build a sample DataFrame with three signals
    t = np.linspace(0, 4 * np.pi, 80)
    df = pd.DataFrame({
        "sine_A":          np.sin(t),
        "sine_B_shifted":  np.sin(t - np.pi / 4),   # A delayed by π/4
        "cosine_C":        np.cos(t),
        "noise":           np.random.randn(len(t)) * 0.3,
    })

    # ── Single autocorrelation ──────────────────
    ac = autocorrelation(df, "sine_A", max_lag=20, normalization="biased")
    print("Autocorrelation of sine_A:")
    print(ac.head(10).to_string(index=False))
    print(f"  → peak lag: {ac.attrs['peak_lag']}\n")

    # ── Single cross-correlation ────────────────
    xc = crosscorrelation(df, "sine_A", "sine_B_shifted", max_lag=20)
    print("Cross-correlation of sine_A × sine_B_shifted:")
    print(xc.head(10).to_string(index=False))
    print(f"  → peak lag: {xc.attrs['peak_lag']}  (expected: positive = B leads A)\n")

    # ── Summary table ───────────────────────────
    summary = correlation_summary(df, signals=["sine_A", "sine_B_shifted", "cosine_C"])
    print("Summary table:")
    print(summary.to_string(index=False))

    # ── Plots ───────────────────────────────────
    fig1 = plot_all_autocorrelations(df, signals=["sine_A", "sine_B_shifted", "cosine_C"], max_lag=20)
    fig1.savefig("autocorrelations.png", dpi=120, bbox_inches="tight")

    fig2 = plot_crosscorrelation_matrix(df, signals=["sine_A", "sine_B_shifted", "cosine_C"], max_lag=20)
    fig2.savefig("crosscorrelations.png", dpi=120, bbox_inches="tight")

    plt.show()
    print("\nDone. Plots saved to autocorrelations.png and crosscorrelations.png")
