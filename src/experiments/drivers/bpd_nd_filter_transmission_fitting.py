"""
Fit of the Thorlabs NDL-10C-4 continuously variable ND filter (BPD path):
optical density (OD) vs. position along the filter, A (mm).

The CSV (BPD_ndl_10c_4_filter_transmission_data.csv) is read only. Rows whose
OD is non-numeric ("Uncoated", A = 1-5 mm) are excluded from the fit and are
treated as OD = 0. The coated region is fit with a linear model

    OD(A) = slope * A + intercept

and inverted analytically. Transmission is the ideal value T = 10**(-OD)
(fraction 0-1), matching the CSV's "Transmission (%)" column / 100; it does not
include substrate reflection losses.

Import this module for the conversion functions; run it directly to print the
fit and plot data vs. fit.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

_HERE = Path(__file__).resolve().parent

ND_FILTER_DATA_FILE = _HERE / "BPD_ndl_10c_4_filter_transmission_data.csv"
POSITION_COLUMN = "A (mm)"
OD_COLUMN = "OD"

# Floating-point slack when checking a value against the edge of the fit range.
_RANGE_TOLERANCE = 1e-9

_fit_cache = None


def linear_model(x, slope, intercept):
    """Linear model OD = slope * A + intercept."""
    return slope * x + intercept


def load_filter_data(data_file=ND_FILTER_DATA_FILE):
    """Return (A_mm, OD) numpy arrays for the coated (numeric-OD) rows.

    Also returns the full A range of the file (coated + uncoated rows).
    """
    df = pd.read_csv(data_file)
    position = pd.to_numeric(df[POSITION_COLUMN], errors="coerce")
    od = pd.to_numeric(df[OD_COLUMN], errors="coerce")

    coated = position.notna() & od.notna()
    return (
        position[coated].to_numpy(dtype=float),
        od[coated].to_numpy(dtype=float),
        (float(position.min()), float(position.max())),
    )


def fit_od_vs_position(data_file=ND_FILTER_DATA_FILE):
    """Fit OD vs. A (mm) over the coated rows and return the fit parameters."""
    position_mm, od, (file_min_mm, file_max_mm) = load_filter_data(data_file)

    params, covariance = curve_fit(linear_model, position_mm, od)
    slope, intercept = (float(p) for p in params)
    if slope <= 0:
        raise RuntimeError(f"Expected OD to increase with A, got slope {slope}")

    predicted = linear_model(position_mm, slope, intercept)
    ss_res = np.sum((od - predicted) ** 2)
    ss_tot = np.sum((od - np.mean(od)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    # Position where the fit reaches OD = 0 (start of the usable coated range).
    zero_od_position_mm = -intercept / slope
    max_position_mm = file_max_mm

    return {
        "slope": slope,
        "intercept": intercept,
        "covariance": covariance,
        "slope_err": float(np.sqrt(covariance[0, 0])),
        "intercept_err": float(np.sqrt(covariance[1, 1])),
        "r2": float(r2),
        "max_abs_residual": float(np.max(np.abs(od - predicted))),
        "data_min_position_mm": file_min_mm,
        "data_max_position_mm": file_max_mm,
        "zero_od_position_mm": float(zero_od_position_mm),
        "max_position_mm": float(max_position_mm),
        "max_od": float(linear_model(max_position_mm, slope, intercept)),
        "data_file": str(data_file),
    }


def get_fit(refit=False):
    """Return the cached fit, computing it on first use."""
    global _fit_cache
    if _fit_cache is None or refit:
        _fit_cache = fit_od_vs_position()
    return _fit_cache


def _output(values, was_scalar):
    return float(values) if was_scalar else values


def od_from_position(position_mm, extrapolate=False):
    """OD at filter position A (mm).

    Positions in the uncoated region (below the fit's OD = 0 crossing) return
    OD = 0. Positions outside the CSV's A range raise ValueError unless
    extrapolate=True.
    """
    fit = get_fit()
    a = np.asarray(position_mm, dtype=float)
    was_scalar = a.ndim == 0

    if not extrapolate:
        lo, hi = fit["data_min_position_mm"], fit["data_max_position_mm"]
        if np.any(a < lo - _RANGE_TOLERANCE) or np.any(a > hi + _RANGE_TOLERANCE):
            raise ValueError(
                f"Filter position {position_mm} mm is outside the calibrated "
                f"range [{lo}, {hi}] mm."
            )

    od = np.clip(linear_model(a, fit["slope"], fit["intercept"]), 0.0, None)
    return _output(od, was_scalar)


def position_from_od(od, clamp=False):
    """Filter position A (mm) that gives the requested OD.

    The valid OD range is [0, max_od], where max_od is the fit value at the end
    of the filter. Out-of-range values raise ValueError unless clamp=True, in
    which case they are clipped to the nearest end of the range.
    """
    fit = get_fit()
    o = np.asarray(od, dtype=float)
    was_scalar = o.ndim == 0
    max_od = fit["max_od"]

    out_of_range = (o < -_RANGE_TOLERANCE) | (o > max_od + _RANGE_TOLERANCE)
    if np.any(out_of_range) and not clamp:
        raise ValueError(
            f"OD {od} is outside the filter's range [0, {max_od:.4f}]."
        )
    o = np.clip(o, 0.0, max_od)

    position_mm = (o - fit["intercept"]) / fit["slope"]
    return _output(position_mm, was_scalar)


def transmission_from_od(od):
    """Ideal transmission fraction (0-1) for an OD: T = 10**(-OD)."""
    o = np.asarray(od, dtype=float)
    return _output(10.0 ** (-o), o.ndim == 0)


def od_from_transmission(transmission):
    """OD for an ideal transmission fraction T in (0, 1]: OD = -log10(T)."""
    t = np.asarray(transmission, dtype=float)
    if np.any(t <= 0) or np.any(t > 1):
        raise ValueError(
            f"Transmission {transmission} must be a fraction in (0, 1] "
            f"(e.g. 0.25 for 25%)."
        )
    return _output(-np.log10(t), t.ndim == 0)


def transmission_from_position(position_mm, extrapolate=False):
    """Ideal transmission fraction (0-1) at filter position A (mm)."""
    return transmission_from_od(od_from_position(position_mm, extrapolate=extrapolate))


def position_from_transmission(transmission, clamp=False):
    """Filter position A (mm) for a transmission fraction T in (0, 1].

    T outside (0, 1] always raises ValueError. A T below the filter's minimum
    (10**-max_od) raises ValueError unless clamp=True, which returns the end of
    the filter instead.
    """
    return position_from_od(od_from_transmission(transmission), clamp=clamp)


def transmission_range():
    """(min, max) ideal transmission fraction the filter can provide."""
    fit = get_fit()
    return transmission_from_od(fit["max_od"]), 1.0


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    fit = get_fit()
    print(f"Data file: {fit['data_file']}")
    print(
        f"OD(A) = ({fit['slope']:.6f} +/- {fit['slope_err']:.2e}) * A "
        f"+ ({fit['intercept']:.6f} +/- {fit['intercept_err']:.2e})"
    )
    print(f"R^2 = {fit['r2']:.8f}, max |residual| = {fit['max_abs_residual']:.2e}")
    print(
        f"OD = 0 at A = {fit['zero_od_position_mm']:.4f} mm; "
        f"OD = {fit['max_od']:.4f} at A = {fit['max_position_mm']:.1f} mm"
    )
    t_min, t_max = transmission_range()
    print(f"Transmission range: {t_min:.3e} to {t_max:.3f}")

    for t in (0.5, 0.1, 0.01, 0.001):
        a = position_from_transmission(t)
        print(f"  T = {t:<6} -> OD = {od_from_transmission(t):.4f} -> A = {a:.4f} mm")

    position_mm, od, _ = load_filter_data()
    a_line = np.linspace(fit["data_min_position_mm"], fit["data_max_position_mm"], 500)

    fig, (ax_fit, ax_res) = plt.subplots(
        2, 1, sharex=True, figsize=(8, 7), gridspec_kw={"height_ratios": [3, 1]}
    )
    ax_fit.plot(position_mm, od, "o", label="CSV data (coated)")
    ax_fit.plot(a_line, od_from_position(a_line), "-", label="Linear fit (OD clipped at 0)")
    ax_fit.set_ylabel("OD")
    ax_fit.set_title("NDL-10C-4 OD vs. position")
    ax_fit.legend()
    ax_fit.grid(True, alpha=0.3)

    ax_res.plot(position_mm, od - od_from_position(position_mm), "o")
    ax_res.axhline(0, color="gray", lw=1)
    ax_res.set_xlabel("A (mm)")
    ax_res.set_ylabel("Residual (OD)")
    ax_res.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()
