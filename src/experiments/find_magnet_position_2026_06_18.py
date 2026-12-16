# %%
from scipy.optimize import curve_fit, fsolve
import numpy as np
import pandas as pd
import os
import math

import logging
logger = logging.getLogger(__name__)

def fit_off_inv_cube(z, a, b, c):
    """Model function for fitting B-field vs z-position data to an off-center inverse cube law."""
    return a / (z + b)**3 + c

def open_calibration_spreadsheet(polar):
    """Open the calibration spreadsheet and return the DataFrame for the specified polar angle."""
    b_field_cal_file = "b_field_calibration_fitted_params.xlsx"
    
    try:
        b_cal_df = pd.read_excel(b_field_cal_file, sheet_name=f"Polar = {polar} deg")
        
        # Verify required columns exist
        required_cols = ['Azimuthal Angle (degrees)', 'Fit Param a', 'Fit Param b', 'Fit Param c', 'Z Min (mm)', 'Z Max (mm)']
        missing_cols = [col for col in required_cols if col not in b_cal_df.columns]
        if missing_cols:
            logger.error(f"Missing required columns in calibration file: {missing_cols}")
            logger.error(f"Available columns: {list(b_cal_df.columns)}")
            raise ValueError(f"Calibration file missing columns: {missing_cols}")
        
        if b_cal_df.empty:
            logger.error(f"Calibration sheet 'Polar = {polar} deg' is empty")
            raise ValueError(f"Calibration sheet 'Polar = {polar} deg' is empty")
        
        return b_cal_df
        
    except FileNotFoundError as e:
        logger.error(f"Calibration file '{b_field_cal_file}' not found at current working directory")
        raise FileNotFoundError(f"Calibration file '{b_field_cal_file}' not found. Current directory: {os.getcwd()}") from e
    except ValueError as e:
        if "no sheet named" in str(e).lower():
            logger.error(f"Sheet 'Polar = {polar} deg' not found in calibration file")
            raise ValueError(f"Sheet 'Polar = {polar} deg' not found in '{b_field_cal_file}'") from e
        raise

def try_open_calibration_spreadsheet(polar: int):
    """
    Try to open the exact polar-angle calibration sheet.

    Returns
    -------
    df : pandas.DataFrame | None
        Calibration dataframe if found, otherwise None.
    found : bool
        True if exact polar sheet exists, False otherwise.
    """
    try:
        df = open_calibration_spreadsheet(polar=polar)
        return df, True

    except Exception as e:
        logger.warning(
            f"No exact calibration spreadsheet found for polar={polar}. "
            f"Exception: {e}"
        )
        return None, False

def open_exact_calibration_spreadsheet_if_available(polar):
    """
    Quietly try to open an exact polar-angle calibration sheet.

    Unlike try_open_calibration_spreadsheet(), this does not log an error or
    warning when a sheet is simply absent. Missing exact sheets are expected
    for most polar angles because those angles are represented by the
    'Polar = other' sheet.
    """
    polar = int(round(polar))
    b_field_cal_file = "b_field_calibration_fitted_params.xlsx"
    sheet_name = f"Polar = {polar} deg"

    try:
        b_cal_df = pd.read_excel(b_field_cal_file, sheet_name=sheet_name)
    except FileNotFoundError as e:
        logger.error(f"Calibration file '{b_field_cal_file}' not found at current working directory")
        raise FileNotFoundError(
            f"Calibration file '{b_field_cal_file}' not found. Current directory: {os.getcwd()}"
        ) from e
    except ValueError as e:
        msg = str(e).lower()
        if "no sheet named" in msg or "worksheet named" in msg or "not found" in msg:
            return None, False
        raise

    required_cols = [
        'Azimuthal Angle (degrees)',
        'Fit Param a',
        'Fit Param b',
        'Fit Param c',
        'Z Min (mm)',
        'Z Max (mm)',
    ]
    missing_cols = [col for col in required_cols if col not in b_cal_df.columns]
    if missing_cols:
        raise ValueError(
            f"Calibration sheet '{sheet_name}' missing columns: {missing_cols}. "
            f"Available columns: {list(b_cal_df.columns)}"
        )

    if b_cal_df.empty:
        raise ValueError(f"Calibration sheet '{sheet_name}' is empty")

    return b_cal_df, True


EXACT_POLARS = {-35, 0, 35}


OTHER_REQUIRED_COLUMNS = [
    "Polar Angle (degrees)",
    "Azimuthal Max (degrees)",
    "Azimuthal Min (degrees)",
    "Z Max (mm)",
    "Z Min (mm)",
    "P100 Z Min (mm)",
    "P0 Z Min (mm)",
]

OTHER_CORE_NUMERIC_COLUMNS = [
    "Polar Angle (degrees)",
    "Azimuthal Max (degrees)",
    "Azimuthal Min (degrees)",
    "Z Max (mm)",
    "Z Min (mm)",
]

INACCESSIBLE_ENDPOINT_MARKERS = {"NA", "N/A", "INACCESSIBLE", "BLOCKED"}


class InaccessibleCalibrationPointError(ValueError):
    """Raised when the calibration sheet explicitly marks a location inaccessible."""


def is_blank_cell(value):
    """Return True for genuinely empty spreadsheet cells."""
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def is_inaccessible_marker(value):
    """Return True when a spreadsheet cell explicitly marks a point inaccessible."""
    if isinstance(value, str):
        return value.strip().upper() in INACCESSIBLE_ENDPOINT_MARKERS
    return False


def to_optional_float(value, field_name):
    """
    Convert a spreadsheet value to float. Empty cells become np.nan.

    This is for ordinary numeric columns where an empty cell means missing
    calibration data, not an explicit inaccessible marker. Endpoint columns are
    handled separately by endpoint_zmin_status().
    """
    if is_blank_cell(value):
        return np.nan

    if is_inaccessible_marker(value):
        raise ValueError(
            f"Column '{field_name}' contains inaccessible marker '{value}', but this "
            f"column should be numeric or blank."
        )

    try:
        return float(value)
    except (TypeError, ValueError) as e:
        raise ValueError(
            f"Could not convert column '{field_name}' value '{value}' to float."
        ) from e


def endpoint_zmin_status(value, polar, endpoint_azi):
    """
    Interpret a P0/P100 endpoint z-min cell.

    Returns
    -------
    status : str
        "numeric", "inaccessible", or "missing".
    z_min : float | None
        Numeric endpoint z_min when status == "numeric".

    Important semantics
    -------------------
    In the 'Polar = other' sheet, the string "NA" does not mean "missing".
    It means the endpoint azimuthal condition is physically inaccessible even
    at z = 100 mm.
    """
    if is_inaccessible_marker(value):
        return "inaccessible", None

    if is_blank_cell(value):
        return "missing", None

    try:
        return "numeric", float(value)
    except (TypeError, ValueError) as e:
        raise ValueError(
            f"Invalid endpoint z_min value '{value}' for polar {polar} deg, "
            f"azimuthal endpoint {endpoint_azi} deg. Use a number, blank, or NA."
        ) from e


def require_numeric_endpoint_zmin(value, polar, endpoint_azi):
    """Return numeric endpoint z_min or raise a descriptive fail-safe error."""
    status, z_min = endpoint_zmin_status(value, polar, endpoint_azi)

    if status == "numeric":
        return z_min

    if status == "inaccessible":
        raise InaccessibleCalibrationPointError(
            f"Polar {polar} deg at azimuthal endpoint {endpoint_azi} deg is marked "
            f"NA/inaccessible in 'Polar = other'; even z = 100 mm is not accessible."
        )

    raise ValueError(
        f"Missing endpoint z_min for polar {polar} deg at azimuthal endpoint "
        f"{endpoint_azi} deg. Blocking move until this is measured or marked NA."
    )


def prepare_other_calibration_df(df_other):
    """
    Prepare the 'Polar = other' sheet without erasing NA semantics.

    The endpoint columns 'P0 Z Min (mm)' and 'P100 Z Min (mm)' are intentionally
    not converted with pd.to_numeric(), because the string "NA" is meaningful:
    it marks that endpoint as inaccessible even at z = 100 mm.
    """
    df = df_other.copy()

    for col in OTHER_REQUIRED_COLUMNS:
        if col not in df.columns:
            raise KeyError(f"Missing required column in 'Polar = other' sheet: {col}")

    for col in OTHER_CORE_NUMERIC_COLUMNS:
        df[col] = df[col].apply(lambda value: to_optional_float(value, col))

    return df

def apply_zmin_conservatism(z_min, safety_margin_mm=0.0, round_up_to_mm=None):
    """
    Optionally make z_min more conservative.

    Example:
        safety_margin_mm=1.0  -> adds 1 mm
        round_up_to_mm=0.5    -> rounds upward to nearest 0.5 mm
    """
    z_min = float(z_min) + safety_margin_mm

    if round_up_to_mm is not None and round_up_to_mm > 0:
        z_min = math.ceil(z_min / round_up_to_mm) * round_up_to_mm

    return z_min


def zmin_from_other_row(
    row,
    azi,
    safety_margin_mm=0.0,
    round_up_to_mm=None,
):
    """
    Resolve z_min for one polar row from the 'Polar = other' sheet
    at a specific azimuthal angle.

    Special NA semantics
    --------------------
    In the P0/P100 endpoint columns, "NA" means the endpoint is physically
    inaccessible even at z = 100 mm. It is not a missing value to fill in.

    Conservative rule
    -----------------
    If a requested azimuthal angle lies outside the central accessible range
    and the relevant endpoint is marked NA, the move is blocked. We do not
    interpolate between an inaccessible endpoint and the central accessible
    range unless you later add additional boundary data that defines where the
    accessible region begins.
    """

    polar = row["Polar Angle (degrees)"]
    azi_min = row["Azimuthal Min (degrees)"]
    azi_max = row["Azimuthal Max (degrees)"]
    center_z_min = row["Z Min (mm)"]
    p0_z_min_raw = row["P0 Z Min (mm)"]
    p100_z_min_raw = row["P100 Z Min (mm)"]

    if pd.isna(polar):
        raise ValueError("Missing polar angle.")

    polar = int(round(float(polar)))
    azi = float(azi)

    if not (0 <= azi <= 100):
        raise ValueError(f"Azimuthal angle {azi} deg is outside expected range 0-100 deg.")

    # Exact endpoint cases. Here NA means explicitly inaccessible.
    if np.isclose(azi, 0.0):
        z_min = require_numeric_endpoint_zmin(
            p0_z_min_raw,
            polar=polar,
            endpoint_azi=0,
        )
        method = "other_endpoint_p0"

    elif np.isclose(azi, 100.0):
        z_min = require_numeric_endpoint_zmin(
            p100_z_min_raw,
            polar=polar,
            endpoint_azi=100,
        )
        method = "other_endpoint_p100"

    else:
        # For all non-endpoint azimuthal angles, we need the central accessible
        # range and its z_min.
        if pd.isna(azi_min) or pd.isna(azi_max) or pd.isna(center_z_min):
            raise ValueError(
                f"Missing azimuthal min/max range or central Z Min for polar {polar} deg."
            )

        azi_low = min(float(azi_min), float(azi_max))
        azi_high = max(float(azi_min), float(azi_max))
        center_z_min = float(center_z_min)

        if azi_low <= azi <= azi_high:
            z_min = center_z_min
            method = "other_center_min_range"

        elif azi < azi_low:
            p0_status, p0_z_min = endpoint_zmin_status(
                p0_z_min_raw,
                polar=polar,
                endpoint_azi=0,
            )

            if p0_status == "numeric":
                z_min = np.interp(
                    azi,
                    [0.0, azi_low],
                    [p0_z_min, center_z_min],
                )
                method = "other_interp_p0_to_center"

            elif p0_status == "inaccessible":
                raise InaccessibleCalibrationPointError(
                    f"Polar {polar} deg low-azimuth side is not safely resolvable at "
                    f"azi {azi} deg because P0 Z Min is marked NA/inaccessible. "
                    f"The endpoint azi=0 deg is inaccessible even at z = 100 mm. "
                    f"Add boundary data between azi=0 and azi={azi_low} deg before "
                    f"allowing this move."
                )

            else:
                raise ValueError(
                    f"Cannot interpolate low-azimuth side for polar {polar} deg: "
                    f"P0 Z Min is blank/missing."
                )

        else:  # azi > azi_high
            p100_status, p100_z_min = endpoint_zmin_status(
                p100_z_min_raw,
                polar=polar,
                endpoint_azi=100,
            )

            if p100_status == "numeric":
                z_min = np.interp(
                    azi,
                    [azi_high, 100.0],
                    [center_z_min, p100_z_min],
                )
                method = "other_interp_center_to_p100"

            elif p100_status == "inaccessible":
                raise InaccessibleCalibrationPointError(
                    f"Polar {polar} deg high-azimuth side is not safely resolvable at "
                    f"azi {azi} deg because P100 Z Min is marked NA/inaccessible. "
                    f"The endpoint azi=100 deg is inaccessible even at z = 100 mm. "
                    f"Add boundary data between azi={azi_high} and azi=100 deg before "
                    f"allowing this move."
                )

            else:
                raise ValueError(
                    f"Cannot interpolate high-azimuth side for polar {polar} deg: "
                    f"P100 Z Min is blank/missing."
                )

    z_min = apply_zmin_conservatism(
        z_min,
        safety_margin_mm=safety_margin_mm,
        round_up_to_mm=round_up_to_mm,
    )

    meta = {
        "source": "Polar = other",
        "method": method,
        "polar": float(polar),
        "azi": float(azi),
    }

    return z_min, meta

def open_other_calibration_spreadsheet():
    """Open the 'other' calibration spreadsheet and return the DataFrame for the specified polar angle."""
    b_field_cal_file = "b_field_calibration_fitted_params.xlsx"
    
    try:
        b_cal_df = pd.read_excel(b_field_cal_file, sheet_name=f"Polar = other", keep_default_na=False)
        return b_cal_df
    except FileNotFoundError as e:
        logger.error(f"Calibration file '{b_field_cal_file}' not found at current working directory")
        raise FileNotFoundError(f"Calibration file '{b_field_cal_file}' not found. Current directory: {os.getcwd()}") from e
    except ValueError as e:
        if "no sheet named" in str(e).lower():
            logger.error(f"Sheet 'Polar = other' not found in calibration file")
            raise ValueError(f"Sheet 'Polar = other' not found in '{b_field_cal_file}'") from e
        raise

def find_b_for_z_from_fits(z_target, azi, polar):
    """Find the B-field value corresponding to a target z-position using fit parameters from 
    a calibration file for given azimuthal and polar angles."""

    b_cal_df = open_calibration_spreadsheet(round(polar))
    
    # Find nearest azimuthal angle in calibration data (handles floating-point precision)
    try:
        idx = (b_cal_df['Azimuthal Angle (degrees)'] - azi).abs().idxmin()
    except KeyError as e:
        logger.error(f"Column 'Azimuthal Angle (degrees)' not found in calibration data")
        raise KeyError(f"Calibration file missing 'Azimuthal Angle (degrees)' column") from e
    
    # Validate that the index is valid (not NaN or out of bounds)
    if pd.isna(idx):
        logger.error(f"Invalid index returned from idxmin() for polar angle {round(polar)} deg")
        raise ValueError(f"Failed to find valid azimuthal angle index in calibration data for polar {round(polar)} deg")
    
    try:
        row = b_cal_df.loc[[idx]]
    except Exception as e:
        logger.error(f"Failed to access row with index {idx} in calibration data")
        raise ValueError(f"Cannot access calibration data at index {idx}") from e
    
    if row.empty:
        logger.error(f"No data row found for azimuthal angle near {azi} degrees at polar {round(polar)} deg")
        raise ValueError(f"No calibration data found for azi={azi}, polar={round(polar)}")
    
    # Read fit parameters from separate columns
    try:
        a = row['Fit Param a'].iloc[0]
        b = row['Fit Param b'].iloc[0]
        c = row['Fit Param c'].iloc[0]
    except (KeyError, IndexError) as e:
        logger.error(f"Failed to read fit parameters from calibration row")
        raise ValueError(f"Cannot read fit parameters from calibration data") from e
    
    popt = (a, b, c)
    
    azi_used = row['Azimuthal Angle (degrees)'].iloc[0]
    print(f"Retrieved fit parameters for azi {azi} degrees (nearest: {azi_used} degrees), polar {polar} deg: {popt}")
    
    b_estimated = fit_off_inv_cube(z_target, *popt)
    print(f"Estimated B-field for z = {z_target} mm using fit parameters from polar {round(polar)} deg file for azi {azi} degrees (nearest: {azi_used}), polar {polar} deg: {b_estimated:.2f} G")
    
    return b_estimated

def find_z_for_b_from_fits(b_target, azi, polar):
    """Find the z-position corresponding to a target B-field value using fit parameters from 
    a calibration file for given azimuthal and polar angles."""

    b_cal_df = open_calibration_spreadsheet(round(polar))
    
    # Find nearest azimuthal angle in calibration data (handles floating-point precision)
    try:
        idx = (b_cal_df['Azimuthal Angle (degrees)'] - azi).abs().idxmin()
    except KeyError as e:
        logger.error(f"Column 'Azimuthal Angle (degrees)' not found in calibration data")
        raise KeyError(f"Calibration file missing 'Azimuthal Angle (degrees)' column") from e
    
    # Validate that the index is valid (not NaN or out of bounds)
    if pd.isna(idx):
        logger.error(f"Invalid index returned from idxmin() for polar angle {round(polar)} deg")
        raise ValueError(f"Failed to find valid azimuthal angle index in calibration data for polar {round(polar)} deg")
    
    try:
        row = b_cal_df.loc[[idx]]
    except Exception as e:
        logger.error(f"Failed to access row with index {idx} in calibration data")
        raise ValueError(f"Cannot access calibration data at index {idx}") from e
    
    if row.empty:
        logger.error(f"No data row found for azimuthal angle near {azi} degrees at polar {round(polar)} deg")
        raise ValueError(f"No calibration data found for azi={azi}, polar={round(polar)}")
    
    # Read fit parameters from separate columns
    try:
        a = row['Fit Param a'].iloc[0]
        b = row['Fit Param b'].iloc[0]
        c = row['Fit Param c'].iloc[0]
        z_min = row['Z Min (mm)'].iloc[0]
        z_max = row['Z Max (mm)'].iloc[0]
    except (KeyError, IndexError) as e:
        logger.error(f"Failed to read parameters from calibration row")
        raise ValueError(f"Cannot read parameters from calibration data") from e
    
    popt = (a, b, c)
    azi_used = row['Azimuthal Angle (degrees)'].iloc[0]
    print(f"Retrieved fit parameters for azi {azi} degrees (nearest: {azi_used} degrees), polar {polar} deg: {popt}")
    print(f"Retrieved z range for azi {azi} degrees (nearest: {azi_used} degrees), polar {polar} deg: z_min = {z_min} mm, z_max = {z_max} mm")
    
    def z_solver(z):
        return fit_off_inv_cube(z, *popt) - b_target

    z_solution = fsolve(z_solver, x0=(z_min + z_max) / 2)
    if z_solution[0] < z_min or z_solution[0] > z_max:
        print(f"Warning: Estimated z position {z_solution[0]:.2f} mm for B = {b_target} G is out of range ({z_min} mm to {z_max} mm) for azi {azi} degrees, polar {polar} deg.")
        out_of_bounds = True
    else:
        out_of_bounds = False

    return z_solution[0], out_of_bounds, z_min, z_max

def zmin_from_exact_polar_sheet(
    df_exact,
    polar,
    azi,
    max_azi_error_deg=0.6,
    safety_margin_mm=0.0,
    round_up_to_mm=None,
):
    """
    Resolve z_min from a fully calibrated exact polar sheet.
    Uses nearest azimuthal row, with a tolerance check.
    """

    required_cols = ["Azimuthal Angle (degrees)", "Z Min (mm)"]

    for col in required_cols:
        if col not in df_exact.columns:
            raise KeyError(f"Missing required column in exact polar sheet: {col}")

    df = df_exact.copy()
    df["Azimuthal Angle (degrees)"] = pd.to_numeric(
        df["Azimuthal Angle (degrees)"],
        errors="coerce",
    )
    df["Z Min (mm)"] = pd.to_numeric(
        df["Z Min (mm)"],
        errors="coerce",
    )

    idx = (df["Azimuthal Angle (degrees)"] - azi).abs().idxmin()
    row = df.loc[idx]

    azi_used = row["Azimuthal Angle (degrees)"]
    z_min = row["Z Min (mm)"]

    if pd.isna(azi_used) or pd.isna(z_min):
        raise ValueError(f"Invalid exact-sheet data for polar {polar} deg.")

    azi_error = abs(azi_used - azi)

    if azi_error > max_azi_error_deg:
        raise ValueError(
            f"Nearest azimuthal row for polar {polar} deg is too far from requested azi. "
            f"Requested {azi} deg, nearest row is {azi_used} deg."
        )

    z_min = apply_zmin_conservatism(
        z_min,
        safety_margin_mm=safety_margin_mm,
        round_up_to_mm=round_up_to_mm,
    )

    meta = {
        "source": f"Polar = {polar} deg exact sheet",
        "method": "exact_sheet_nearest_azi",
        "polar": float(polar),
        "azi": float(azi),
        "azi_used": float(azi_used),
    }

    return z_min, meta

def get_other_calibration_df(other_sheet_cache=None):
    """
    Lazily open and prepare the 'Polar = other' sheet.

    Parameters
    ----------
    other_sheet_cache : dict | None
        Optional mutable cache. Using a cache avoids reading the workbook
        repeatedly during one exclusion-zone check.
    """
    if other_sheet_cache is None:
        other_sheet_cache = {}

    if "df_other" not in other_sheet_cache:
        other_sheet_cache["df_other"] = prepare_other_calibration_df(
            open_other_calibration_spreadsheet()
        )

    return other_sheet_cache["df_other"]


def get_zmin_for_polar_and_azi(
    polar,
    azi,
    df_other=None,
    exact_sheet_cache=None,
    other_sheet_cache=None,
    safety_margin_mm=0.0,
    round_up_to_mm=None,
):
    """
    Resolve z_min at one polar angle and one azimuthal angle.

    Resolution order:
        1. Use an exact polar-angle sheet if that sheet exists.
        2. Otherwise fall back to the 'Polar = other' sheet.

    This function is intentionally fail-safe: if neither source can provide a
    valid z_min value, it raises an exception so the caller can block motion.
    """

    polar = int(round(polar))
    azi = float(azi)

    if exact_sheet_cache is None:
        exact_sheet_cache = {}

    # Try the exact polar sheet first. Cache both hits and misses so a sweep
    # does not repeatedly attempt to open the same missing sheet.
    if polar not in exact_sheet_cache:
        df_exact, sheet_exists = open_exact_calibration_spreadsheet_if_available(polar=polar)
        exact_sheet_cache[polar] = df_exact if sheet_exists else None

    if exact_sheet_cache[polar] is not None:
        return zmin_from_exact_polar_sheet(
            df_exact=exact_sheet_cache[polar],
            polar=polar,
            azi=azi,
            safety_margin_mm=safety_margin_mm,
            round_up_to_mm=round_up_to_mm,
        )

    # Fall back to 'Polar = other'. This keeps non-exact polar angles usable
    # for azimuthal and zaber moves rather than blocking solely because an
    # exact sheet does not exist.
    if df_other is None:
        df_other = get_other_calibration_df(other_sheet_cache)

    rows = df_other.loc[df_other["Polar Angle (degrees)"] == polar]

    if rows.empty:
        raise ValueError(f"No row found in 'Polar = other' for polar {polar} deg.")

    row = rows.iloc[0]

    return zmin_from_other_row(
        row=row,
        azi=azi,
        safety_margin_mm=safety_margin_mm,
        round_up_to_mm=round_up_to_mm,
    )


def build_integer_sweep(start, target):
    """
    Build an inclusive integer sweep from start to target.

    Used for polar motion, where the calibration lookup is currently organized
    by integer polar angles.
    """
    start = int(round(start))
    target = int(round(target))

    if start == target:
        return [start]

    step = 1 if target > start else -1
    return list(range(start, target + step, step))


def build_azimuthal_sweep(start, target):
    """
    Build an ordered azimuthal sweep containing both endpoints and all integer
    azimuthal angles crossed between them.

    This avoids missing an interior integer calibration point while still
    checking the actual non-integer start/target values if they occur.
    """
    start = float(start)
    target = float(target)

    if np.isclose(start, target):
        return [start]

    low = min(start, target)
    high = max(start, target)
    integer_points = list(range(math.ceil(low), math.floor(high) + 1))

    values = [start]
    values.extend(integer_points)
    values.append(target)

    # De-duplicate while preserving numerical order. This prevents duplicate
    # checks when the endpoint is already an integer.
    values = sorted(set(float(v) for v in values))

    if target < start:
        values = values[::-1]

    return values


def build_zmin_records_for_sweep(
    polar_values,
    azi_values,
    zaber_pos,
    exact_sheet_cache=None,
    other_sheet_cache=None,
    safety_margin_mm=0.0,
    round_up_to_mm=None,
):
    """
    Resolve z_min values for paired polar/azimuthal sweep points and mark
    whether the current fixed zaber position breaches each value.

    polar_values and azi_values may either be the same length, or one of them
    may have length 1. A length-1 input is broadcast across the other sweep.
    """
    if exact_sheet_cache is None:
        exact_sheet_cache = {}
    if other_sheet_cache is None:
        other_sheet_cache = {}

    polar_values = list(polar_values)
    azi_values = list(azi_values)

    if len(polar_values) == 1 and len(azi_values) > 1:
        polar_values = polar_values * len(azi_values)
    elif len(azi_values) == 1 and len(polar_values) > 1:
        azi_values = azi_values * len(polar_values)
    elif len(polar_values) != len(azi_values):
        raise ValueError(
            "polar_values and azi_values must have the same length, unless one "
            "of them has length 1."
        )

    records = []

    for polar, azi in zip(polar_values, azi_values):
        z_min, meta = get_zmin_for_polar_and_azi(
            polar=polar,
            azi=azi,
            exact_sheet_cache=exact_sheet_cache,
            other_sheet_cache=other_sheet_cache,
            safety_margin_mm=safety_margin_mm,
            round_up_to_mm=round_up_to_mm,
        )

        records.append(
            {
                "polar": int(round(polar)),
                "azi": float(azi),
                "z_min": float(z_min),
                "source": meta.get("source"),
                "method": meta.get("method"),
                "breach": float(zaber_pos) < float(z_min),
            }
        )

    return pd.DataFrame(records)


def exclusion_zone_check(stage_name, current_positions, target_position):
    """
    Return True if the move breaches or may breach the exclusion zone.
    Return False if the move appears safe.

    Safety policy:
        - All calibration lookup failures block motion.
        - Exact polar sheets are used when available.
        - Non-exact polar angles fall back to the 'Polar = other' sheet.
        - Azimuthal and polar sweeps check every crossed integer angle, not only
          the endpoints.
    """

    exact_sheet_cache = {}
    other_sheet_cache = {}

    if stage_name == 'thor_azi':
        current_polar = int(round(current_positions['thor_polar']))
        phi_start = float(current_positions['thor_azi'])
        phi_target = float(target_position)
        zaber_pos = float(current_positions['zaber'])

        azi_sweep = build_azimuthal_sweep(phi_start, phi_target)
        print(f"Azimuthal sweep from {phi_start} to {phi_target} deg: {azi_sweep}")

        try:
            z_min_df = build_zmin_records_for_sweep(
                polar_values=[current_polar],
                azi_values=azi_sweep,
                zaber_pos=zaber_pos,
                exact_sheet_cache=exact_sheet_cache,
                other_sheet_cache=other_sheet_cache,
                safety_margin_mm=0.0,
                round_up_to_mm=None,
            )
        except Exception as e:
            logger.warning(
                f"Could not resolve exclusion-zone z_min values for requested "
                f"{stage_name} move from {phi_start} to {phi_target} deg at "
                f"polar {current_polar} deg. Blocking move. Reason: {e}"
            )
            return True

        print("\n--- Exclusion zone sweep check ---")
        print(f"stage_name = {stage_name}")
        print(f"current_positions = {current_positions}")
        print(f"target_position = {target_position}")
        print(z_min_df.to_string(index=False))
        print("---------------------------------\n")

        breach_df = z_min_df.loc[z_min_df['breach']]

        if not breach_df.empty:
            first_breach = breach_df.iloc[0]
            worst_breach = breach_df.loc[breach_df['z_min'].idxmax()]
            max_required_row = z_min_df.loc[z_min_df['z_min'].idxmax()]

            logger.warning(
                f"Requested {stage_name} move from {phi_start} to {phi_target} deg "
                f"at polar {current_polar} deg may breach exclusion zone. "
                f"Current zaber position is {zaber_pos} mm. "
                f"First breach occurs at azimuthal angle {first_breach['azi']} deg, "
                f"where required z_min = {first_breach['z_min']} mm "
                f"using {first_breach['source']} / {first_breach['method']}. "
                f"Worst breached point occurs at azimuthal angle {worst_breach['azi']} deg, "
                f"where required z_min = {worst_breach['z_min']} mm. "
                f"Maximum required z_min over the full sweep is "
                f"{max_required_row['z_min']} mm at azimuthal angle "
                f"{max_required_row['azi']} deg."
            )
            return True

        logger.debug(
            f"Requested {stage_name} move from {phi_start} to {phi_target} deg "
            f"at polar {current_polar} deg appears safe. Current zaber "
            f"position is {zaber_pos} mm. Maximum required z_min over sweep "
            f"is {z_min_df['z_min'].max()} mm."
        )
        return False

    elif stage_name == 'thor_polar':
        current_polar = int(round(current_positions['thor_polar']))
        target_polar = int(round(target_position))
        azi = float(current_positions['thor_azi'])
        zaber_pos = float(current_positions['zaber'])

        polar_sweep = build_integer_sweep(current_polar, target_polar)

        try:
            z_min_df = build_zmin_records_for_sweep(
                polar_values=polar_sweep,
                azi_values=[azi],
                zaber_pos=zaber_pos,
                exact_sheet_cache=exact_sheet_cache,
                other_sheet_cache=other_sheet_cache,
                safety_margin_mm=0.0,
                round_up_to_mm=None,
            )
        except Exception as e:
            logger.warning(
                f"Could not resolve exclusion-zone z_min values for requested "
                f"{stage_name} move from {current_polar} to {target_polar} deg "
                f"at azimuthal angle {azi} deg. Blocking move. Reason: {e}"
            )
            return True

        print("\n--- Exclusion zone sweep check ---")
        print(f"stage_name = {stage_name}")
        print(f"current_positions = {current_positions}")
        print(f"target_position = {target_position}")
        print(z_min_df.to_string(index=False))
        print("---------------------------------\n")

        breach_df = z_min_df.loc[z_min_df['breach']]

        if not breach_df.empty:
            first_breach = breach_df.iloc[0]
            worst_breach = breach_df.loc[breach_df['z_min'].idxmax()]
            max_required_row = z_min_df.loc[z_min_df['z_min'].idxmax()]

            logger.warning(
                f"Requested {stage_name} move from {current_polar} to {target_polar} deg "
                f"may breach exclusion zone at azimuthal angle {azi} deg. "
                f"Current zaber position is {zaber_pos} mm. "
                f"First breach occurs at polar {first_breach['polar']} deg, "
                f"where required z_min = {first_breach['z_min']} mm "
                f"using {first_breach['source']} / {first_breach['method']}. "
                f"Worst breached point occurs at polar {worst_breach['polar']} deg, "
                f"where required z_min = {worst_breach['z_min']} mm. "
                f"Maximum required z_min over the full sweep is "
                f"{max_required_row['z_min']} mm at polar "
                f"{max_required_row['polar']} deg."
            )
            return True

        logger.debug(
            f"Requested {stage_name} move from {current_polar} to {target_polar} deg "
            f"appears safe at azimuthal angle {azi} deg. Current zaber "
            f"position is {zaber_pos} mm. Maximum required z_min over sweep "
            f"is {z_min_df['z_min'].max()} mm."
        )
        return False

    elif stage_name == 'zaber':
        current_polar = int(round(current_positions['thor_polar']))
        phi_current = float(current_positions['thor_azi'])
        current_zaber = float(current_positions['zaber'])
        target_zaber = float(target_position)

        try:
            z_min, meta = get_zmin_for_polar_and_azi(
                polar=current_polar,
                azi=phi_current,
                exact_sheet_cache=exact_sheet_cache,
                other_sheet_cache=other_sheet_cache,
                safety_margin_mm=0.0,
                round_up_to_mm=None,
            )
        except Exception as e:
            logger.warning(
                f"Could not resolve exclusion-zone z_min for requested zaber "
                f"move at polar {current_polar} deg and azimuthal angle "
                f"{phi_current} deg. Blocking move. Reason: {e}"
            )
            return True

        if target_zaber < z_min:
            logger.warning(
                f"Requested zaber move from {current_zaber} to {target_zaber} mm "
                f"may breach exclusion zone. Required z_min is {z_min} mm "
                f"at polar {current_polar} deg and azimuthal angle "
                f"{phi_current} deg using {meta.get('source')} / "
                f"{meta.get('method')}."
            )
            return True

        logger.debug(
            f"Requested zaber move from {current_zaber} to {target_zaber} mm "
            f"appears safe. Required z_min is {z_min} mm at polar "
            f"{current_polar} deg and azimuthal angle {phi_current} deg "
            f"using {meta.get('source')} / {meta.get('method')}."
        )
        return False

    else:
        logger.error(f"Unknown stage name '{stage_name}' for exclusion zone check. Blocking move.")
        return True


# %%
if __name__ == "__main__":
    # azi_choice = 56  # degrees
    # polar_choice = 35  # degrees
    # b_target = 2137  # G
    # z_for_b_from_fits, safe, z_min, z_max = find_z_for_b_from_fits(b_target, azi_choice, polar_choice)

    # print(f"Z range: {z_min} mm to {z_max} mm")
    # if not safe:
    #     print(f"Warning: Estimated z position for B = {b_target} G using fit parameters from file for azi {azi_choice} degrees, polar {polar_choice} deg is out of range.")
    # else:
    #     print(f"Estimated z position for B = {b_target} G using fit parameters from file for azi {azi_choice} degrees, polar {polar_choice} deg: {z_for_b_from_fits:.2f} mm")

    stage_name = 'thor_polar'

    current_positions = {
        'thor_azi': 53, 
        'thor_polar': int(50.0), 
        'zaber': 20}  # example current positions
    
    target_position = 11 # example target position for thor_polar

    exc = exclusion_zone_check(stage_name, current_positions, target_position)
    print(f"Exclusion zone check result for {stage_name}: \n{exc}")

    # b_estimated = find_b_for_z_from_fits(z_target=88.5, azi=50, polar=35)
    # print(f"Estimated B-field for z = 20 mm: {b_estimated:.2f} G")

# %%
