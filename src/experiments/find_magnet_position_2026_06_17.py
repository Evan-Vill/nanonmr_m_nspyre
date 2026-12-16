# %%
from scipy.optimize import curve_fit, fsolve
import numpy as np
import pandas as pd
import os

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


EXACT_POLARS = {-35, 0, 35}


OTHER_NUMERIC_COLUMNS = [
    "Polar Angle (degrees)",
    "Azimuthal Max (degrees)",
    "Azimuthal Min (degrees)",
    "Z Max (mm)",
    "Z Min (mm)",
    "P100 Z Min (mm)",
    "P0 Z Min (mm)",
]


def clean_other_calibration_df(df_other):
    """
    Convert the 'Polar = other' sheet into numeric values.
    Strings like 'NA' become np.nan.
    """
    df = df_other.copy()
    df = df.replace(["NA", "N/A", ""], np.nan)

    for col in OTHER_NUMERIC_COLUMNS:
        if col not in df.columns:
            raise KeyError(f"Missing required column in 'Polar = other' sheet: {col}")

        df[col] = pd.to_numeric(df[col], errors="coerce")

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
    """

    polar = row["Polar Angle (degrees)"]
    azi_min = row["Azimuthal Min (degrees)"]
    azi_max = row["Azimuthal Max (degrees)"]
    center_z_min = row["Z Min (mm)"]
    p0_z_min = row["P0 Z Min (mm)"]
    p100_z_min = row["P100 Z Min (mm)"]

    if pd.isna(polar):
        raise ValueError("Missing polar angle.")

    if not (0 <= azi <= 100):
        raise ValueError(f"Azimuthal angle {azi} deg is outside expected range 0–100 deg.")

    # Exact endpoint cases.
    if azi == 0:
        if pd.isna(p0_z_min):
            raise ValueError(f"Missing P0 Z Min for polar {polar} deg.")
        z_min = p0_z_min
        method = "other_endpoint_p0"

    elif azi == 100:
        if pd.isna(p100_z_min):
            raise ValueError(f"Missing P100 Z Min for polar {polar} deg.")
        z_min = p100_z_min
        method = "other_endpoint_p100"

    else:
        # For all non-endpoint azimuthal angles, we need the central range.
        if pd.isna(azi_min) or pd.isna(azi_max) or pd.isna(center_z_min):
            raise ValueError(
                f"Missing azimuthal min/max range or Z Min for polar {polar} deg."
            )

        azi_low = min(azi_min, azi_max)
        azi_high = max(azi_min, azi_max)

        if azi_low <= azi <= azi_high:
            z_min = center_z_min
            method = "other_center_min_range"

        elif azi < azi_low:
            if pd.isna(p0_z_min):
                raise ValueError(
                    f"Cannot interpolate low-azimuth side for polar {polar} deg: "
                    f"P0 Z Min is missing."
                )

            z_min = np.interp(
                azi,
                [0.0, azi_low],
                [p0_z_min, center_z_min],
            )
            method = "other_interp_p0_to_center"

        else:  # azi > azi_high
            if pd.isna(p100_z_min):
                raise ValueError(
                    f"Cannot interpolate high-azimuth side for polar {polar} deg: "
                    f"P100 Z Min is missing."
                )

            z_min = np.interp(
                azi,
                [azi_high, 100.0],
                [center_z_min, p100_z_min],
            )
            method = "other_interp_center_to_p100"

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
        b_cal_df = pd.read_excel(b_field_cal_file, sheet_name=f"Polar = other")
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

def get_zmin_for_polar_and_azi(
    polar,
    azi,
    df_other,
    exact_sheet_cache,
    safety_margin_mm=0.0,
    round_up_to_mm=None,
):
    """
    Resolve z_min at one polar angle and one azimuthal angle.

    Uses exact polar sheet if available.
    Otherwise uses 'Polar = other'.
    """

    polar = int(round(polar))

    if polar in EXACT_POLARS:
        if polar not in exact_sheet_cache:
            df_exact, sheet_exists = try_open_calibration_spreadsheet(polar=polar)

            if not sheet_exists:
                raise ValueError(
                    f"Expected exact calibration sheet for polar {polar} deg, "
                    f"but it could not be opened."
                )

            exact_sheet_cache[polar] = df_exact

        return zmin_from_exact_polar_sheet(
            df_exact=exact_sheet_cache[polar],
            polar=polar,
            azi=azi,
            safety_margin_mm=safety_margin_mm,
            round_up_to_mm=round_up_to_mm,
        )

    # Otherwise use 'Polar = other'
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



def exclusion_zone_check(stage_name, current_positions, target_position):
    """
    Return True if the move breaches or may breach the exclusion zone.
    Return False if the move appears safe.
    """

    if stage_name == 'thor_azi':
        try:
            b_cal_df = open_calibration_spreadsheet(
                polar=round(current_positions['thor_polar'])
            )
        except Exception as e:
            logger.error(f"Error opening calibration spreadsheet for \u03b8 = {current_positions['thor_polar']} degrees.")
            logger.error(f"Exception: {e}")
            return True  # fail safe

        phi_start = current_positions['thor_azi']
        phi_target = target_position
        zaber_pos = current_positions['zaber']

        # Find nearest calibration angles for start and target positions (handles floating-point precision)
        idx_start = (b_cal_df['Azimuthal Angle (degrees)'] - phi_start).abs().idxmin()
        idx_target = (b_cal_df['Azimuthal Angle (degrees)'] - phi_target).abs().idxmin()
        
        phi_start_cal = b_cal_df.loc[idx_start, 'Azimuthal Angle (degrees)']
        phi_target_cal = b_cal_df.loc[idx_target, 'Azimuthal Angle (degrees)']

        phi_min = min(phi_start_cal, phi_target_cal)
        phi_max = max(phi_start_cal, phi_target_cal)

        rows_to_sweep = b_cal_df.loc[
            (b_cal_df['Azimuthal Angle (degrees)'] >= phi_min)
            & (b_cal_df['Azimuthal Angle (degrees)'] <= phi_max)
        ]

        if rows_to_sweep.empty:
            logger.warning(
                f"No exclusion-zone calibration data found between "
                f"{phi_min} and {phi_max} degrees. Blocking move."
            )
            return True

        breach_mask = zaber_pos < rows_to_sweep['Z Min (mm)'] # check if current zaber position is smaller than any of the min z values in the sweep range, which would indicate a breach of the exclusion zone at some point during the move from start to target position

        if breach_mask.any():
            breached_rows = rows_to_sweep.loc[breach_mask]
            worst_row = breached_rows.loc[breached_rows['Z Min (mm)'].idxmax()]

            logger.warning(
                f"Requested {stage_name} move from {phi_start} to {phi_target} degrees "
                f"may breach exclusion zone. Current zaber position is {zaber_pos} mm, "
                f"but required z_min reaches {worst_row['Z Min (mm)']} mm "
                f"at azimuthal angle {worst_row['Azimuthal Angle (degrees)']} degrees."
            )

            return True

        return False
    
    elif stage_name == 'thor_polar':
        current_polar = int(round(current_positions['thor_polar']))
        target_polar = int(round(target_position))
        azi = current_positions['thor_azi']
        zaber_pos = current_positions['zaber']

        try:
            df_other_raw = open_other_calibration_spreadsheet()
            df_other = clean_other_calibration_df(df_other_raw)
        except Exception as e:
            logger.error(
                f"Error opening or cleaning 'Polar = other' calibration sheet: {e}"
            )
            return True  # fail safe

        step = 1 if target_polar > current_polar else -1

        polar_sweep = list(
            range(
                current_polar,
                target_polar + step,
                step,
            )
        )

        exact_sheet_cache = {}
        z_min_records = []

        for polar in polar_sweep:
            try:
                z_min, meta = get_zmin_for_polar_and_azi(
                    polar=polar,
                    azi=azi,
                    df_other=df_other,
                    exact_sheet_cache=exact_sheet_cache,

                    # Optional conservatism. Leave these at zero/None initially.
                    safety_margin_mm=0.0,
                    round_up_to_mm=None,
                )

            except Exception as e:
                logger.warning(
                    f"Could not resolve exclusion-zone z_min for polar {polar} deg "
                    f"at azimuthal angle {azi} deg. Blocking move. Reason: {e}"
                )
                return True  # fail safe

            z_min_records.append(
                {
                    "polar": polar,
                    "azi": azi,
                    "z_min": z_min,
                    "source": meta.get("source"),
                    "method": meta.get("method"),
                    "breach": zaber_pos < z_min,
                }
            )

        z_min_df = pd.DataFrame(z_min_records)

        breach_df = z_min_df.loc[z_min_df["breach"]]

        if not breach_df.empty:
            first_breach = breach_df.iloc[0]
            worst_breach = breach_df.loc[breach_df["z_min"].idxmax()]
            max_required = z_min_df["z_min"].max()
            max_required_row = z_min_df.loc[z_min_df["z_min"].idxmax()]

            logger.warning(
                f"Requested {stage_name} move from {current_polar} to {target_polar} deg "
                f"may breach exclusion zone at azimuthal angle {azi} deg. "
                f"Current zaber position is {zaber_pos} mm. "
                f"First breach occurs at polar {first_breach['polar']} deg, "
                f"where required z_min = {first_breach['z_min']} mm "
                f"using {first_breach['source']} / {first_breach['method']}. "
                f"Worst breached point occurs at polar {worst_breach['polar']} deg, "
                f"where required z_min = {worst_breach['z_min']} mm. "
                f"Maximum required z_min over the full sweep is {max_required} mm "
                f"at polar {max_required_row['polar']} deg."
            )

            return True

        logger.debug(
            f"Requested {stage_name} move from {current_polar} to {target_polar} deg "
            f"appears safe at azimuthal angle {azi} deg. "
            f"Current zaber position is {zaber_pos} mm. "
            f"Maximum required z_min over sweep is {z_min_df['z_min'].max()} mm."
        )

        return False

    elif stage_name == 'zaber':
        try:
            b_cal_df = open_calibration_spreadsheet(
                polar=round(current_positions['thor_polar'])
            )
        except Exception as e:
            logger.error(f"Error opening calibration spreadsheet for exclusion zone check: {e}")
            return True  # fail safe
        
        phi_current = current_positions['thor_azi']
        
        # Find nearest azimuthal angle in calibration data (handles floating-point precision)
        idx = (b_cal_df['Azimuthal Angle (degrees)'] - phi_current).abs().idxmin()
        row = b_cal_df.loc[[idx]]
        
        if row.empty:
            logger.warning(
                f"No exclusion-zone calibration data found for current azimuthal angle {phi_current} degrees. Blocking move."
            )
            return True
        
        z_min = row['Z Min (mm)'].iloc[0]
        if target_position < z_min:
            logger.warning(
                f"Requested zaber move to {target_position} mm may breach exclusion zone. "
                f"Current zaber position is {current_positions['zaber']} mm, but required z_min is {z_min} mm at current azimuthal angle {phi_current} degrees."
            )
            return True
        
        return False
    
    else:
        logger.error(f"Unknown stage name '{stage_name}' for exclusion zone check. Blocking move.")
        return True
    
# def exclusion_zone():
#     pass

# def exclusion_zone_check(current_positions, target_position, stage_name, exclusion_zones):
#     """Check if the target position for a move is within any defined exclusion zones."""
#     for zone in exclusion_zones:
#         if stage_name == zone['stage']:
#             if abs(target_position - current_positions[stage_name]) < zone['radius']:
#                 logger.warning(f"Requested move to position {target_position} for stage {stage_name} is within exclusion zone around current position {current_positions[stage_name]} with radius {zone['radius']}. Move may not be safe.")
#                 return False
#     return True


# if __name__ == "__main__":
#     # azi_choice = 56  # degrees
#     # polar_choice = 35  # degrees
#     # b_target = 2137  # G
#     # z_for_b_from_fits, safe, z_min, z_max = find_z_for_b_from_fits(b_target, azi_choice, polar_choice)

#     # print(f"Z range: {z_min} mm to {z_max} mm")
#     # if not safe:
#     #     print(f"Warning: Estimated z position for B = {b_target} G using fit parameters from file for azi {azi_choice} degrees, polar {polar_choice} deg is out of range.")
#     # else:
#     #     print(f"Estimated z position for B = {b_target} G using fit parameters from file for azi {azi_choice} degrees, polar {polar_choice} deg: {z_for_b_from_fits:.2f} mm")

#     stage_name = 'thor_azi'
#     current_positions = {'thor_azi': 50, 'thor_polar': int(35.0), 'zaber': 20}  # example current positions
#     target_position = 35 # example target position for thor_azi

#     exc = exclusion_zone_check(stage_name, current_positions, target_position)
#     print(f"Exclusion zone check result for {stage_name}: {exc}")

#     b_estimated = find_b_for_z_from_fits(z_target=88.5, azi=50, polar=35)
#     print(f"Estimated B-field for z = 20 mm: {b_estimated:.2f} G")
