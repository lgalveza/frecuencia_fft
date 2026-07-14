"""
rotations.py
------------
Utilities for applying two-stage 3-D rotations to multi-sensor DataFrame data.

Convention (intrinsic XYZ):
    Stage 1:  R1 = Rz(gamma)  @ Ry(beta)  @ Rx(alpha)
    Stage 2:  R2 = Rz(theta_z) @ Ry(theta_y) @ Rx(theta_x)
    Total:    R  = R2 @ R1
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RotationStage:
    """Three elemental rotation matrices for a single stage (XYZ intrinsic)."""

    Rx: np.ndarray
    Ry: np.ndarray
    Rz: np.ndarray

    def combined(self) -> np.ndarray:
        """Return the composed rotation matrix  Rz @ Ry @ Rx."""
        return self.Rz @ self.Ry @ self.Rx


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def create_R(angle: float, axis: str) -> np.ndarray:
    """
    Build a 3×3 rotation matrix for a rotation of `angle` radians about `axis`.

    Parameters
    ----------
    angle : float
        Rotation angle in radians.
    axis : str
        One of {'x', 'y', 'z'} (case-insensitive).

    Returns
    -------
    np.ndarray
        3×3 rotation matrix.

    Raises
    ------
    ValueError
        If `axis` is not one of the accepted values.
    """
    axis = axis.lower()
    c, s = np.cos(angle), np.sin(angle)

    if axis == 'x':
        return np.array([[1,  0,  0],
                         [0,  c, -s],
                         [0,  s,  c]])
    if axis == 'y':
        return np.array([[ c,  0,  s],
                         [ 0,  1,  0],
                         [-s,  0,  c]])
    if axis == 'z':
        return np.array([[ c, -s,  0],
                         [ s,  c,  0],
                         [ 0,  0,  1]])

    raise ValueError(f"Invalid axis '{axis}'. Expected 'x', 'y', or 'z'.")


def build_rotation_stage(angle_x_deg: float,
                         angle_y_deg: float,
                         angle_z_deg: float) -> RotationStage:
    """
    Build a :class:`RotationStage` from three angles given in degrees.

    Parameters
    ----------
    angle_x_deg, angle_y_deg, angle_z_deg : float
        Rotation angles in degrees about the X, Y, and Z axes respectively.

    Returns
    -------
    RotationStage
    """
    return RotationStage(
        Rx=create_R(np.deg2rad(angle_x_deg), 'x'),
        Ry=create_R(np.deg2rad(angle_y_deg), 'y'),
        Rz=create_R(np.deg2rad(angle_z_deg), 'z'),
    )


def build_total_rotation(angles_dict: Dict[str, float]) -> np.ndarray:
    """
    Pre-compose the two rotation stages into a single 3×3 matrix.

    Expected keys in `angles_dict`:
        alpha, beta, gamma          → Stage 1 (X, Y, Z)
        theta_x, theta_y, theta_z   → Stage 2 (X, Y, Z)

    All angles must be in degrees.

    Returns
    -------
    np.ndarray
        3×3 total rotation matrix  R2 @ R1.
    """
    stage1 = build_rotation_stage(
        angles_dict['alpha'],
        angles_dict['beta'],
        angles_dict['gamma'],
    )
    stage2 = build_rotation_stage(
        angles_dict['theta_x'],
        angles_dict['theta_y'],
        angles_dict['theta_z'],
    )
    return stage2.combined() @ stage1.combined()


# ---------------------------------------------------------------------------
# Data transformation
# ---------------------------------------------------------------------------

def transform_data(R_total: np.ndarray, data: np.ndarray) -> np.ndarray:
    """
    Apply a pre-composed rotation matrix to 3×N sensor data.

    Parameters
    ----------
    R_total : np.ndarray
        3×3 rotation matrix (e.g. from :func:`build_total_rotation`).
    data : np.ndarray
        Array of shape (3, N) with X/Y/Z rows.

    Returns
    -------
    np.ndarray
        Rotated data of shape (3, N).
    """
    return R_total @ data


def extract_sensor_matrix(df: pd.DataFrame,
                          channels: List[str],
                          drop_last_sample: bool = True) -> np.ndarray:
    """
    Extract three axis channels from a DataFrame as a (3, N) numpy array.

    Parameters
    ----------
    df : pd.DataFrame
        Source DataFrame.
    channels : list of str
        Exactly three column names corresponding to the X, Y, Z axes.
    drop_last_sample : bool
        When True (default) the last sample is dropped.  Set to False if
        your data does not contain a trailing sentinel/NaN row.

    Returns
    -------
    np.ndarray
        Shape (3, N) or (3, N-1) depending on `drop_last_sample`.

    Raises
    ------
    ValueError
        If `channels` does not contain exactly 3 names.
    """
    if len(channels) != 3:
        raise ValueError(
            f"Expected exactly 3 channels, got {len(channels)}: {channels}"
        )
    matrix = df[channels].to_numpy().T
    return matrix[:, :-1] if drop_last_sample else matrix


# ---------------------------------------------------------------------------
# Column renaming
# ---------------------------------------------------------------------------

_AXIS_MAP: Dict[str, str] = {'1': 'X', '2': 'Y', '3': 'Z'}


def rename_channels_to_axes(channels: List[str]) -> List[str]:
    """
    Map channel suffix ' - 1/2/3' to axis labels ' - X/Y/Z'.
    Channels that do not match the pattern are returned unchanged.

    Example
    -------
    >>> rename_channels_to_axes(["LW432642 - 1", "LW432642 - 2", "OTHER"])
    ['LW432642 - X', 'LW432642 - Y', 'OTHER']
    """
    new_names: List[str] = []
    for channel in channels:
        parts = channel.split(' - ')
        if len(parts) > 1 and parts[-1] in _AXIS_MAP:
            new_name = f"{parts[0]} - {_AXIS_MAP[parts[-1]]}"
        else:
            new_name = channel          # ← always assigned; no stale-value bug
        new_names.append(new_name)
    return new_names


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

_REQUIRED_ANGLE_KEYS = ('alpha', 'beta', 'gamma', 'theta_x', 'theta_y', 'theta_z')


def _validate_sensor_config(sensor_id: str,
                             angles_dict: Dict[str, Any],
                             df_columns: pd.Index) -> None:
    """Raise informative errors for common configuration mistakes."""

    # Check required angle keys
    missing_keys = [k for k in _REQUIRED_ANGLE_KEYS if k not in angles_dict]
    if missing_keys:
        raise ValueError(
            f"Sensor '{sensor_id}' is missing angle keys: {missing_keys}"
        )

    # Check directions list
    directions = angles_dict.get('directions', [])
    if len(directions) != 3:
        raise ValueError(
            f"Sensor '{sensor_id}' must have exactly 3 direction channels, "
            f"got {len(directions)}: {directions}"
        )

    # Check all channels exist in the DataFrame
    missing_cols = [ch for ch in directions if ch not in df_columns]
    if missing_cols:
        raise ValueError(
            f"Sensor '{sensor_id}': the following channels are not present "
            f"in the DataFrame: {missing_cols}"
        )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def apply_rotations(df: pd.DataFrame,
                    sensors_angles: Dict[str, Dict[str, Any]],
                    drop_last_sample: bool = True) -> pd.DataFrame:
    """
    Rotate each sensor's 3-axis channels and return a combined DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Source data whose columns include all sensor channels.
    sensors_angles : dict
        Mapping of sensor_id → config dict.  Each config dict must contain:

        * ``'directions'`` : list of 3 column names  (raw axis channels)
        * ``'alpha'``, ``'beta'``, ``'gamma'``        : Stage-1 angles (degrees)
        * ``'theta_x'``, ``'theta_y'``, ``'theta_z'`` : Stage-2 angles (degrees)

    drop_last_sample : bool
        Passed through to :func:`extract_sensor_matrix`.

    Returns
    -------
    pd.DataFrame
        Concatenated rotated signals.  Columns are renamed so that numeric
        suffixes (``- 1/2/3``) become axis labels (``- X/Y/Z``).
    """
    rotated_channels: Dict[str, np.ndarray] = {}

    for sensor_id, angles_dict in sensors_angles.items():

        # 1. Validate before doing any work
        _validate_sensor_config(sensor_id, angles_dict, df.columns)

        # 2. Build the total rotation matrix ONCE (not inside transform_data)
        R_total = build_total_rotation(angles_dict)

        # 3. Extract raw 3×N data and rotate
        raw_data = extract_sensor_matrix(df, angles_dict['directions'],
                                         drop_last_sample=drop_last_sample)
        rotated = transform_data(R_total, raw_data)   # shape (3, N)

        # 4. Rename columns and store
        new_names = rename_channels_to_axes(angles_dict['directions'])
        for col_name, row_data in zip(new_names, rotated):
            rotated_channels[col_name] = np.asarray(row_data).ravel()

    result = pd.DataFrame(rotated_channels)
    return result.dropna(axis=0).reset_index(drop=True)
