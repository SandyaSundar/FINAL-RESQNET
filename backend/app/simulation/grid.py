"""Canonical RESQNET hex-grid geometry derived from ``resqnet-ui/src/hex.ts``."""

from __future__ import annotations

import math
from typing import Final

COLS: Final = 25
ROWS: Final = 35
N: Final = COLS * ROWS
SIZE_METRES: Final = 29.0
RADIUS_CELLS: Final = 22
CENTER_COLUMN: Final = 12
CENTER_ROW: Final = 16
LAUNCHPAD: Final[tuple[int, int]] = (CENTER_COLUMN, ROWS - 1)
DEFAULT_CENTER_LON_LAT: Final[tuple[float, float]] = (145.1265, -37.816)
SQ3: Final = math.sqrt(3.0)
R_EARTH_METRES: Final = 111320.0

_NEIGHBOUR_OFFSETS: Final[tuple[tuple[tuple[int, int], ...], ...]] = (
    ((1, 0), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1)),
    ((1, 0), (1, -1), (0, -1), (-1, 0), (0, 1), (1, 1)),
)


def is_valid_coordinate(col: int, row: int) -> bool:
    """Return whether ``(col, row)`` is inside the rectangular lattice."""

    return (
        isinstance(col, int)
        and not isinstance(col, bool)
        and isinstance(row, int)
        and not isinstance(row, bool)
        and 0 <= col < COLS
        and 0 <= row < ROWS
    )


def cell_id(col: int, row: int) -> int:
    """Convert an odd-row coordinate to the frontend's linear cell ID."""

    if not is_valid_coordinate(col, row):
        raise ValueError(f"Invalid grid coordinate: {(col, row)!r}")
    return row * COLS + col


def cell_coordinate(identifier: int) -> tuple[int, int]:
    """Convert a frontend-compatible linear cell ID to ``(col, row)``."""

    if (
        not isinstance(identifier, int)
        or isinstance(identifier, bool)
        or not 0 <= identifier < N
    ):
        raise ValueError(f"Invalid cell ID: {identifier!r}")
    return identifier % COLS, identifier // COLS


def cell_xy(col: int, row: int) -> tuple[float, float]:
    """Return the frontend's local metre coordinates for a cell centre."""

    if not is_valid_coordinate(col, row):
        raise ValueError(f"Invalid grid coordinate: {(col, row)!r}")
    return (
        SIZE_METRES * SQ3 * (col + 0.5 * (row & 1)),
        SIZE_METRES * 1.5 * row,
    )


_MID_XY: Final[tuple[float, float]] = cell_xy(CENTER_COLUMN, CENTER_ROW)
_RADIUS_METRES: Final[float] = SIZE_METRES * RADIUS_CELLS


def _in_hex(x: float, y: float, radius: float) -> bool:
    dx = abs(x - _MID_XY[0])
    dy = abs(y - _MID_XY[1])
    return (
        dx <= (SQ3 / 2.0) * radius + 1e-6
        and dx / SQ3 + dy <= radius + 1e-6
    )


def is_search_area_cell(col: int, row: int) -> bool:
    """Return whether a lattice cell centre belongs to the frontend search area."""

    if not is_valid_coordinate(col, row):
        return False
    return _in_hex(*cell_xy(col, row), _RADIUS_METRES)


SEARCHABLE_CELL_IDS: Final[tuple[int, ...]] = tuple(
    identifier
    for identifier in range(N)
    if is_search_area_cell(*cell_coordinate(identifier))
)
SEARCHABLE_CELLS: Final[frozenset[int]] = frozenset(SEARCHABLE_CELL_IDS)


def neighbours(col: int, row: int) -> tuple[tuple[int, int], ...]:
    """Return valid six-direction odd-row neighbours in frontend order."""

    if not is_valid_coordinate(col, row):
        raise ValueError(f"Invalid grid coordinate: {(col, row)!r}")
    return tuple(
        (candidate_col, candidate_row)
        for delta_col, delta_row in _NEIGHBOUR_OFFSETS[row & 1]
        if is_valid_coordinate(
            candidate_col := col + delta_col,
            candidate_row := row + delta_row,
        )
    )


def _cube(col: int, row: int) -> tuple[int, int, int]:
    x = col - (row - (row & 1)) // 2
    return x, -x - row, row


def hex_distance(
    first: tuple[int, int],
    second: tuple[int, int],
) -> int:
    """Return the frontend's cube-coordinate hex distance."""

    if not is_valid_coordinate(*first) or not is_valid_coordinate(*second):
        raise ValueError("Both coordinates must be valid grid positions")
    first_cube = _cube(*first)
    second_cube = _cube(*second)
    return max(
        abs(first_cube[index] - second_cube[index])
        for index in range(3)
    )


def cell_latlon(
    col: int,
    row: int,
    center_lon_lat: tuple[float, float] = DEFAULT_CENTER_LON_LAT,
) -> tuple[float, float]:
    """Convert a cell centre to ``(longitude, latitude)`` like the frontend."""

    center_lon, center_lat = center_lon_lat
    if not (
        math.isfinite(center_lon)
        and math.isfinite(center_lat)
        and -180 <= center_lon <= 180
        and -90 <= center_lat <= 90
    ):
        raise ValueError("center_lon_lat must contain valid finite coordinates")
    x, y = cell_xy(col, row)
    center_x, center_y = _MID_XY
    meters_per_longitude = R_EARTH_METRES * math.cos(math.radians(center_lat))
    if meters_per_longitude == 0:
        raise ValueError("center latitude cannot be at a pole")
    return (
        center_lon + (x - center_x) / meters_per_longitude,
        center_lat - (y - center_y) / R_EARTH_METRES,
    )
