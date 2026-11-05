from __future__ import annotations

import math

from app.simulation.grid import SEARCHABLE_CELLS, cell_coordinate, cell_xy, hex_distance


class SectorSweep:
    """Deterministic six-sector sweep using local hex-cell angles.

    Sector symmetry is defined by six equal angular bins around the mapped
    operational base. Odd-row offset cells are converted to local metric
    coordinates before binning, so row parity does not bias sector ownership.
    """

    def __init__(
        self,
        operational_base: tuple[int, int],
        sector_count: int = 6,
    ) -> None:
        self.operational_base = operational_base
        self.sector_count = sector_count
        self._base_xy = cell_xy(*operational_base)

    def sector_for(self, cell: tuple[int, int]) -> int:
        x, y = cell_xy(*cell)
        angle = math.atan2(y - self._base_xy[1], x - self._base_xy[0])
        normalized = (angle + math.pi) / (2 * math.pi)
        return int(normalized * self.sector_count) % self.sector_count

    def next_target(
        self,
        *,
        queen_position: tuple[int, int],
        covered_cells: set[int],
        worker_targets: set[tuple[int, int]],
        queen_sector: int,
    ) -> tuple[int, int] | None:
        candidates = [
            cell_coordinate(identifier)
            for identifier in SEARCHABLE_CELLS
            if identifier not in covered_cells
            and cell_coordinate(identifier) not in worker_targets
            and self.sector_for(cell_coordinate(identifier)) == queen_sector
        ]
        return min(
            candidates,
            key=lambda cell: (hex_distance(queen_position, cell), cell[1], cell[0]),
            default=None,
        )
