from app.simulation.grid import (
    COLS,
    LAUNCHPAD,
    N,
    ROWS,
    SEARCHABLE_CELL_IDS,
    cell_coordinate,
    cell_id,
    hex_distance,
    is_search_area_cell,
    is_valid_coordinate,
    neighbours,
)


def _frontend_reference_mask():
    size = 29
    radius_cells = 22
    center = (12, 16)
    sqrt_three = 3**0.5

    def xy(col, row):
        return (
            size * sqrt_three * (col + 0.5 * (row & 1)),
            size * 1.5 * row,
        )

    mid_x, mid_y = xy(*center)
    radius = size * radius_cells
    expected = set()
    for identifier in range(N):
        col, row = identifier % COLS, identifier // COLS
        x, y = xy(col, row)
        dx, dy = abs(x - mid_x), abs(y - mid_y)
        if dx <= sqrt_three / 2 * radius + 1e-6 and dx / sqrt_three + dy <= radius + 1e-6:
            expected.add(identifier)
    return expected


def test_frontend_dimensions_and_cell_id_round_trip():
    assert (COLS, ROWS, N) == (25, 35, 875)
    for identifier in (0, 12, 24, 25, 874):
        assert cell_id(*cell_coordinate(identifier)) == identifier


def test_odd_and_even_row_neighbours_match_frontend_offsets():
    assert neighbours(12, 16) == (
        (13, 16), (12, 15), (11, 15), (11, 16), (11, 17), (12, 17)
    )
    assert neighbours(12, 17) == (
        (13, 17), (13, 16), (12, 16), (11, 17), (12, 18), (13, 18)
    )


def test_neighbourhood_is_symmetric_for_valid_cells():
    for row in range(ROWS):
        for col in range(COLS):
            for neighbour in neighbours(col, row):
                assert (col, row) in neighbours(*neighbour)


def test_all_grid_boundaries_have_valid_neighbours_only():
    for col, row in (
        *((col, 0) for col in range(COLS)),
        *((col, ROWS - 1) for col in range(COLS)),
        *((0, row) for row in range(ROWS)),
        *((COLS - 1, row) for row in range(ROWS)),
    ):
        for neighbour in neighbours(col, row):
            assert is_valid_coordinate(*neighbour)


def test_boundaries_and_distance():
    assert is_valid_coordinate(0, 0)
    assert is_valid_coordinate(24, 34)
    assert not is_valid_coordinate(-1, 0)
    assert not is_valid_coordinate(25, 0)
    assert not is_valid_coordinate(0, 35)
    assert hex_distance((12, 16), (12, 16)) == 0
    assert hex_distance((12, 16), (13, 16)) == 1
    assert hex_distance((12, 16), (11, 17)) == 1


def test_search_mask_and_launchpad_match_frontend_rules():
    assert set(SEARCHABLE_CELL_IDS) == _frontend_reference_mask()
    assert all(is_search_area_cell(*cell_coordinate(identifier)) for identifier in SEARCHABLE_CELL_IDS)
    assert is_valid_coordinate(*LAUNCHPAD)
    assert not is_search_area_cell(*LAUNCHPAD)
