
"""
Deterministic, grid-based short-horizon disaster-risk forecasting.

This module is deliberately independent of Gemini, FastAPI, and the existing
simulation engine. It accepts timestamped, normalized risk grids and returns
numerical forecasts. It does not manufacture observations or coordinates.

All risk values must be normalized to [0, 1]. Times are minutes on one
consistent clock. A forecast is only as meaningful as the timestamped input
observations supplied by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

Grid = list[list[float]]


@dataclass(frozen=True)
class ScenarioParameters:
    diffusion: float
    growth_gain: float
    acceleration_gain: float
    decay: float


SCENARIO_PARAMETERS: dict[str, ScenarioParameters] = {
    # Coefficients are conservative simulation defaults, not calibrated
    # physical constants or validated disaster-propagation laws.
    "cyclone": ScenarioParameters(0.08, 0.055, 0.012, 0.008),
    "earthquake": ScenarioParameters(0.025, 0.070, 0.010, 0.012),
    "flood": ScenarioParameters(0.12, 0.060, 0.015, 0.006),
}


@dataclass(frozen=True)
class GridObservation:
    time_minutes: float
    risk: Sequence[Sequence[float]]


def _validate_grid(
    grid: Sequence[Sequence[float]],
    name: str
) -> tuple[int, int]:

    if (
        not isinstance(grid, Sequence)
        or isinstance(grid, (str, bytes))
        or not grid
    ):
        raise ValueError(f"{name} must be a non-empty 2D grid")

    width = len(grid[0])

    if width == 0:
        raise ValueError(f"{name} rows cannot be empty")

    for row in grid:

        if len(row) != width:
            raise ValueError(f"{name} must be rectangular")

        for value in row:

            if (
                not isinstance(value, (int, float))
                or not isfinite(float(value))
            ):
                raise ValueError(
                    f"{name} values must be finite numbers"
                )

            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(
                    f"{name} values must be normalized to [0, 1]"
                )

    return len(grid), width


def _copy_grid(
    grid: Sequence[Sequence[float]]
) -> Grid:

    return [
        [float(value) for value in row]
        for row in grid
    ]


def _zeros(height: int, width: int) -> Grid:

    return [
        [0.0 for _ in range(width)]
        for _ in range(height)
    ]


def _laplacian(
    grid: Grid,
    y: int,
    x: int
) -> float:
    """
    Five-point finite-difference Laplacian
    with zero-flux edge handling.
    """

    height, width = len(grid), len(grid[0])

    center = grid[y][x]

    left = grid[y][x - 1] if x > 0 else center
    right = grid[y][x + 1] if x < width - 1 else center

    up = grid[y - 1][x] if y > 0 else center
    down = grid[y + 1][x] if y < height - 1 else center

    return left + right + up + down - 4.0 * center


def _time_derivatives(
    observations: Sequence[GridObservation]
) -> tuple[Grid, Grid]:
    """
    Estimate the latest first and second temporal derivatives per cell.
    """

    latest = observations[-1]

    height, width = (
        len(latest.risk),
        len(latest.risk[0])
    )

    first = _zeros(height, width)
    second = _zeros(height, width)

    previous = observations[-2]

    dt1 = latest.time_minutes - previous.time_minutes

    for y in range(height):
        for x in range(width):

            first[y][x] = (
                float(latest.risk[y][x])
                - float(previous.risk[y][x])
            ) / dt1

    if len(observations) >= 3:

        earlier = observations[-3]

        dt0 = previous.time_minutes - earlier.time_minutes

        # Difference the two interval slopes over the midpoint separation.

        for y in range(height):
            for x in range(width):

                slope0 = (
                    float(previous.risk[y][x])
                    - float(earlier.risk[y][x])
                ) / dt0

                midpoint_gap = (dt0 + dt1) / 2.0

                second[y][x] = (
                    first[y][x] - slope0
                ) / midpoint_gap

    return first, second


def _cumulative_exposure(
    observations: Sequence[GridObservation]
) -> Grid:
    """
    Trapezoidal integral of observed risk over time,
    in risk-minutes.
    """

    height = len(observations[-1].risk)
    width = len(observations[-1].risk[0])

    exposure = _zeros(height, width)

    for left, right in zip(
        observations,
        observations[1:]
    ):

        dt = right.time_minutes - left.time_minutes

        for y in range(height):
            for x in range(width):

                exposure[y][x] += (
                    (
                        float(left.risk[y][x])
                        + float(right.risk[y][x])
                    ) * 0.5 * dt
                )

    return exposure


def _classify(value: float) -> str:

    if value >= 0.80:
        return "life_threatening"

    if value >= 0.60:
        return "critical"

    if value >= 0.40:
        return "high"

    if value >= 0.20:
        return "moderate"

    return "low"


def forecast_risk(
    scenario: str,
    observations: Sequence[GridObservation],
    horizons_minutes: Sequence[int] = (10, 15, 20),
    *,
    time_step_minutes: float = 1.0,
) -> dict:
    """
    Forecast a normalized risk field using a reaction-diffusion-inspired PDE.

    PDE-inspired update:

        dR/dt = D * Laplacian(R)
                 + a * max(dI/dt, 0)
                 + b * max(d2I/dt2, 0)
                 - c * R

    I is the supplied observed risk field.

    The equation is a transparent simulation model.
    Its coefficients must be calibrated before operational use.
    """

    scenario = scenario.lower().strip()

    if scenario not in SCENARIO_PARAMETERS:
        raise ValueError(
            f"Unsupported scenario: {scenario}"
        )

    if len(observations) < 2:
        raise ValueError(
            "At least two timestamped observations are required"
        )

    if (
        not isfinite(time_step_minutes)
        or time_step_minutes <= 0
    ):
        raise ValueError(
            "time_step_minutes must be a positive finite number"
        )

    # --------------------------------------------------
    # 1. Validate observations
    # --------------------------------------------------

    shape = _validate_grid(
        observations[0].risk,
        "observation grid"
    )

    previous_time = None

    for index, observation in enumerate(observations):

        current_shape = _validate_grid(
            observation.risk,
            f"observation[{index}] grid"
        )

        if current_shape != shape:
            raise ValueError(
                "All observation grids must have identical dimensions"
            )

        if not isfinite(observation.time_minutes):
            raise ValueError(
                "Observation timestamps must be finite"
            )

        if (
            previous_time is not None
            and observation.time_minutes <= previous_time
        ):
            raise ValueError(
                "Observation timestamps must be strictly increasing"
            )

        previous_time = observation.time_minutes

    # --------------------------------------------------
    # 2. Validate forecast horizons
    # --------------------------------------------------

    horizons = sorted(
        set(int(h) for h in horizons_minutes)
    )

    if not horizons or horizons[0] <= 0:
        raise ValueError(
            "Forecast horizons must be positive integers"
        )

    # --------------------------------------------------
    # 3. Load scenario-specific parameters
    # --------------------------------------------------

    params = SCENARIO_PARAMETERS[scenario]

    # Explicit 2-D diffusion is stable for:
    #
    # D * dt <= 1/4
    #
    # Assuming unit spatial grid spacing.
    #
    # We use 0.20 as a conservative safety margin.

    stable_step = min(
        time_step_minutes,
        0.20 / max(params.diffusion, 1e-12)
    )

    if stable_step <= 0:
        raise ValueError(
            "Numerical time step is unstable"
        )

    # --------------------------------------------------
    # 4. Initialize numerical calculations
    # --------------------------------------------------

    current = _copy_grid(
        observations[-1].risk
    )

    first_derivative, second_derivative = (
        _time_derivatives(observations)
    )

    exposure = _cumulative_exposure(
        observations
    )

    results: dict[int, Grid] = {}

    max_horizon = horizons[-1]

    elapsed = 0.0

    # --------------------------------------------------
    # 5. Reaction-diffusion forecasting
    # --------------------------------------------------

    while elapsed < max_horizon - 1e-12:

        # Find the next forecast horizon that has not
        # yet been calculated.

        next_horizon = next(
            horizon
            for horizon in horizons
            if horizon not in results
        )

        # IMPORTANT:
        # Never allow a numerical step to cross
        # a requested forecast horizon.

        time_to_horizon = next_horizon - elapsed

        dt = min(
            stable_step,
            time_to_horizon,
            max_horizon - elapsed
        )

        next_grid = _zeros(
            shape[0],
            shape[1]
        )

        for y in range(shape[0]):
            for x in range(shape[1]):

                # Positive deterioration rate.

                growth = (
                    params.growth_gain
                    * max(
                        0.0,
                        first_derivative[y][x]
                    )
                )

                # Positive deterioration acceleration.

                acceleration = (
                    params.acceleration_gain
                    * max(
                        0.0,
                        second_derivative[y][x]
                    )
                )

                # Spatial diffusion.

                diffusion = (
                    params.diffusion
                    * _laplacian(
                        current,
                        y,
                        x
                    )
                )

                # Natural risk decay.

                decay = (
                    params.decay
                    * current[y][x]
                )

                # Explicit Euler numerical update.

                value = current[y][x] + dt * (
                    diffusion
                    + growth
                    + acceleration
                    - decay
                )

                # Maintain normalized risk values.

                next_grid[y][x] = min(
                    1.0,
                    max(0.0, value)
                )

        current = next_grid

        elapsed += dt

        # Capture each forecast exactly at its
        # requested simulation time.

        for horizon in horizons:

            if (
                horizon not in results
                and elapsed >= horizon - 1e-9
            ):

                results[horizon] = _copy_grid(
                    current
                )

    # --------------------------------------------------
    # 6. Identify and rank geographical hotspots
    # --------------------------------------------------

    hotspots = []

    for y in range(shape[0]):
        for x in range(shape[1]):

            value = current[y][x]

            hotspots.append({

                "cell": {
                    "x": x,
                    "y": y
                },

                "projected_risk": round(
                    value,
                    4
                ),

                "priority": _classify(
                    value
                ),

                "observed_cumulative_exposure_risk_minutes": round(
                    exposure[y][x],
                    4
                ),

                "latest_deterioration_rate_per_minute": round(
                    first_derivative[y][x],
                    6
                ),

                "latest_acceleration_per_minute_squared": round(
                    second_derivative[y][x],
                    8
                ),

            })

    hotspots.sort(
        key=lambda item: item["projected_risk"],
        reverse=True
    )

    # --------------------------------------------------
    # 7. Return forecast results
    # --------------------------------------------------

    return {

        "scenario": scenario,

        "model": "reaction_diffusion_inspired_v1",

        "forecast_type": (
            "simulation_projection_not_validated_real_world_prediction"
        ),

        "observation_count": len(observations),

        "observation_time_range_minutes": [
            observations[0].time_minutes,
            observations[-1].time_minutes
        ],

        "forecast_horizons_minutes": {
            str(h): results[h]
            for h in horizons
        },

        "top_hotspots_at_max_horizon": hotspots[:10],

        "numerical_method": {

            "temporal_derivative": "finite_difference",

            "temporal_acceleration": (
                "difference_of_interval_slopes"
            ),

            "cumulative_exposure": (
                "trapezoidal_integration"
            ),

            "spatial_diffusion": (
                "five_point_finite_difference_laplacian"
            ),

            "boundary_condition": (
                "zero_flux_neumann_approximation"
            ),

            "time_step_minutes": round(
                stable_step,
                6
            ),

        },

        "coefficient_notice": (
            "Scenario coefficients are provisional simulation defaults, not "
            "calibrated physical constants. Do not use for real-world dispatch "
            "without validated observations, calibration, and safety checks."
        ),

    }
