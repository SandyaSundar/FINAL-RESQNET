# RESQNET Predictive Risk Engine — Handoff

## Purpose
This package contains the standalone, grid-based predictive risk engine for RESQNET. It accepts timestamped, normalized risk-grid observations and returns short-horizon simulation projections and ranked grid-cell hotspots.

## Placement
Copy `predictive_engine.py` into the backend repository at:

`backend/app/simulation/predictive_engine.py`

The module uses only the Python standard library. It is intentionally independent of Gemini Vision, FastAPI, and the existing simulation engine.

## API integration status
The developer's local FastAPI application has already displayed this Swagger route:

`POST /api/predictive/forecast`

The user submitted a synthetic flood request through Swagger and received a forecast JSON response containing 5-, 10-, and 15-minute forecast grids and ranked hotspots. The API route is currently integrated in the local project; the receiving lead should compare their repository's `backend/app/api/routes/simulations.py` and `backend/app/main.py` against the working local versions rather than replacing those files blindly.

The API route imports `GridObservation` and `forecast_risk` from:

`app.simulation.predictive_engine`

## Request contract example
See `sample_forecast_request.json` for a minimal example. Each observation contains:
- `time_minutes`: numeric timestamp on one consistent relative-minute clock
- `risk`: rectangular 2D grid with finite values in [0, 1]

The scenario must be `cyclone`, `earthquake`, or `flood`. At least two observations are required. Forecast horizons are positive minutes.

## Output
The engine returns:
- scenario and model identifier
- forecast type disclaimer
- observation count and time range
- forecast grids keyed by requested horizon
- ranked hotspots at the maximum horizon
- observed cumulative exposure and recent deterioration/acceleration indicators
- numerical-method metadata and coefficient notice

Hotspot `x`/`y` values are grid indices, not latitude/longitude coordinates.

## Verification recorded during development
- Combined predictive-engine unit-test suite: **31 tests passed**.
- Swagger smoke test: `POST /api/predictive/forecast` returned a forecast JSON response for a synthetic 3×3 flood-risk grid at 5, 10, and 15 minutes.

The individual test source files are not included in this handoff archive; they remain in the developer's local backend project. The 31-test result is the result reported from that local project.

## Important limitations
- This is a reaction-diffusion-inspired simulation projection, not a validated real-world disaster prediction.
- Scenario coefficients are provisional defaults, not calibrated physical constants.
- Risk grids must be derived from valid observations. Do not invent measurements or timestamps.
- Grid indices must be spatially registered before they can be presented as geographical locations.
- Do not use the output alone for real-world emergency dispatch. Calibration, ground-truth validation, uncertainty handling, and operational safety checks are still required.
- This package does not implement Gemini-to-grid conversion, geographical coordinate mapping, drone assignment, or frontend visualization. Those are integration tasks for the receiving team.
