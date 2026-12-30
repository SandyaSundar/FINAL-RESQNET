from typing import Sequence
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.simulation.predictive_engine import GridObservation, forecast_risk

router = APIRouter()


class ObservationInput(BaseModel):
    time_minutes: float = Field(..., description="Timestamp in minutes")
    risk: list[list[float]] = Field(..., description="2D normalized risk grid in [0, 1]")


class ForecastRequest(BaseModel):
    scenario: str = Field(..., description="Disaster scenario: cyclone, earthquake, or flood")
    observations: list[ObservationInput] = Field(..., min_length=2, description="At least two observations")
    horizons_minutes: list[int] = Field(default=[5, 10, 15], description="Forecast horizons in minutes")
    time_step_minutes: float = Field(default=1.0, gt=0, description="Numerical integration step")


@router.post("/forecast")
def post_forecast(request: ForecastRequest):
    try:
        obs = [
            GridObservation(
                time_minutes=item.time_minutes,
                risk=item.risk,
            )
            for item in request.observations
        ]
        return forecast_risk(
            scenario=request.scenario,
            observations=obs,
            horizons_minutes=request.horizons_minutes,
            time_step_minutes=request.time_step_minutes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Forecast error: {exc}") from exc

