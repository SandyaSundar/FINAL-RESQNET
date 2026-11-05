from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.algorithms.priority_prediction import (
    analyze_image,
    predict_priority_zones,
    discover_images,
)
from app.simulation.hex_engine import HexSimulationEngine
from app.simulation.loader import ScenarioLoader
from app.simulation.dataset_mapping import map_scenario_to_canonical
from app.coordination.centralized.coordinator import CentralizedCoordinator


@pytest.fixture
def api_client() -> TestClient:
    return TestClient(app)


def test_discover_images() -> None:
    for scenario in ("earthquake", "cyclone", "flood"):
        images = discover_images(scenario)
        assert len(images) == 18
        names = {p.name for p in images}
        for d in range(1, 7):
            for t in range(1, 4):
                assert f"D{d}_T{t}.png" in names


def test_analyze_image_offline_fallback() -> None:
    result = analyze_image("earthquake", "D1_T1.png")
    assert result["scenario"] == "earthquake"
    assert result["filename"] == "D1_T1.png"
    assert result["drone_id"] == "D1"
    assert result["timeframe"] == "T1"
    assert 1 <= result["priority_level"] <= 5
    assert isinstance(result["visible_hazards"], list)
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["analysis_source"] in {"gemini", "cache_fallback"}


def test_predict_priority_zones_all_scenarios() -> None:
    for scenario in ("earthquake", "cyclone", "flood"):
        pred = predict_priority_zones(scenario, "T1")
        assert pred["scenario"] == scenario
        assert pred["timeframe"] == "T1"
        assert len(pred["drone_observations"]) == 6
        assert len(pred["zone_predictions"]) == 16
        assert len(pred["priority_zones"]) > 0
        assert len(pred["task_priority_updates"]) > 0

        # Verify priority zones are sorted descending by simulated_risk_score
        risk_scores = [
            pred["zone_predictions"][zid]["simulated_risk_score"]
            for zid in pred["priority_zones"]
        ]
        assert risk_scores == sorted(risk_scores, reverse=True)


def test_predict_priority_zones_timeframe_progression() -> None:
    t1 = predict_priority_zones("earthquake", "T1")
    t2 = predict_priority_zones("earthquake", "T2")
    t3 = predict_priority_zones("earthquake", "T3")

    assert t1["timeframe"] == "T1"
    assert t2["timeframe"] == "T2"
    assert t3["timeframe"] == "T3"
    assert len(t1["zone_predictions"]) == 16
    assert len(t2["zone_predictions"]) == 16
    assert len(t3["zone_predictions"]) == 16


def test_hex_simulation_engine_priority_prediction_integration() -> None:
    scenario = map_scenario_to_canonical(ScenarioLoader().load_all()[0])
    engine = HexSimulationEngine(scenario)

    state = engine.get_state()
    assert "priority_prediction" in state
    assert "predicted_priority_zones" in state
    assert len(state["predicted_priority_zones"]) > 0
    assert engine._current_timeframe == "T1"

    # Verify task priority reflects predicted priority
    for task in state["tasks"].values():
        assert "priority" in task
        assert 0 <= task["priority"] <= 5

    # Check state events record the prediction
    event_types = [e["type"] for e in state["events"]]
    assert "priority_zones_predicted" in event_types

    # Advance to 120s (60 ticks) -> should transition to T2
    engine.advance(60)
    assert engine._current_timeframe == "T2"

    # Advance to 240s (another 60 ticks) -> should transition to T3
    engine.advance(60)
    assert engine._current_timeframe == "T3"


def test_centralized_coordinator_prioritizes_predicted_high_priority_tasks() -> None:
    scenario = map_scenario_to_canonical(ScenarioLoader().load_all()[0])
    engine = HexSimulationEngine(scenario)
    coordinator = CentralizedCoordinator(engine)
    coordinator.allocate()

    state = engine.get_state()
    assigned = [t for t in state["tasks"].values() if t["assigned_to"] is not None]
    unassigned = [t for t in state["tasks"].values() if t["assigned_to"] is None]

    assert len(assigned) > 0
    max_assigned_priority = max(t["priority"] for t in assigned)
    assert max_assigned_priority >= 4


def test_api_computer_vision_routes(api_client: TestClient) -> None:
    # 1. Priority zones endpoint
    resp = api_client.get("/api/computer-vision/priority-zones/earthquake/T1")
    assert resp.status_code == 200
    data = resp.json()
    assert data["scenario"] == "earthquake"
    assert data["timeframe"] == "T1"
    assert "priority_zones" in data
    assert "zone_predictions" in data

    # 2. List images endpoint
    resp = api_client.get("/api/computer-vision/images/earthquake/T1")
    assert resp.status_code == 200
    images = resp.json()
    assert images["count"] == 6

    # 3. Get saved results endpoint
    resp = api_client.get("/api/computer-vision/results/earthquake/T1")
    assert resp.status_code == 200
    saved = resp.json()
    assert saved["count"] == 6


def test_predictive_risk_forecast_endpoint(api_client: TestClient) -> None:
    payload = {
        "scenario": "flood",
        "observations": [
            {
                "time_minutes": 0,
                "risk": [
                    [0.1, 0.2, 0.1],
                    [0.2, 0.8, 0.2],
                    [0.1, 0.2, 0.1],
                ],
            },
            {
                "time_minutes": 5,
                "risk": [
                    [0.1, 0.3, 0.1],
                    [0.3, 0.85, 0.3],
                    [0.1, 0.3, 0.1],
                ],
            },
        ],
        "horizons_minutes": [5, 10, 15],
        "time_step_minutes": 1.0,
    }
    resp = api_client.post("/api/predictive/forecast", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["scenario"] == "flood"
    assert "top_hotspots_at_max_horizon" in data
    assert len(data["top_hotspots_at_max_horizon"]) > 0
    assert "forecast_horizons_minutes" in data
    assert "15" in data["forecast_horizons_minutes"]
