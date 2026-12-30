import math

import pytest

from app.coordination.queen.drone import DroneState as QueenDroneState
from app.simulation.drone_state import (
    CommunicationLink,
    DroneRole,
    DroneState,
    DroneStatus,
    FleetConfiguration,
)


def _battery_record(**overrides):
    record = {
        "id": "D1",
        "battery_pct": 80.0,
        "soc": 0.8,
        "capacity_wh": 300.0,
        "health": 0.9,
        "temperature_c": 0.0,
        "effective_capacity_wh": 226.8,
        "available_energy_wh": 136.08,
    }
    record.update(overrides)
    return record


def test_valid_initial_state_and_queen_conversion():
    drone = DroneState(
        drone_id="D1",
        battery_percentage=80.0,
        soc=0.8,
        position=(12, 16),
        home_position=(12, 34),
        communication_link=CommunicationLink.MESH,
        role=DroneRole.QUEEN,
        pending_workload=2,
        queen_leadership_epoch=3,
        reverse_sweep=True,
    )
    assert drone.is_queen
    assert drone.available
    converted = drone.to_queen_state()
    assert isinstance(converted, QueenDroneState)
    assert converted.drone_id == "D1"
    assert converted.battery_percentage == 80.0
    assert converted.pending_workload == 2
    assert converted.is_queen
    assert drone.reverse_sweep


def test_queen_conversion_uses_non_launchpad_coordination_point():
    drone = DroneState(
        drone_id="D1",
        position=(12, 16),
        battery_percentage=80.0,
        soc=0.8,
        communication_link=CommunicationLink.MESH,
    )
    converted = drone.to_queen_state((13, 16))
    assert converted.distance_to_coordination_point == 1
    assert converted.operational
    assert converted.flight_controller_healthy
    assert converted.can_communicate


@pytest.mark.parametrize(
    "field,value",
    [
        ("battery_percentage", -1.0),
        ("battery_percentage", 101.0),
        ("battery_percentage", math.nan),
        ("soc", -0.1),
        ("soc", 1.1),
        ("effective_capacity_wh", -1.0),
        ("available_energy_wh", math.inf),
    ],
)
def test_invalid_battery_values_are_rejected(field, value):
    values = {"battery_percentage": 80.0, "soc": 0.8}
    values[field] = value
    with pytest.raises(ValueError):
        DroneState(drone_id="D1", **values)


def test_invalid_coordinates_and_role_state_are_rejected():
    with pytest.raises(ValueError):
        DroneState(drone_id="D1", position=(25, 0))
    with pytest.raises(ValueError):
        DroneState(drone_id="D1", role=DroneRole.QUEEN, status=DroneStatus.FAILED)
    with pytest.raises(ValueError):
        DroneState(drone_id="D1", status="unknown")
    with pytest.raises(ValueError):
        DroneState(drone_id="D1", reverse_sweep="yes")


@pytest.mark.parametrize(
    "field,value",
    [
        ("pending_workload", -1),
        ("pending_workload", 1.5),
        ("last_heartbeat", -1),
        ("last_heartbeat", 1.5),
        ("queen_leadership_epoch", -1),
        ("queen_leadership_epoch", 1.5),
    ],
)
def test_invalid_workload_heartbeat_and_epoch_are_rejected(field, value):
    with pytest.raises(ValueError):
        DroneState(drone_id="D1", **{field: value})


def test_battery_record_adapter_preserves_exported_telemetry():
    drone = DroneState.from_battery_record(
        _battery_record(),
        position=(12, 16),
        role=DroneRole.QUEEN,
        communication_link=CommunicationLink.MESH,
        reverse_sweep=True,
    )
    assert drone.drone_id == "D1"
    assert drone.battery_percentage == 80.0
    assert drone.soc == 0.8
    assert drone.nominal_capacity_wh == 300.0
    assert drone.battery_health == 0.9
    assert drone.temperature_c == 0.0
    assert drone.effective_capacity_wh == 226.8
    assert drone.available_energy_wh == 136.08
    assert drone.reverse_sweep


@pytest.mark.parametrize(
    "record",
    [
        {"id": "D1"},
        _battery_record(soc=math.nan),
        _battery_record(battery_pct=101.0),
        _battery_record(health=-0.1),
        _battery_record(capacity_wh=-1.0),
        _battery_record(available_energy_wh=math.inf),
        _battery_record(temperature_c="cold"),
    ],
)
def test_invalid_battery_records_are_rejected(record):
    with pytest.raises(ValueError):
        DroneState.from_battery_record(record)


def test_communication_and_role_values_are_explicit():
    reserve = DroneState(
        drone_id="D7",
        role=DroneRole.RESERVE,
        status=DroneStatus.IDLE,
        communication_link=CommunicationLink.NONE,
    )
    assert reserve.role is DroneRole.RESERVE
    assert not reserve.available
    assert reserve.reverse_sweep is False


def test_fleet_configuration_preserves_frontend_reference():
    fleet = FleetConfiguration()
    assert (fleet.drone_count, fleet.search_zone_count, fleet.reserve_drone_count) == (7, 6, 1)
