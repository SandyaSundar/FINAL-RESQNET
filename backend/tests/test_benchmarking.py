from __future__ import annotations

import json

import pytest

from app.benchmarking import BenchmarkConfig, BenchmarkRunner
from app.benchmarking.comparison_metrics import aggregate_failure_rows
from app.benchmarking.report_generator import write_reports


def test_baseline_runs_use_shared_metrics_and_fresh_scenario_state() -> None:
    config = BenchmarkConfig(
        scenario_ids=("earthquake",),
        coordination_modes=("centralized", "decentralized", "hybrid"),
        max_ticks=2,
        repetitions=2,
        include_failure_experiments=False,
    )
    results = BenchmarkRunner(config).run()

    assert len(results["baseline_runs"]) == 6
    schemas = [
        tuple((group, tuple(fields)) for group, fields in run["metrics"].items())
        for run in results["baseline_runs"]
    ]
    assert all(schema == schemas[0] for schema in schemas)
    for mode in config.coordination_modes:
        mode_runs = [
            run for run in results["baseline_runs"]
            if run["config"]["coordination_mode"] == mode
        ]
        assert mode_runs[0]["config"]["initial_drone_configuration"] == (
            mode_runs[1]["config"]["initial_drone_configuration"]
        )
        assert mode_runs[0]["metrics"]["mission"]["total_searchable_cells"] == (
            mode_runs[1]["metrics"]["mission"]["total_searchable_cells"]
        )


def test_failure_experiments_record_hybrid_recovery() -> None:
    config = BenchmarkConfig(
        scenario_ids=("earthquake",),
        coordination_modes=("hybrid",),
        max_ticks=4,
        repetitions=1,
        failure_tick=1,
        queen_failure_tick=2,
        controller_recovery_tick=3,
    )
    results = BenchmarkRunner(config).run()
    by_kind = {run["failure_type"]: run for run in results["failure_runs"]}

    assert set(by_kind) == {
        "controller_loss",
        "temporary_controller_interruption",
        "drone_failure",
        "queen_failure_and_controller_recovery",
    }
    temporary = by_kind["temporary_controller_interruption"]["failure_metrics"]
    assert temporary["failure_injected"] is True
    assert temporary["failure_event"]["target_drone_id"] is None
    assert temporary["recovery_tick"] == 3
    queen = by_kind["queen_failure_and_controller_recovery"]["failure_metrics"]
    assert queen["failure_injected"] is True
    assert queen["failure_tick"] == 2
    assert queen["failure_event"]["target_drone_id"] is not None
    assert queen["recovery_tick"] == 3
    assert any(
        "no equivalent controller-disconnect" in item
        for item in results["failure_comparison"]["unsupported_equivalences"]
    )


def test_reports_are_machine_readable_and_refuse_overwrite(tmp_path) -> None:
    results = BenchmarkRunner(
        BenchmarkConfig(
            scenario_ids=("earthquake",),
            coordination_modes=("centralized",),
            max_ticks=1,
            repetitions=1,
            include_failure_experiments=False,
        )
    ).run()
    report_dir = tmp_path / "benchmark"
    outputs = write_reports(results, report_dir)

    saved_results = json.loads(outputs["json"].read_text(encoding="utf-8"))
    assert saved_results["schema_version"] == 1
    assert outputs["baseline_runs_csv"].read_text(encoding="utf-8").startswith(
        "experiment_id,"
    )
    assert "Metric definitions and limitations" in outputs["markdown"].read_text(
        encoding="utf-8"
    )
    with pytest.raises(FileExistsError):
        write_reports(results, report_dir)


def test_failure_aggregation_keeps_experiment_errors_explicit() -> None:
    summary = aggregate_failure_rows([{
        "scenario": "earthquake",
        "failure_type": "drone_failure",
        "mode": "hybrid",
        "experiment_status": "error",
        "mission_completion_status": "running",
        "recovery_duration_ticks": None,
        "coverage_before_failure_percentage": 50.0,
        "coverage_after_recovery_percentage": None,
        "coverage_at_end_percentage": 50.0,
        "completed_tasks_preserved": None,
        "task_reassignments_after_failure": None,
        "available_drones_at_end": 8,
    }])

    assert summary[0]["experiment_status_counts"] == {"error": 1}
    assert summary[0]["mission_completion_status_counts"] == {"running": 1}
    assert summary[0]["mean_recovery_duration_ticks"] is None