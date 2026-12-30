from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

def write_reports(results: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite benchmark output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "results.json"
    baseline_runs_path = output_dir / "baseline_runs.csv"
    baseline_comparison_path = output_dir / "baseline_comparison.csv"
    failure_runs_path = output_dir / "failure_runs.csv"
    failure_comparison_path = output_dir / "failure_comparison.csv"
    report_path = output_dir / "report.md"

    json_path.write_text(
        json.dumps(results, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    _write_csv(baseline_runs_path, results["baseline_comparison"]["runs"])
    _write_csv(
        baseline_comparison_path,
        results["baseline_comparison"]["by_scenario_mode"]
        + [
            {"scope": "overall", **row}
            for row in results["baseline_comparison"]["overall_by_mode"]
        ],
    )
    _write_csv(failure_runs_path, results["failure_comparison"]["runs"])
    _write_csv(
        failure_comparison_path,
        results["failure_comparison"]["by_scenario_experiment_mode"],
    )
    report_path.write_text(_render_markdown(results), encoding="utf-8")
    return {
        "json": json_path,
        "baseline_runs_csv": baseline_runs_path,
        "baseline_comparison_csv": baseline_comparison_path,
        "failure_runs_csv": failure_runs_path,
        "failure_comparison_csv": failure_comparison_path,
        "markdown": report_path,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _render_markdown(results: dict[str, Any]) -> str:
    config = results["benchmark_config"]
    lines = [
        "# RESQNET Cross-Mode Benchmark",
        "",
        "## Experiment configuration",
        "",
        f"- Scenarios: {', '.join(config['scenario_ids'])}",
        f"- Modes: {', '.join(config['coordination_modes'])}",
        f"- Maximum ticks: {config['max_ticks']}",
        f"- Repetitions per case: {config['repetitions']}",
        f"- Failure repetitions per case: {config['failure_repetitions']}",
        f"- Base seed: {config['seed']}",
        f"- Baseline runs: {len(results['baseline_runs'])}",
        f"- Failure-injection runs: {len(results['failure_runs'])}",
        (
            f"- Result normalization: {results['postprocessing']['note']}"
            if results.get("postprocessing")
            else ""
        ),
        "",
        "Each run constructs a fresh mapped scenario, engine, and coordinator. "
        "All modes use identical source scenario data, initial drones, operational base, "
        "battery defaults, and searchable-cell denominator within each scenario.",
        "Hybrid baseline runs keep the controller connected, so the Hybrid coordinator remains in its centralized operating state; "
        "Queen election is exercised only in the separate controller-loss experiments.",
        "",
        "## Baseline comparison by scenario",
        "",
        "| Scenario | Mode | Runs | Status | Coverage % | Completion ticks* | Completed tasks | Hex distance | Energy Wh | Mean battery % | Deterministic repeats |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in results["baseline_comparison"]["by_scenario_mode"]:
        lines.append(
            "| {scenario} | {mode} | {runs} | {status} | {coverage} | {completion} | "
            "{tasks} | {distance} | {energy} | {battery} | {deterministic} |".format(
                scenario=row["scenario"],
                mode=row["mode"],
                runs=row["runs"],
                status=_mode_value(row, "completion_status_counts"),
                coverage=_fmt(row["mean_coverage_percentage"]),
                completion=_fmt(row["mean_completion_ticks"]),
                tasks=_fmt(row["mean_completed_tasks"]),
                distance=_fmt(row["mean_total_distance_travelled_hex"]),
                energy=_fmt(row["mean_total_estimated_energy_consumed_wh"]),
                battery=_fmt(row["mean_average_remaining_battery_percentage"]),
                deterministic="yes" if row["deterministic_repetitions"] else "no",
            )
        )
    lines.extend([
        "",
        "*Completion ticks include completed runs only; `N/A` means the metric was not reached or is unavailable.",
        "",
        "## Overall best by metric",
        "",
        "| Metric | Direction | Result | Mode values |",
        "|---|---|---|---|",
    ])
    for metric, result in results["baseline_comparison"]["best_overall"].items():
        if result.get("status") == "unavailable":
            outcome = "unavailable"
        elif result.get("winner"):
            outcome = result["winner"]
        elif result.get("tied_modes"):
            outcome = "tie: " + ", ".join(result["tied_modes"])
        else:
            outcome = "inconclusive"
        values = ", ".join(
            f"{mode}={_fmt(value)}"
            for mode, value in sorted(result.get("values", {}).items())
        )
        lines.append(
            f"| {metric} | {result.get('direction', 'N/A')} | {outcome} | {values} |"
        )
    lines.extend([
        "",
        "Overall values are equal-weight averages of scenario/run measurements. "
        "No single mode is declared universally best; compare scenario-specific results and trade-offs.",
        "",
        "## Failure resilience",
        "",
    ])
    if results["failure_comparison"]["runs"]:
        lines.extend([
            "| Scenario | Failure experiment | Mode | Runs | Coverage before % | Coverage after recovery % | Recovery ticks | Tasks preserved | Reassignments | Available drones | Run / mission status |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for row in results["failure_comparison"]["by_scenario_experiment_mode"]:
            lines.append(
                "| {scenario} | {failure_type} | {mode} | {runs} | {before} | "
                "{after} | {duration} | {preserved} | {reassigned} | "
                "{available} | {status} |".format(
                    scenario=row["scenario"],
                    failure_type=row["failure_type"],
                    mode=row["mode"],
                    runs=row["runs"],
                    before=_fmt(row["mean_coverage_before_failure_percentage"]),
                    after=_fmt(row["mean_coverage_after_recovery_percentage"]),
                    duration=_fmt(row["mean_recovery_duration_ticks"]),
                    preserved=_fmt(row["mean_completed_tasks_preserved"]),
                    reassigned=_fmt(row["mean_task_reassignments_after_failure"]),
                    available=_fmt(row["mean_available_drones_at_end"]),
                    status=_mode_value(row, "experiment_status_counts"),
                )
            )
    else:
        lines.append("Failure-injection experiments were disabled.")
    lines.extend([
        "",
        "Controller-loss, Queen election/succession, and controller reconciliation are Hybrid-specific. "
        "Centralized and Decentralized have no equivalent controller-disconnect operation in the canonical coordinator API; "
        "their controller-loss results are not inferred. Drone unavailability uses each coordinator's `recover()` operation.",
        "",
        "## Metric definitions and limitations",
        "",
        "- Coverage uses the canonical searchable-cell denominator; blocked/restricted cells are excluded by the engine.",
        "- Completion and coverage thresholds are measured in simulation ticks, not wall-clock time.",
        "- Distance is canonical hex movement distance, not metres.",
        "- Energy uses the engine's recorded battery consumption; no energy is extrapolated from distance.",
        "- Queen election, succession, and fallback metrics are not applicable outside Hybrid and are null in mode comparisons.",
        "- Communication and failure behavior are deterministic in-process simulation events, not physical radio performance or real distributed consensus.",
        "- Repetitions with identical metrics are deterministic reruns, not statistically independent samples.",
        "- Missing completion/threshold/recovery measurements remain null.",
        "- Controller-only and Queen-failure experiments do not attribute an unrelated worker drone as the failed target.",
        "",
        "## Architecture-specific comparison notes",
        "",
        "| Scenario | Hybrid controller-connected Queen elections | Queen successions | Controller recoveries |",
        "|---|---:|---:|---:|",
    ])
    for row in results["baseline_comparison"]["by_scenario_mode"]:
        if row["mode"] == "hybrid":
            lines.append(
                f"| {row['scenario']} | {_fmt(row['mean_queen_elections'])} | "
                f"{_fmt(row['mean_queen_succession_count'])} | "
                f"{_fmt(row['mean_successful_controller_recoveries'])} |"
            )
    lines.append("")
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _mode_value(row: dict[str, Any], key: str) -> str:
    if key == "completion_status_counts":
        counts = row.get(key, {})
        return ", ".join(f"{status}: {count}" for status, count in counts.items()) or "N/A"
    if key == "mission_completion_status_counts":
        counts = row.get(key, {})
        return ", ".join(f"{status}: {count}" for status, count in counts.items()) or "N/A"
    if key == "experiment_status_counts":
        counts = row.get(key, {})
        experiment_status = ", ".join(
            f"{status}: {count}" for status, count in counts.items()
        ) or "N/A"
        mission_status = _mode_value(row, "mission_completion_status_counts")
        return f"{experiment_status} / {mission_status}"
    return _fmt(row.get(key))