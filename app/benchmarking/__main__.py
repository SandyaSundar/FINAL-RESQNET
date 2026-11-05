from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from .experiment_config import MODES, SCENARIOS, BenchmarkConfig
from .benchmark_runner import BenchmarkRunner
from .report_generator import write_reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RESQNET canonical coordination benchmarks.")
    parser.add_argument("--scenario", action="append", choices=SCENARIOS)
    parser.add_argument("--mode", action="append", choices=MODES)
    parser.add_argument("--max-ticks", type=int, default=500)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--failure-repetitions", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-failure-experiments", action="store_true")
    parser.add_argument("--failure-tick", type=int, default=20)
    parser.add_argument("--queen-failure-tick", type=int, default=30)
    parser.add_argument("--controller-recovery-tick", type=int, default=40)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = BenchmarkConfig(
        scenario_ids=tuple(args.scenario or SCENARIOS),
        coordination_modes=tuple(args.mode or MODES),
        max_ticks=args.max_ticks,
        repetitions=args.repetitions,
        failure_repetitions=args.failure_repetitions,
        seed=args.seed,
        include_failure_experiments=not args.no_failure_experiments,
        failure_tick=args.failure_tick,
        queen_failure_tick=args.queen_failure_tick,
        controller_recovery_tick=args.controller_recovery_tick,
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or (
        Path(__file__).resolve().parents[2]
        / "benchmark_results"
        / f"run_{timestamp}"
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite benchmark output: {output_dir}")
    runner = BenchmarkRunner(
        config,
        progress=lambda message: print(message, flush=True),
    )
    results = runner.run()
    paths = write_reports(results, output_dir)
    print(f"Completed {len(results['baseline_runs'])} baseline runs and "
          f"{len(results['failure_runs'])} failure runs.")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
