"""Compare every scheduling policy on the same workloads.

One workload can favour a policy by luck, so each policy is run on many random
workloads and compared with the others on exactly the same ones.

    python -m src.experiment            # 30 workloads, writes results/
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable

import pandas as pd

from src.data_generator import ROOT, DataGenerator, load_dataset
from src.lstm_model import LSTMPredictor, prediction_errors, split_processes
from src.predictors import ExponentialAverage, RunningMean
from src.scheduler import (
    OracleSJFScheduler,
    PredictiveSJFScheduler,
    RoundRobinScheduler,
    Scheduler,
    SJFScheduler,
    evaluate_results,
    run,
    to_processes,
)

RESULTS = ROOT / "results"
SCENARIOS = {"backlog": None, "steady": 0.85}  # see DataGenerator.generate
EXP, LSTM, ORACLE = SJFScheduler.name, PredictiveSJFScheduler.name, OracleSJFScheduler.name


def compare(processes, lstm=None, quantum: float = 10.0, alpha: float = 0.5,
            context_switch: float = 0.0) -> dict[str, Scheduler]:
    """Simulate all six policies on one workload. Nothing here is estimated."""
    lstm = lstm or LSTMPredictor.load()
    cs = {"context_switch": context_switch}
    start = lstm.mean  # every predictor begins with the same guess
    runs = [
        run(Scheduler, processes, **cs),
        run(RoundRobinScheduler, processes, quantum=quantum, **cs),
        run(SJFScheduler, processes, predictor=ExponentialAverage(alpha, start), **cs),
        run(SJFScheduler, processes, predictor=RunningMean(start), name="SJF (running mean)", **cs),
        run(PredictiveSJFScheduler, processes, predictor=lstm, **cs),
        run(OracleSJFScheduler, processes, **cs),
    ]
    return {s.name: s for s in runs}


def results_table(runs: dict[str, Scheduler]) -> pd.DataFrame:
    return pd.DataFrame([evaluate_results(s) for s in runs.values()])


def run_experiment(workloads: int = 30, num_processes: int = 80, lstm=None, first_seed: int = 1000,
                   on_workload: Callable[[int, int], None] | None = None, **options) -> pd.DataFrame:
    """One row per scenario, workload and policy."""
    lstm, rows, done = lstm or LSTMPredictor.load(), [], 0
    for scenario, load in SCENARIOS.items():
        for i in range(workloads):
            df = DataGenerator(first_seed + i).generate(num_processes, load=load)
            table = results_table(compare(to_processes(df), lstm, **options))
            rows.append(table.assign(Scenario=scenario, Workload=i))
            done += 1
            if on_workload:
                on_workload(done, workloads * len(SCENARIOS))
    return pd.concat(rows, ignore_index=True)


def paired_change(raw: pd.DataFrame, scenario: str, policy: str, against: str,
                  metric: str = "Avg Waiting Time") -> dict[str, float]:
    """Change of `policy` against another one on the same workloads, with a 95% interval."""
    table = raw[raw.Scenario == scenario].pivot(index="Workload", columns="Algorithm", values=metric)
    change = 100 * (table[policy] / table[against] - 1)
    n = len(change)
    half = 1.96 * change.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
    return {"mean_pct": float(change.mean()), "low": float(change.mean() - half),
            "high": float(change.mean() + half), "better_on": int((change < 0).sum()), "workloads": n}


def main() -> None:
    p = argparse.ArgumentParser(description="Compare the scheduling policies on many workloads.")
    p.add_argument("--workloads", type=int, default=30)
    p.add_argument("--processes", type=int, default=80)
    p.add_argument("--quantum", type=float, default=10.0)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--context-switch", type=float, default=0.0)
    a = p.parse_args()

    lstm = LSTMPredictor.load()
    raw = run_experiment(a.workloads, a.processes, lstm, quantum=a.quantum, alpha=a.alpha,
                         context_switch=a.context_switch)
    summary = raw.drop(columns="Workload").groupby(["Scenario", "Algorithm"], sort=False).mean().round(1)
    print(summary.to_string())
    changes = {s: {f"{LSTM} vs {other}": paired_change(raw, s, LSTM, other)
                   for other in (EXP, "SJF (running mean)", "Round Robin", "FCFS", ORACLE)} for s in SCENARIOS}
    for s, entries in changes.items():
        print(f"\nAverage waiting time, {s} workloads (negative is better):")
        for name, c in entries.items():
            print(f"  {name:45s} {c['mean_pct']:+6.1f}%  [{c['low']:+.1f}, {c['high']:+.1f}]  "
                  f"better on {c['better_on']}/{c['workloads']}")

    test = split_processes(list(load_dataset().bursts))[2]
    errors = {"LSTM": lstm, "Running mean": RunningMean(lstm.mean),
              "Exponential average": ExponentialAverage(a.alpha, lstm.mean)}
    errors = {k: prediction_errors(v, test) for k, v in errors.items()}
    RESULTS.mkdir(exist_ok=True)
    raw.round(4).to_csv(RESULTS / "workloads.csv", index=False)
    summary.to_csv(RESULTS / "summary.csv")
    (RESULTS / "comparison.json").write_text(json.dumps(
        {"settings": vars(a), "prediction_error_ms": errors, "waiting_time_change": changes}, indent=2) + "\n")
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()
