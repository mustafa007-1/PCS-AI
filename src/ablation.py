"""Why does the most accurate predictor not give the shortest waiting time?

This test gives SJF the *true* kind of each process (I/O-bound or CPU-bound) and
changes only how ties inside one kind are broken:

* longest in the queue first: processes of one kind take turns, so all finish late
* same process first: a process that was served stays ahead and finishes early

    python -m src.ablation
"""

from __future__ import annotations

import json

import numpy as np

from src.data_generator import DataGenerator
from src.experiment import RESULTS, SCENARIOS
from src.lstm_model import LSTMPredictor
from src.predictors import ExponentialAverage, RunningMean
from src.scheduler import SJFScheduler, evaluate_results, run, to_processes

KIND_LIMIT = 22.0  # ms; between the two mean bursts of 10 and 38


class TakeTurns(SJFScheduler):
    name = "True kind, take turns"

    def key(self, p):
        return float(np.mean(p.bursts) > KIND_LIMIT)


class SameFirst(TakeTurns):
    name = "True kind, same process first"

    def pick(self):
        best = min(self.ready, key=lambda p: (self.key(p), p.pid))
        self.ready.remove(best)
        return best


def main(workloads: int = 30, processes: int = 80) -> dict:
    lstm = LSTMPredictor.load()
    policies = {"Exponential average": (SJFScheduler, ExponentialAverage(0.5, lstm.mean)),
                "LSTM": (SJFScheduler, lstm), "Running mean": (SJFScheduler, RunningMean(lstm.mean)),
                TakeTurns.name: (TakeTurns, None), SameFirst.name: (SameFirst, None)}
    out: dict = {}
    for scenario, load in SCENARIOS.items():
        waits = {name: [] for name in policies}
        for i in range(workloads):
            jobs = to_processes(DataGenerator(1000 + i).generate(processes, load=load))
            for name, (cls, predictor) in policies.items():
                waits[name].append(evaluate_results(run(cls, jobs, predictor=predictor))["Avg Waiting Time"])
        base = np.array(waits["Exponential average"])
        out[scenario] = {k: round(float(100 * (np.array(v) / base - 1).mean()), 1) for k, v in waits.items()}
        print(f"\n{scenario}: average waiting time against the exponential average")
        for name, change in out[scenario].items():
            print(f"  {name:32s} {change:+6.1f}%")
    return out


if __name__ == "__main__":
    result = main()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "ablation.json").write_text(json.dumps(result, indent=2) + "\n")
