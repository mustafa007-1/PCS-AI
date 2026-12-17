"""Synthetic workload: processes that alternate CPU bursts with I/O waits.

Two kinds of process are mixed, as on a real machine: I/O-bound ones with short
bursts and CPU-bound ones with long bursts. The parameters were measured from the
dataset this project ships with (data/process_traces.json), so new workloads
follow the same distributions as the data the LSTM is trained on.

    python -m src.data_generator            # rewrites nothing, prints a summary
    python -m src.data_generator --save data/my_traces.json --processes 600
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "process_traces.json"
COLUMNS = ["process_id", "arrival_time", "bursts", "io_waits"]

# Gamma(shape, scale) CPU bursts in ms. Means: 10 ms and 38 ms.
BURSTS = {"io": (2.5, 4.0), "cpu": (6.5, 5.83)}
IO_BOUND_SHARE = 0.56
IO_PROBABILITY = 0.62  # chance that a burst is followed by an I/O wait
IO_MEAN = 8.0
MIN_BURSTS, MAX_BURSTS = 4, 11


class DataGenerator:
    """Creates process workloads. The same seed always gives the same workload."""

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def generate(self, num_processes: int = 600, arrival_mean: float = 10.0,
                 load: float | None = None) -> pd.DataFrame:
        """Return one row per process.

        By default arrival times are Exponential(arrival_mean), as in the original
        dataset: everything arrives almost at once and the CPU works through a
        backlog. With `load` (for example 0.8) processes arrive one after another,
        spaced so that the CPU is busy about that share of the time.
        """
        if num_processes < 1:
            raise ValueError("num_processes must be at least 1")
        if load is not None and not 0 < load:
            raise ValueError("load must be greater than 0")
        rng, rows = self.rng, []
        for _ in range(num_processes):
            kind = "io" if rng.random() < IO_BOUND_SHARE else "cpu"
            n = int(rng.integers(MIN_BURSTS, MAX_BURSTS + 1))
            bursts = np.maximum(1, rng.gamma(*BURSTS[kind], size=n).round()).astype(int)
            waits = np.where(rng.random(n) < IO_PROBABILITY,
                             rng.exponential(IO_MEAN, n).round(), 0).astype(int)
            waits[-1] = 0  # a process ends with its last CPU burst
            rows.append([bursts.tolist(), waits.tolist()])
        if load is None:
            arrivals = rng.exponential(arrival_mean, num_processes)
        else:
            mean_work = np.mean([sum(b) for b, _ in rows])
            arrivals = np.cumsum(rng.exponential(mean_work / load, num_processes))
        return pd.DataFrame(
            [[i, round(float(a), 2), b, w] for i, (a, (b, w)) in enumerate(zip(arrivals, rows))],
            columns=COLUMNS)

    @staticmethod
    def save_dataset(df: pd.DataFrame, path: str | Path = DATASET) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [dict(zip(COLUMNS, r)) for r in df[COLUMNS].itertuples(index=False)]
        path.write_text("[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]\n", encoding="utf-8")
        return path


def load_dataset(path: str | Path = DATASET) -> pd.DataFrame:
    """Read and check a dataset saved by `save_dataset`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No dataset at {path}.")
    df = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing: {', '.join(sorted(missing))}")
    for r in df.itertuples():
        if not r.bursts or min(r.bursts) <= 0 or len(r.bursts) != len(r.io_waits) or min(r.io_waits) < 0:
            raise ValueError(f"Process {r.process_id} has invalid bursts or I/O waits.")
    return df[COLUMNS]


def main() -> None:
    p = argparse.ArgumentParser(description="Generate a synthetic process workload.")
    p.add_argument("--processes", type=int, default=600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", help="write the workload to this JSON file")
    a = p.parse_args()
    df = DataGenerator(a.seed).generate(a.processes)
    bursts = np.concatenate(df.bursts.values)
    print(f"{len(df)} processes, {len(bursts)} bursts, mean {bursts.mean():.1f} ms, "
          f"range {bursts.min()}-{bursts.max()} ms")
    if a.save:
        print("Saved to", DataGenerator.save_dataset(df, a.save))


if __name__ == "__main__":
    main()
