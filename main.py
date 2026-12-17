"""Simulate all scheduling policies on one random workload and print the results.

    python main.py
    python main.py --processes 60 --seed 7 --load 0.85 --quantum 8
"""

from __future__ import annotations

import argparse

from src.data_generator import DataGenerator
from src.experiment import compare, results_table
from src.scheduler import to_processes


def run_all_schedulers(num_processes: int = 80, seed: int | None = 0, load: float | None = None,
                       quantum: float = 10.0, alpha: float = 0.5, context_switch: float = 0.0):
    processes = to_processes(DataGenerator(seed).generate(num_processes, load=load))
    return results_table(compare(processes, quantum=quantum, alpha=alpha, context_switch=context_switch))


def main() -> None:
    p = argparse.ArgumentParser(description="Compare CPU scheduling policies on one workload.")
    p.add_argument("--processes", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--load", type=float, help="steady arrivals at this CPU load, e.g. 0.85 (default: a backlog)")
    p.add_argument("--quantum", type=float, default=10.0, help="Round Robin time slice in ms")
    p.add_argument("--alpha", type=float, default=0.5, help="weight of the last burst in the exponential average")
    p.add_argument("--context-switch", type=float, default=0.0, help="cost of one switch in ms")
    a = p.parse_args()
    try:
        table = run_all_schedulers(a.processes, a.seed, a.load, a.quantum, a.alpha, a.context_switch)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"Error: {e}") from None
    print(f"{a.processes} processes, seed {a.seed}. Times in ms, lower is better.\n")
    print(table.round(1).to_string(index=False))
    print("\nOne workload can be lucky. For the average of 30, run: python -m src.experiment")


if __name__ == "__main__":
    main()
