"""Event-driven CPU scheduling on one core, built on SimPy.

A process repeats: wait in the ready queue, run a CPU burst, do I/O. Each policy
below only decides who runs next (and, for Round Robin, for how long). Everything
else is shared, so all policies are measured in exactly the same way.
"""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

import pandas as pd
import simpy

from src.predictors import ExponentialAverage, Predictor


@dataclass
class Process:
    pid: int
    arrival_time: float
    bursts: list[int]
    io_waits: list[int]
    # Filled in by the simulation:
    index: int = 0                   # burst that runs next
    remaining: float = 0.0           # CPU time left in that burst
    ready_since: float = 0.0
    waiting_time: float = 0.0
    start_time: float | None = None
    finish_time: float | None = None
    history: list[int] = field(default_factory=list)  # finished bursts

    def __post_init__(self):
        self.bursts, self.io_waits = list(self.bursts), list(self.io_waits)
        if not self.bursts or min(self.bursts) <= 0:
            raise ValueError(f"Process {self.pid}: every burst must be longer than 0.")
        if len(self.bursts) != len(self.io_waits) or min(self.io_waits) < 0:
            raise ValueError(f"Process {self.pid}: one I/O wait of 0 or more is needed per burst.")
        if self.arrival_time < 0:
            raise ValueError(f"Process {self.pid}: the arrival time cannot be negative.")

    @property
    def turnaround_time(self) -> float:
        return self.finish_time - self.arrival_time

    @property
    def response_time(self) -> float:
        return self.start_time - self.arrival_time


class Scheduler:
    """First come, first served. The other policies change `pick` or `time_slice`."""

    name = "FCFS"

    def __init__(self, env: simpy.Environment, context_switch: float = 0.0):
        self.env, self.context_switch = env, context_switch
        self.ready: deque[Process] = deque()
        self.completed: list[Process] = []
        self.timeline: list[tuple[int, float, float]] = []  # (pid, start, end)
        self.switches = 0
        self._wake = env.event()

    # Policy -----------------------------------------------------------------
    def pick(self) -> Process:
        return self.ready.popleft()

    def time_slice(self, p: Process) -> float:
        return p.remaining

    # Mechanics --------------------------------------------------------------
    def _enqueue(self, p: Process) -> None:
        p.ready_since = self.env.now
        self.ready.append(p)
        if not self._wake.triggered:
            self._wake.succeed()

    def _arrive(self, p: Process, delay: float):
        yield self.env.timeout(delay)
        self._enqueue(p)

    def simulate(self, processes: Iterable[Process]):
        """SimPy process. It works on copies, so a workload can be reused."""
        todo = [copy.deepcopy(p) for p in processes]
        for p in todo:
            p.remaining = p.bursts[0]
            self.env.process(self._arrive(p, p.arrival_time))
        last = None
        while len(self.completed) < len(todo):
            if not self.ready:
                self._wake = self.env.event()
                yield self._wake
            yield self.env.timeout(0)  # let everything that happens right now join the queue
            p = self.pick()
            if last is not None and last is not p:
                self.switches += 1
                if self.context_switch:
                    yield self.env.timeout(self.context_switch)
            last, now = p, self.env.now
            p.waiting_time += now - p.ready_since
            if p.start_time is None:
                p.start_time = now
            run = self.time_slice(p)
            yield self.env.timeout(run)
            self.timeline.append((p.pid, now, self.env.now))
            p.remaining -= run
            if p.remaining > 1e-9:      # quantum used up: back of the queue
                yield self.env.timeout(0)  # processes arriving at this instant go first
                self._enqueue(p)
                continue
            p.history.append(p.bursts[p.index])
            io = p.io_waits[p.index]
            p.index += 1
            if p.index == len(p.bursts):
                p.finish_time = self.env.now
                self.completed.append(p)
            else:
                p.remaining = p.bursts[p.index]
                if io:
                    self.env.process(self._arrive(p, io))
                else:  # ready at once, so it must take part in the next decision
                    self._enqueue(p)


class RoundRobinScheduler(Scheduler):
    name = "Round Robin"

    def __init__(self, env, quantum: float = 10.0, context_switch: float = 0.0):
        super().__init__(env, context_switch)
        if quantum <= 0:
            raise ValueError("quantum must be greater than 0")
        self.quantum = quantum

    def time_slice(self, p):
        return min(self.quantum, p.remaining)


class SJFScheduler(Scheduler):
    """Non-preemptive SJF. It sorts by a prediction and never sees the real burst."""

    name = "SJF (exponential average)"

    def __init__(self, env, predictor: Predictor | None = None, name: str | None = None,
                 context_switch: float = 0.0):
        super().__init__(env, context_switch)
        self.predictor = predictor or ExponentialAverage()
        self.name = name or self.name

    def key(self, p: Process) -> float:
        return self.predictor.predict(p.history)

    def pick(self):
        best = min(self.ready, key=lambda p: (self.key(p), p.ready_since, p.pid))
        self.ready.remove(best)
        return best


class PredictiveSJFScheduler(SJFScheduler):
    """SJF that uses the trained LSTM."""

    name = "SJF (LSTM)"

    def __init__(self, env, predictor: Predictor | None = None, context_switch: float = 0.0):
        if predictor is None:
            from src.lstm_model import LSTMPredictor
            predictor = LSTMPredictor.load()
        super().__init__(env, predictor, context_switch=context_switch)


class OracleSJFScheduler(SJFScheduler):
    """SJF that is told the true next burst. Impossible in practice: the best case."""

    name = "SJF (oracle)"

    def key(self, p):
        return p.remaining


def to_processes(df: pd.DataFrame) -> list[Process]:
    return [Process(int(r.process_id), float(r.arrival_time), r.bursts, r.io_waits)
            for r in df.itertuples()]


def run(scheduler_class, processes, **options) -> Scheduler:
    """Simulate one policy from start to finish and return the finished scheduler."""
    env = simpy.Environment()
    scheduler = scheduler_class(env, **options)
    env.process(scheduler.simulate(processes))
    env.run()
    return scheduler


def evaluate_results(scheduler: Scheduler) -> dict:
    """Average the measurements of every completed process."""
    done = scheduler.completed
    if not done:
        raise ValueError("No process has completed.")
    n = len(done)
    start = min(p.arrival_time for p in done)
    span = max(p.finish_time for p in done) - start
    busy = sum(end - begin for _, begin, end in scheduler.timeline)
    return {
        "Algorithm": scheduler.name,
        "Avg Waiting Time": sum(p.waiting_time for p in done) / n,
        "Avg Turnaround Time": sum(p.turnaround_time for p in done) / n,
        "Avg Response Time": sum(p.response_time for p in done) / n,
        "Longest Wait": max(p.waiting_time for p in done),
        "CPU Utilisation %": 100 * busy / span,
        "Context Switches": scheduler.switches,
    }
