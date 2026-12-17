"""Small workloads whose schedules were worked out by hand."""

import pytest
import simpy

from src.data_generator import DataGenerator
from src.predictors import ExponentialAverage
from src.scheduler import (
    OracleSJFScheduler,
    Process,
    RoundRobinScheduler,
    Scheduler,
    SJFScheduler,
    evaluate_results,
    run,
    to_processes,
)

ALL = [(Scheduler, {}), (RoundRobinScheduler, {"quantum": 7}), (SJFScheduler, {}), (OracleSJFScheduler, {})]


def jobs(*rows):
    """(arrival, burst) -> single-burst processes numbered from 1."""
    return [Process(i, a, [b], [0]) for i, (a, b) in enumerate(rows, 1)]


def test_fcfs_textbook_example():
    s = run(Scheduler, jobs((0, 24), (0, 3), (0, 3)))
    assert s.timeline == [(1, 0, 24), (2, 24, 27), (3, 27, 30)]
    assert evaluate_results(s)["Avg Waiting Time"] == pytest.approx(17)


def test_round_robin_textbook_example():
    s = run(RoundRobinScheduler, jobs((0, 24), (0, 3), (0, 3)), quantum=4)
    assert s.timeline[:4] == [(1, 0, 4), (2, 4, 7), (3, 7, 10), (1, 10, 14)]
    assert evaluate_results(s)["Avg Waiting Time"] == pytest.approx(17 / 3)


def test_oracle_sjf_textbook_example():
    s = run(OracleSJFScheduler, jobs((0, 6), (0, 8), (0, 7), (0, 3)))
    assert [p.pid for p in s.completed] == [4, 1, 3, 2]
    assert evaluate_results(s)["Avg Waiting Time"] == pytest.approx(7)


def test_round_robin_puts_a_new_arrival_before_the_preempted_process():
    s = run(RoundRobinScheduler, jobs((0, 8), (4, 4)), quantum=4)
    assert [pid for pid, _, _ in s.timeline] == [1, 2, 1]


def test_io_runs_in_parallel_with_the_cpu_and_is_not_waiting_time():
    s = run(Scheduler, [Process(1, 0, [5, 5], [10, 0]), Process(2, 0, [4], [0])])
    p1 = next(p for p in s.completed if p.pid == 1)
    assert s.timeline == [(1, 0, 5), (2, 5, 9), (1, 15, 20)]
    assert (p1.waiting_time, p1.turnaround_time) == (0, 20)
    assert evaluate_results(s)["CPU Utilisation %"] == pytest.approx(70)


def test_context_switch_costs_time_only_between_different_processes():
    s = run(Scheduler, [Process(1, 0, [5, 5], [0, 0])], context_switch=2)
    assert (s.switches, s.env.now) == (0, 10)
    s = run(Scheduler, jobs((0, 5), (0, 5)), context_switch=2)
    assert (s.switches, s.env.now) == (1, 12)


@pytest.mark.parametrize("cls,options", ALL)
@pytest.mark.parametrize("load", [None, 0.8])
def test_every_policy_runs_exactly_the_given_work(cls, options, load):
    work = to_processes(DataGenerator(3).generate(40, load=load))
    s = run(cls, work, **options)
    assert sorted(p.pid for p in s.completed) == sorted(p.pid for p in work)
    for p in work:
        done = next(q for q in s.completed if q.pid == p.pid)
        cpu = sum(e - b for pid, b, e in s.timeline if pid == p.pid)
        assert cpu == pytest.approx(sum(p.bursts))
        assert done.history == p.bursts
        assert done.turnaround_time == pytest.approx(sum(p.bursts) + sum(p.io_waits) + done.waiting_time)
    slots = sorted((b, e) for _, b, e in s.timeline)
    assert all(a[1] <= b[0] + 1e-9 for a, b in zip(slots, slots[1:])), "two processes on one CPU"


def test_a_workload_can_be_reused():
    work = to_processes(DataGenerator(1).generate(15))
    first, second = (evaluate_results(run(Scheduler, work)) for _ in range(2))
    assert first == second
    assert all(p.history == [] and p.finish_time is None for p in work)


def test_sjf_never_sees_the_burst_it_is_about_to_run():
    class Spy:
        seen = []

        def predict(self, history):
            self.seen.append(list(history))
            return 1.0

    run(SJFScheduler, [Process(1, 0, [5, 777], [0, 0]), Process(2, 0, [3, 888], [0, 0])], predictor=Spy())
    assert not {777, 888} & {b for h in Spy.seen for b in h}


def test_sjf_prefers_the_process_with_the_shorter_history():
    work = [Process(1, 0, [50, 10], [0, 0]), Process(2, 0, [4, 10], [0, 0])]
    s = run(SJFScheduler, work, predictor=ExponentialAverage(0.5, 20))
    assert [pid for pid, _, _ in s.timeline] == [1, 2, 2, 1]


@pytest.mark.parametrize("bad", [dict(bursts=[]), dict(bursts=[0]), dict(io_waits=[0, 0]),
                                 dict(io_waits=[-1]), dict(arrival_time=-1)])
def test_invalid_processes_are_refused(bad):
    with pytest.raises(ValueError):
        Process(**{"pid": 1, "arrival_time": 0, "bursts": [5], "io_waits": [0], **bad})


def test_a_quantum_of_zero_is_refused():
    with pytest.raises(ValueError):
        RoundRobinScheduler(simpy.Environment(), quantum=0)
