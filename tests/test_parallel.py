import threading
import time
from functools import partial
from pathlib import Path

import pytest

from pyvtst import parallel
from pyvtst.parallel import Limiter, SingleFlight, run_group
from pyvtst.ports import JobsPendingError, PendingJob


def pending(name):
    return JobsPendingError([PendingJob("htcondor", name, Path(name))])


class Gauge:
    """Counts the calls in progress and keeps the largest count."""

    def __init__(self):
        self.lock = threading.Lock()
        self.now = 0
        self.most = 0

    def __enter__(self):
        with self.lock:
            self.now += 1
            self.most = max(self.most, self.now)

    def __exit__(self, *exc):
        with self.lock:
            self.now -= 1


def test_results_are_in_task_order():
    def task(i):
        time.sleep(0.05 * (3 - i))
        return i

    tasks = [partial(task, i) for i in range(4)]
    assert run_group(tasks, jobs=4) == [0, 1, 2, 3]


def test_serial_group_runs_in_the_calling_thread():
    names = []
    run_group([lambda: names.append(threading.current_thread())] * 3, jobs=1)
    assert set(names) == {threading.current_thread()}


def test_serial_group_stops_at_the_first_error():
    ran = []

    def fail():
        raise ValueError("x")

    with pytest.raises(ValueError, match="x"):
        run_group([lambda: ran.append(1), fail, lambda: ran.append(2)], jobs=1)
    assert ran == [1]


def test_limit_over_nested_tasks():
    limiter, gauge = Limiter(2), Gauge()

    def leaf():
        with limiter.slot(), gauge:
            time.sleep(0.05)

    def organizer():
        run_group([leaf] * 3, jobs=3, limiter=limiter)

    run_group([organizer] * 3, jobs=3, limiter=limiter)
    assert gauge.most == 2


def test_no_deadlock_with_one_job():
    limiter = Limiter(1)

    def leaf():
        with limiter.slot():
            return 1

    def organizer():
        return sum(run_group([leaf] * 3, jobs=1, limiter=limiter))

    assert run_group([organizer] * 3, jobs=1, limiter=limiter) == [3, 3, 3]


def test_inner_call_takes_no_second_slot():
    limiter = Limiter(1)
    with limiter.slot(), limiter.slot():
        pass


def test_first_error_in_task_order_wins():
    def slow_fail():
        time.sleep(0.2)
        raise ValueError("first")

    def fast_fail():
        raise KeyError("second")

    with pytest.raises(ValueError, match="first"):
        run_group([slow_fail, fast_fail], jobs=2)


def test_tasks_that_have_not_started_are_skipped():
    ran = []

    def fail():
        raise ValueError("x")

    def later():
        ran.append(1)

    with pytest.raises(ValueError, match="x"):
        run_group([fail, later, later, later], jobs=2)
    assert len(ran) < 3


def test_tasks_in_progress_finish():
    done = threading.Event()

    def fail():
        raise ValueError("x")

    def slow():
        time.sleep(0.3)
        done.set()

    with pytest.raises(ValueError, match="x"):
        run_group([slow, fail], jobs=2)
    assert done.is_set()


def test_pending_jobs_are_joined():
    def task(name):
        def run():
            raise pending(name)

        return run

    with pytest.raises(JobsPendingError) as caught:
        run_group([task("1"), lambda: None, task("2")], jobs=3)
    assert [j.identifier for j in caught.value.jobs] == ["1", "2"]


def test_serial_pending_continues_with_the_other_tasks():
    ran = []

    def first():
        raise pending("1")

    with pytest.raises(JobsPendingError) as caught:
        run_group([first, lambda: ran.append(1)], jobs=1)
    assert ran == [1]
    assert len(caught.value.jobs) == 1


@pytest.mark.parametrize("jobs", [1, 3])
def test_other_error_takes_precedence_over_pending(jobs):
    def first():
        raise pending("1")

    def second():
        raise ValueError("real")

    with pytest.raises(ValueError, match="real"):
        run_group([first, second], jobs=jobs)


def test_keyboard_interrupt_in_the_main_thread(monkeypatch):
    limiter = Limiter(1)
    cancelled = []
    monkeypatch.setattr(parallel, "cancel_all", lambda: cancelled.append(1))

    def interrupted(futures):
        raise KeyboardInterrupt

    monkeypatch.setattr(parallel, "_wait", interrupted)
    started = []

    def leaf():
        with limiter.slot():
            started.append(1)
            time.sleep(0.5)

    with pytest.raises(KeyboardInterrupt):
        run_group([leaf, leaf], jobs=2, limiter=limiter)
    assert cancelled == [1]
    time.sleep(1.2)
    # The thread that waited for the slot did not start its call.
    assert len(started) == 1


def test_keyboard_interrupt_from_a_task_reaches_the_caller():
    def task():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_group([task, lambda: None], jobs=2)


def test_single_flight_computes_once():
    flight, store, calls = SingleFlight(), {}, []

    def compute():
        calls.append(1)
        time.sleep(0.2)
        store["k"] = 7
        return 7

    results = run_group(
        [lambda: flight.run("k", lambda: store.get("k"), compute)] * 4, jobs=4
    )
    assert results == [7] * 4
    assert len(calls) == 1


def test_single_flight_failure_is_not_shared():
    flight, store, calls = SingleFlight(), {}, []

    def compute():
        calls.append(1)
        time.sleep(0.1)
        if len(calls) == 1:
            raise ValueError("first call fails")
        store["k"] = 7
        return 7

    tasks = [lambda: flight.run("k", lambda: store.get("k"), compute)] * 3
    results, errors = [], []

    def guarded(task):
        try:
            results.append(task())
        except ValueError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=guarded, args=(t,)) for t in tasks]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(errors) == 1
    assert results == [7, 7]
    assert len(calls) == 2


def test_keyboard_interrupt_without_a_limiter(monkeypatch):
    cancelled = []
    monkeypatch.setattr(parallel, "cancel_all", lambda: cancelled.append(1))

    def interrupted(futures):
        raise KeyboardInterrupt

    monkeypatch.setattr(parallel, "_wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_group([lambda: time.sleep(0.1)] * 2, jobs=2)
    assert cancelled == [1]
