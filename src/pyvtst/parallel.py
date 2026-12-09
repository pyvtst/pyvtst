"""Helpers for independent work in threads: a limiter, groups, single flights.

:class:`~pyvtst.Reaction` runs groups of independent calls at the same time.
Only the calls of an engine or an optimizer take a slot of the limiter, so a
task that only waits for its subtasks cannot block them.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import TypeVar

from pyvtst.ports.errors import JobsPendingError, PendingJob
from pyvtst.programs.runners import cancel_all

__all__ = ["Limiter", "SingleFlight", "run_group"]

T = TypeVar("T")

# Seconds between two checks of the waiting main thread. A short wait lets
# KeyboardInterrupt reach it.
POLL_SECONDS = 0.5

# Seconds that an interrupted group waits for its tasks to cancel their jobs.
CANCEL_SECONDS = 15.0


class Limiter:
    """At most ``jobs`` calls hold a slot at one time.

    A thread that holds a slot and asks for another one (an engine call that
    an optimizer makes) gets no second slot: the engine call is part of the
    optimizer call.
    """

    def __init__(self, jobs: int) -> None:
        self.jobs = jobs
        self._slots = threading.BoundedSemaphore(jobs)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._generation = 0

    @contextlib.contextmanager
    def slot(self) -> Iterator[None]:
        """Hold a slot for the body.

        Raises:
            KeyboardInterrupt: :meth:`interrupt` was called while this thread
                waited for the slot.
        """
        if getattr(self._local, "held", False):
            yield
            return
        with self._lock:
            generation = self._generation
        self._slots.acquire()
        with self._lock:
            interrupted = generation != self._generation
        if interrupted:
            self._slots.release()
            raise KeyboardInterrupt
        self._local.held = True
        try:
            yield
        finally:
            self._local.held = False
            self._slots.release()

    def interrupt(self) -> None:
        """Make every thread that waits for a slot now raise KeyboardInterrupt."""
        with self._lock:
            self._generation += 1


class SingleFlight:
    """Run one computation at a time for each key.

    A thread that asks for a key that another thread computes now waits, and
    then looks for the result again. If the first thread failed, the waiting
    thread computes it itself.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running: dict[str, threading.Event] = {}

    def run(
        self, key: str, lookup: Callable[[], T | None], compute: Callable[[], T]
    ) -> T:
        """Return ``lookup()`` if it has a result, else ``compute()``.

        ``lookup`` runs again when this thread becomes the one that computes,
        because another thread may have stored the result before.
        """
        while True:
            found = lookup()
            if found is not None:
                return found
            with self._lock:
                event = self._running.get(key)
                leader = event is None
                if event is None:
                    event = self._running[key] = threading.Event()
            if not leader:
                event.wait()
                continue
            try:
                found = lookup()
                return found if found is not None else compute()
            finally:
                with self._lock:
                    del self._running[key]
                event.set()


def run_group(
    tasks: Sequence[Callable[[], T]],
    *,
    jobs: int,
    limiter: Limiter | None = None,
) -> list[T]:
    """Run independent ``tasks`` and return their results in order.

    With ``jobs`` of 1 the tasks run one after the other in the calling
    thread, and the first error stops the group. With more, the tasks run in
    threads. After an error, tasks that have not started do not start, and
    tasks in progress finish. A task that raises
    :class:`~pyvtst.ports.JobsPendingError` does not stop the others.

    Raises:
        Exception: The error of the first failed task in the order of
            ``tasks``.
        JobsPendingError: No task failed, and some tasks have pending jobs.
            It joins the jobs of all of them.
        KeyboardInterrupt: The jobs of every runner are cancelled first.
    """
    items = list(tasks)
    if jobs <= 1 or len(items) <= 1:
        return _serial(items)
    return _parallel(items, min(jobs, len(items)), limiter)


def _serial(tasks: list[Callable[[], T]]) -> list[T]:
    results: list[T] = []
    pending: list[PendingJob] = []
    for task in tasks:
        try:
            results.append(task())
        except JobsPendingError as exc:
            pending.extend(exc.jobs)
    if pending:
        raise JobsPendingError(pending)
    return results


class _Skipped(Exception):
    """A task did not start, because an earlier task failed."""


def _wait(futures: Sequence[Future[T]]) -> bool:
    """Wait a short time; return ``True`` when every future is done."""
    _, not_done = wait(futures, timeout=POLL_SECONDS)
    return not not_done


def _parallel(
    tasks: list[Callable[[], T]], workers: int, limiter: Limiter | None
) -> list[T]:
    failed = threading.Event()

    def guarded(task: Callable[[], T]) -> T:
        if failed.is_set():
            raise _Skipped
        try:
            return task()
        except JobsPendingError:
            raise
        except BaseException:
            failed.set()
            raise

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pyvtst")
    futures = [pool.submit(guarded, task) for task in tasks]
    try:
        while not _wait(futures):
            pass
    except BaseException:
        failed.set()
        cancel_all()
        if limiter is not None:
            limiter.interrupt()
        pool.shutdown(wait=False, cancel_futures=True)
        # Let the tasks in progress cancel their jobs before the interrupt
        # goes on. A second Ctrl-C stops this wait.
        with contextlib.suppress(KeyboardInterrupt):
            wait(futures, timeout=CANCEL_SECONDS)
        raise
    pool.shutdown()
    return _collected(futures)


def _collected(futures: list[Future[T]]) -> list[T]:
    errors = [None if f.cancelled() else f.exception() for f in futures]
    for error in errors:
        if isinstance(error, KeyboardInterrupt):
            raise error
    for error in errors:
        if error is not None and not isinstance(error, _Skipped | JobsPendingError):
            raise error
    pending = [job for e in errors if isinstance(e, JobsPendingError) for job in e.jobs]
    if pending:
        raise JobsPendingError(pending)
    return [f.result() for f in futures]
