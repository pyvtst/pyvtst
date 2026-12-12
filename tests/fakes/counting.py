"""An engine wrapper that counts calculations by derivative level."""

from __future__ import annotations

import threading
import time
from collections import Counter

from pyvtst import Molecule
from pyvtst.ports import Derivatives, Engine, EngineResult, LevelOfTheory


class CallCounter(Engine):
    """Wraps another engine and counts its :meth:`compute` calls in
    :attr:`calls`, under the ``derivatives`` of each call (``"energy"``,
    ``"gradient"`` or ``"hessian"``). ``energy``, ``gradient`` and ``hessian``
    are the inherited wrappers, so each counts under its own level.
    """

    def __init__(self, inner: Engine) -> None:
        self.inner = inner
        self.calls: Counter[str] = Counter()

    @property
    def level(self) -> LevelOfTheory:
        return self.inner.level

    def compute(self, mol: Molecule, *, derivatives: Derivatives) -> EngineResult:
        self.calls[derivatives] += 1
        return self.inner.compute(mol, derivatives=derivatives)


class SlowCounter(CallCounter):
    """A :class:`CallCounter` whose calls take time and can fail or meet.

    Args:
        inner: The engine that does the work.
        delay: Seconds that each call waits before it returns.
        fail_first: The number of first calls that raise ``RuntimeError``
            after the delay.
        meet: If given, each call waits at this barrier before it computes, so
            a test can prove that calls run at the same time.
    """

    def __init__(
        self,
        inner: Engine,
        *,
        delay: float = 0.2,
        fail_first: int = 0,
        meet: threading.Barrier | None = None,
    ) -> None:
        super().__init__(inner)
        self.delay = delay
        self.fail_first = fail_first
        self.meet = meet
        self._lock = threading.Lock()
        self._started = 0

    def compute(self, mol: Molecule, *, derivatives: Derivatives) -> EngineResult:
        with self._lock:
            self._started += 1
            number = self._started
            self.calls[derivatives] += 1
        if self.meet is not None:
            self.meet.wait(timeout=10)
        time.sleep(self.delay)
        if number <= self.fail_first:
            raise RuntimeError(f"call {number} failed")
        return self.inner.compute(mol, derivatives=derivatives)


class GaugeEngine(CallCounter):
    """A :class:`CallCounter` that records the calls in progress.

    Attributes:
        sequence: ``(derivatives, number of atoms)`` of each call, in the
            order that the calls started.
        most: The largest number of calls in progress at one time.
        delay: Seconds that each call takes.
    """

    def __init__(self, inner: Engine, *, delay: float = 0.05) -> None:
        super().__init__(inner)
        self.delay = delay
        self.sequence: list[tuple[str, int]] = []
        self.most = 0
        self._now = 0
        self._lock = threading.Lock()

    def compute(self, mol: Molecule, *, derivatives: Derivatives) -> EngineResult:
        with self._lock:
            self.calls[derivatives] += 1
            self.sequence.append((derivatives, mol.n_atoms))
            self._now += 1
            self.most = max(self.most, self._now)
        try:
            time.sleep(self.delay)
            return self.inner.compute(mol, derivatives=derivatives)
        finally:
            with self._lock:
                self._now -= 1
