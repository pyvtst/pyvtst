"""An engine wrapper that counts calculations by derivative level."""

from __future__ import annotations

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
