"""The engine port: energies, gradients and Hessians in atomic units."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from pyvtst.core.level import LevelOfTheory
from pyvtst.core.molecule import Molecule

FloatArray = npt.NDArray[np.float64]

Derivatives = Literal["energy", "gradient", "hessian"]
"""The highest derivative a calculation must give. Each level includes the
lower ones: ``"gradient"`` gives the energy too, ``"hessian"`` all three."""

DERIVATIVES: tuple[Derivatives, ...] = ("energy", "gradient", "hessian")

__all__ = [
    "DERIVATIVES",
    "Derivatives",
    "Engine",
    "EngineResult",
    "LevelOfTheory",
    "check_derivatives",
]


def check_derivatives(value: object) -> Derivatives:
    """Return ``value`` as a derivative level.

    Raises:
        ValueError: ``value`` is not ``"energy"``, ``"gradient"`` or
            ``"hessian"``.
    """
    for level in DERIVATIVES:
        if value == level:
            return level
    raise ValueError(
        f"derivatives: expected 'energy', 'gradient' or 'hessian', got {value!r}"
    )


@dataclass(frozen=True)
class EngineResult:
    """Energy, and the gradient and Hessian when computed, of one molecule.

    Attributes:
        energy: Total electronic energy in hartree.
        gradient: Cartesian gradient dE/dx in hartree/bohr, shape (N, 3), or
            ``None`` when the calculation gave none.
        hessian: Cartesian Hessian in hartree/bohr², not mass-weighted, shape
            (3N, 3N), or ``None``. Row and column index ``3*i + k`` is atom
            ``i``, component ``k``.
    """

    energy: float
    gradient: FloatArray | None = None
    hessian: FloatArray | None = None

    def require(self, part: Literal["gradient", "hessian"]) -> FloatArray:
        """Return the gradient or the Hessian.

        Raises:
            ValueError: The result has no such part, so the engine did not
                give what was asked for.
        """
        value = self.gradient if part == "gradient" else self.hessian
        if value is None:
            raise ValueError(f"{part}: the engine returned no {part}")
        return value


@runtime_checkable
class Engine(Protocol):
    """A quantum-chemistry engine.

    :meth:`compute` is the only method that calculates. One call runs one
    calculation that gives everything up to ``derivatives``: for an external
    program, one single-point, gradient or frequency job. :meth:`energy`,
    :meth:`gradient` and :meth:`hessian` are wrappers over it, and a class
    that subclasses ``Engine`` inherits them.

    Every method uses the molecule's charge and multiplicity, leaves the
    molecule unchanged and returns arrays the caller may modify.
    """

    @property
    def level(self) -> LevelOfTheory:
        """The level of theory every result is computed at."""
        ...

    def compute(self, mol: Molecule, *, derivatives: Derivatives) -> EngineResult:
        """Everything up to ``derivatives`` from one calculation.

        The result holds every part that ``derivatives`` asks for, and may
        hold more when the calculation gives it anyway (a frequency job also
        gives the gradient). Any other ``derivatives`` raises ``ValueError``
        (see :func:`check_derivatives`).
        """
        ...

    def energy(self, mol: Molecule) -> float:
        """Total electronic energy in hartree, without a gradient calculation."""
        return self.compute(mol, derivatives="energy").energy

    def gradient(self, mol: Molecule) -> FloatArray:
        """Cartesian gradient dE/dx in hartree/bohr, shape (N, 3)."""
        return self.compute(mol, derivatives="gradient").require("gradient")

    def hessian(self, mol: Molecule) -> FloatArray:
        """Cartesian Hessian in hartree/bohr², not mass-weighted, shape (3N, 3N).

        Row and column index ``3*i + k`` is atom ``i``, component ``k``.
        """
        return self.compute(mol, derivatives="hessian").require("hessian")
