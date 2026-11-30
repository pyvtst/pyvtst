"""Analytic LEPS potential for H + H2, a fast stand-in for a quantum engine.

London-Eyring-Polanyi-Sato surface with Sato parameter k. Each H-H pair has a
singlet Morse curve E1 and an anti-Morse triplet curve E3:

    E1 = D (exp(-2b(r - r0)) - 2 exp(-b(r - r0)))
    E3 = (D/2) (exp(-2b(r - r0)) + 2 exp(-b(r - r0)))
    Q = (E1 (1 + k) + E3 (1 - k)) / 2,   J = (E1 (1 + k) - E3 (1 - k)) / 2
    E = (Q_AB + Q_BC + Q_AC - sqrt(((J_AB - J_BC)^2 + (J_BC - J_AC)^2
         + (J_AC - J_AB)^2) / 2)) / (1 + k)

Parameters: D = 4.7466 eV, b = 1.9420 1/Å, r0 = 0.7416 Å are a Morse fit to
H2 (they agree with De, re and ωe = 4401 cm⁻¹ of ground-state H2 to 0.1%),
and k = 0.18 is the Sato parameter (S. Sato, J. Chem. Phys. 23, 592 (1955)).
The surface has a collinear, symmetric saddle at r = 1.73 bohr, 5.3 kcal/mol
above H + H2. It is a model for tests, not an accurate H3 surface.
"""

from __future__ import annotations

import itertools

import numpy as np
import numpy.typing as npt
import scipy.optimize

from pyvtst import Molecule
from pyvtst.core.finite_difference import fd_hessian
from pyvtst.core.units import ANGSTROM_TO_BOHR, EV_TO_HARTREE
from pyvtst.ports import (
    Derivatives,
    Engine,
    EngineResult,
    LevelOfTheory,
    check_derivatives,
)

FloatArray = npt.NDArray[np.float64]

D = 4.7466 * EV_TO_HARTREE  # hartree
BETA = 1.9420 / ANGSTROM_TO_BOHR  # 1/bohr
R0 = 0.7416 * ANGSTROM_TO_BOHR  # bohr
K = 0.18


def _pair(r: float, k: float = K) -> tuple[float, float, float, float]:
    """Return Q, J and their derivatives dQ/dr, dJ/dr for one pair."""
    a = np.exp(-BETA * (r - R0))
    e1 = D * (a * a - 2.0 * a)
    e3 = 0.5 * D * (a * a + 2.0 * a)
    de1 = -2.0 * BETA * D * a * (a - 1.0)
    de3 = -BETA * D * a * (a + 1.0)
    q = 0.5 * (e1 * (1 + k) + e3 * (1 - k))
    j = 0.5 * (e1 * (1 + k) - e3 * (1 - k))
    dq = 0.5 * (de1 * (1 + k) + de3 * (1 - k))
    dj = 0.5 * (de1 * (1 + k) - de3 * (1 - k))
    return q, j, dq, dj


class LEPSEngine(Engine):
    """LEPS H + H2 surface for 1, 2 or 3 hydrogen atoms in any 3D geometry.

    One atom has energy 0 and two atoms follow the Morse curve. Charge and
    multiplicity are ignored. The gradient is analytic; the Hessian is the
    finite difference of the gradient with a 1e-4 bohr step.

    Args:
        k: Sato parameter. Another value gives another surface, for example a
            second level of theory in dual-level tests.
        offset: Energy in hartree added for each atom. It moves every energy
            by ``offset * n_atoms`` and does not change the gradient, so
            barriers and reaction energies stay the same.

    Both settings are part of :attr:`level`; ``offset`` only when it is not 0,
    so the default level is the same as before the settings existed.
    """

    def __init__(self, k: float = K, offset: float = 0.0) -> None:
        self._k = float(k)
        self._offset = float(offset)
        options: list[tuple[str, float]] = [("k", self._k)]
        if self._offset != 0.0:
            options.append(("offset", self._offset))
        self._level = LevelOfTheory("leps", "none", tuple(options))

    @property
    def level(self) -> LevelOfTheory:
        return self._level

    def compute(self, mol: Molecule, *, derivatives: Derivatives) -> EngineResult:
        energy, gradient = self._energy_gradient(mol)
        if check_derivatives(derivatives) == "energy":
            return EngineResult(energy)
        if derivatives == "gradient":
            return EngineResult(energy, gradient)
        full = fd_hessian(
            lambda x: self._energy_gradient(mol.replace(coords=x))[1],
            mol.coords,
            1e-4,
        )
        return EngineResult(energy, gradient, full)

    def _energy_gradient(self, mol: Molecule) -> tuple[float, FloatArray]:
        energy, grad = self._surface(mol)
        return energy + self._offset * mol.n_atoms, grad

    def _surface(self, mol: Molecule) -> tuple[float, FloatArray]:
        k = self._k
        if any(s != "H" for s in mol.symbols):
            raise ValueError(f"LEPSEngine: only H atoms, got {mol.symbols}")
        if mol.n_atoms > 3:
            raise ValueError(f"LEPSEngine: at most 3 atoms, got {mol.n_atoms}")
        x = mol.coords
        grad = np.zeros_like(x)
        if mol.n_atoms == 1:
            return 0.0, grad

        pairs = list(itertools.combinations(range(mol.n_atoms), 2))
        units = []
        terms = []
        for p1, p2 in pairs:
            d = x[p1] - x[p2]
            r = float(np.linalg.norm(d))
            units.append(d / r)  # dr/dx_i; dr/dx_j is its negative
            terms.append(_pair(r, k))

        if mol.n_atoms == 2:
            # Q + J = E1 (1 + k), the singlet Morse curve.
            q0, j0, dq0, dj0 = terms[0]
            grad[0] = (dq0 + dj0) / (1 + k) * units[0]
            grad[1] = -grad[0]
            return (q0 + j0) / (1 + k), grad

        q = np.array([t[0] for t in terms])
        j = np.array([t[1] for t in terms])
        dq = np.array([t[2] for t in terms])
        dj = np.array([t[3] for t in terms])
        w = 0.5 * ((j[0] - j[1]) ** 2 + (j[1] - j[2]) ** 2 + (j[2] - j[0]) ** 2)
        root = np.sqrt(w)
        energy = (q.sum() - root) / (1 + k)
        # dW/dJ_p = 2 J_p - (sum of the other two J). When all J are equal
        # (equilateral, or all atoms far apart) the root has a cusp; take the
        # symmetric choice of a zero contribution there instead of 0/0.
        dw_dj = 3.0 * j - j.sum()
        droot = 0.5 * dw_dj * dj / root if root > 0 else np.zeros(3)
        de_dr = (dq - droot) / (1 + k)
        for (p1, p2), g, u in zip(pairs, de_dr, units, strict=True):
            grad[p1] += g * u
            grad[p2] -= g * u
        return float(energy), grad


def collinear_h3(r1: float, r2: float, masses: npt.ArrayLike | None = None) -> Molecule:
    """Collinear H-H-H along x with distances r1 (atoms 0-1) and r2 (1-2), bohr."""
    coords = [[-r1, 0.0, 0.0], [0.0, 0.0, 0.0], [r2, 0.0, 0.0]]
    return Molecule(
        ["H", "H", "H"], coords, mult=2, masses=masses, name="H3", units="bohr"
    )


def saddle_distance() -> float:
    """H-H distance (bohr) of the symmetric collinear saddle point."""
    engine = LEPSEngine()
    # Along the symmetric stretch the saddle is a minimum: dE/dr2 changes sign.
    return float(
        scipy.optimize.brentq(
            lambda r: engine.gradient(collinear_h3(r, r))[2, 0], 1.5, 2.0, xtol=1e-14
        )
    )
