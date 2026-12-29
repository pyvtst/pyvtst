"""H + HD on the LEPS surface: two channels from the same reactants.

The H atom attacks the H end of HD (transition state H-H-D, products H2 + D)
or the D end (transition state H-D-H, products HD + H). The engine sees only
H atoms, so both transition states have the same geometry; only the masses
differ, and with them the frequencies.
"""

from __future__ import annotations

import numpy as np

from pyvtst import Molecule, Reaction
from pyvtst.ports import Engine, OptimizationResult, Store
from pyvtst.stores import MemoryStore
from tests.fakes.leps import R0, saddle_distance

M_H = 1.00782503207
M_D = 2.01410177812


class ExactOptimizer:
    """Returns the exact LEPS saddle point and H2 minimum without optimizing.

    With ``shift``, a minimum moves by that many bohr along its bond, so a
    test can give two channels different reactant minima.
    """

    def __init__(self, shift: float = 0.0) -> None:
        self.shift = shift
        self.r = saddle_distance()

    def key(self) -> str:
        return f"exact-{self.shift}"

    def minimize(self, mol: Molecule, engine: Engine) -> OptimizationResult:
        out = mol.replace(coords=[[0.0, 0.0, 0.0], [R0 + self.shift, 0.0, 0.0]])
        return OptimizationResult(out, engine.energy(out), 0)

    def saddle(self, mol: Molecule, engine: Engine) -> OptimizationResult:
        # Keep the atom order of the guess, and put the atoms at -r, 0 and r in
        # the order of their x coordinates.
        rank = np.argsort(np.argsort(mol.coords[:, 0]))
        x = (rank - 1.0) * self.r
        coords = np.column_stack([x, np.zeros(3), np.zeros(3)])
        out = mol.replace(coords=coords)
        return OptimizationResult(out, engine.energy(out), 0)


def h_atom(mass: float = M_H, name: str = "H") -> Molecule:
    return Molecule(["H"], [[0.0, 0.0, 0.0]], mult=2, masses=[mass], name=name)


def diatomic(masses: tuple[float, float], name: str, sigma: int = 1) -> Molecule:
    return Molecule(
        ["H", "H"],
        [[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]],
        masses=list(masses),
        symmetry_number=sigma,
        name=name,
        units="bohr",
    )


def hd() -> Molecule:
    return diatomic((M_H, M_D), "HD")


def ts(end: str, optical_isomers: int = 1) -> Molecule:
    """The transition-state guess for an attack at the ``end`` ("h" or "d").

    The atoms are in the order of the channel's reactants and products, so the
    path is oriented. For the H end: the attacking H, then the H and the D of
    HD (H in the middle). For the D end: the H and the D of HD, then the
    attacking H (D in the middle).
    """
    if end == "h":
        x, masses, name = [-1.6, 0.0, 1.9], [M_H, M_H, M_D], "H-H-D"
    else:
        x, masses, name = [1.9, 0.0, -1.6], [M_H, M_D, M_H], "H-D-H"
    return Molecule(
        ["H", "H", "H"],
        [[xi, 0.0, 0.0] for xi in x],
        mult=2,
        masses=masses,
        optical_isomers=optical_isomers,
        name=name,
        units="bohr",
    )


def channel(
    end: str,
    engine: Engine,
    store: Store | None = None,
    optimizer: ExactOptimizer | None = None,
    reactants: tuple[Molecule, ...] | None = None,
    guess: Molecule | None = None,
    **kwargs: object,
) -> Reaction:
    """The H + HD reaction of the attack at ``end``, with products.

    The reactants are H + HD for the H end and HD + H for the D end, so that
    each transition state has the atom order of its reactants and products.
    """
    if end == "h":
        default = [h_atom(), hd()]
        products = [diatomic((M_H, M_H), "H2", sigma=2), h_atom(M_D, "D")]
    else:
        default = [hd(), h_atom()]
        products = [h_atom(), diatomic((M_D, M_H), "DH")]
    return Reaction(
        list(reactants) if reactants is not None else default,
        guess if guess is not None else ts(end),
        engine,
        products=products,
        optimizer=optimizer if optimizer is not None else ExactOptimizer(),
        store=store if store is not None else MemoryStore(),
        **kwargs,  # type: ignore[arg-type]
    )
