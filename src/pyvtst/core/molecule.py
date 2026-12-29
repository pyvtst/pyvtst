"""The immutable molecular structure type used by every pyvtst computation."""

from __future__ import annotations

import dataclasses
import operator
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, SupportsIndex

import numpy as np
import numpy.typing as npt

from pyvtst.core.electronic import Levels, check_levels
from pyvtst.core.elements import canonical_symbol, element
from pyvtst.core.units import BOHR_TO_ANGSTROM, CM1_TO_HARTREE

LengthUnit = Literal["angstrom", "bohr"]

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, eq=False, init=False)
class Molecule:
    """A molecular structure in atomic units.

    Attributes:
        symbols: Canonical element symbols, one per atom.
        coords: Cartesian coordinates in bohr, read-only array of shape (N, 3).
        charge: Total charge.
        mult: Spin multiplicity, 2S + 1.
        masses: Atomic masses in amu, read-only array of shape (N,). Defaults
            to the most abundant isotope of each element.
        symmetry_number: Rotational symmetry number.
        optical_isomers: 2 for a chiral species, which has a mirror image that
            no rotation gives, and 1 otherwise. A rate constant gets the factor
            of the transition state over the reactants.
        name: Optional label.
        electronic_levels: (degeneracy, energy in cm⁻¹) pairs, sorted by
            energy, relative to the electronic energy of an engine, or ``None``
            for one level with the spin multiplicity at energy 0. The frequency
            scale factor does not apply to them.

    The constructor reads ``coords`` in ångström by default; pass
    ``units="bohr"`` for bohr input. It always stores bohr. Instances are
    immutable and compare by value; use :meth:`replace` to get a modified copy.
    They are deliberately unhashable. Readers and writers for XYZ files, ASE
    and SMILES live in :mod:`pyvtst.io`.
    """

    # The constructor accepts array-like input and normalizes it, so it is
    # written by hand; the fields below are the stored, validated types.
    symbols: tuple[str, ...]
    coords: FloatArray
    charge: int
    mult: int
    masses: FloatArray
    symmetry_number: int
    optical_isomers: int
    name: str
    electronic_levels: Levels | None

    def __init__(
        self,
        symbols: Iterable[str],
        coords: npt.ArrayLike,
        charge: SupportsIndex = 0,
        mult: SupportsIndex = 1,
        masses: npt.ArrayLike | None = None,
        symmetry_number: SupportsIndex = 1,
        name: str = "",
        *,
        units: LengthUnit = "angstrom",
        optical_isomers: SupportsIndex = 1,
        electronic_levels: Iterable[Sequence[Any]] | None = None,
    ) -> None:
        syms = _symbols(symbols)
        xyz = _coords(coords, len(syms), units)
        m = _masses(masses, syms)
        q = operator.index(charge)
        spin = operator.index(mult)
        sigma = operator.index(symmetry_number)
        mirror = operator.index(optical_isomers)
        _check_spin(syms, q, spin)
        if sigma < 1:
            raise ValueError(f"symmetry_number: must be >= 1, got {sigma}")
        if mirror not in (1, 2):
            raise ValueError(f"optical_isomers: must be 1 or 2, got {mirror}")
        levels = None if electronic_levels is None else check_levels(electronic_levels)

        xyz.flags.writeable = False
        m.flags.writeable = False
        object.__setattr__(self, "symbols", syms)
        object.__setattr__(self, "coords", xyz)
        object.__setattr__(self, "masses", m)
        object.__setattr__(self, "charge", q)
        object.__setattr__(self, "mult", spin)
        object.__setattr__(self, "symmetry_number", sigma)
        object.__setattr__(self, "optical_isomers", mirror)
        object.__setattr__(self, "name", str(name))
        object.__setattr__(self, "electronic_levels", levels)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Molecule):
            return NotImplemented
        return (
            self.symbols == other.symbols
            and np.array_equal(self.coords, other.coords)
            and self.charge == other.charge
            and self.mult == other.mult
            and np.array_equal(self.masses, other.masses)
            and self.symmetry_number == other.symmetry_number
            and self.optical_isomers == other.optical_isomers
            and self.name == other.name
            and self.electronic_levels == other.electronic_levels
        )

    __hash__ = None  # type: ignore[assignment]

    def replace(self, *, units: LengthUnit | None = None, **changes: Any) -> Molecule:
        """Return a validated copy with the given fields replaced.

        A field that is not replaced keeps its stored value. Replacement
        ``coords`` are in bohr, the unit of :attr:`coords`, unless ``units``
        is ``"angstrom"``. ``units`` without ``coords`` raises ``ValueError``.
        If ``symbols`` change and ``masses`` is not given, the new molecule gets
        default masses for its new elements rather than the old masses.

        Use this method, not :func:`dataclasses.replace`, which would read the
        stored bohr coordinates in the constructor's default unit.
        """
        if units is not None and "coords" not in changes:
            raise ValueError("units: only valid together with new coords")
        values: dict[str, Any] = {
            f.name: getattr(self, f.name) for f in dataclasses.fields(self)
        }
        values.update(changes)
        if "symbols" in changes and "masses" not in changes:
            symbols = tuple(changes["symbols"])
            values["symbols"] = symbols
            if tuple(canonical_symbol(s) for s in symbols) != self.symbols:
                values["masses"] = None
        return Molecule(**values, units="bohr" if units is None else units)

    def __replace__(self, **changes: Any) -> Molecule:
        return self.replace(**changes)

    @property
    def effective_levels(self) -> Levels:
        """The electronic levels in use: the given ones, or (mult, 0)."""
        if self.electronic_levels is None:
            return ((self.mult, 0.0),)
        return self.electronic_levels

    @property
    def ground_level(self) -> float:
        """Energy of the lowest electronic level, in hartree."""
        return self.effective_levels[0][1] * CM1_TO_HARTREE

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    @property
    def atomic_numbers(self) -> tuple[int, ...]:
        return tuple(element(s).atomic_number for s in self.symbols)

    @property
    def total_mass(self) -> float:
        """Total mass in amu."""
        return float(np.sum(self.masses))

    @property
    def coords_angstrom(self) -> FloatArray:
        """Coordinates in ångström, as a new array."""
        return self.coords * BOHR_TO_ANGSTROM


def _symbols(symbols: Iterable[str]) -> tuple[str, ...]:
    syms = tuple(canonical_symbol(s) for s in symbols)
    if not syms:
        raise ValueError("symbols: a molecule needs at least one atom")
    for s in syms:
        element(s)  # raises ValueError for unknown elements
    return syms


def _coords(coords: npt.ArrayLike, n_atoms: int, units: str) -> FloatArray:
    if units not in ("angstrom", "bohr"):
        raise ValueError(f"units: expected 'angstrom' or 'bohr', got {units!r}")
    try:
        xyz = np.array(coords, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"coords: not a numeric array ({exc})") from None
    if xyz.shape != (n_atoms, 3):
        raise ValueError(
            f"coords: expected shape ({n_atoms}, 3) for {n_atoms} atoms, "
            f"got {xyz.shape}"
        )
    if not np.all(np.isfinite(xyz)):
        raise ValueError("coords: all coordinates must be finite")
    if units == "angstrom":
        xyz = xyz / BOHR_TO_ANGSTROM
    return xyz


def _masses(masses: npt.ArrayLike | None, symbols: tuple[str, ...]) -> FloatArray:
    if masses is None:
        return np.array([element(s).mass for s in symbols], dtype=np.float64)
    try:
        m = np.array(masses, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"masses: not a numeric array ({exc})") from None
    if m.shape != (len(symbols),):
        raise ValueError(f"masses: expected {len(symbols)} values, got shape {m.shape}")
    if not np.all(np.isfinite(m) & (m > 0)):
        raise ValueError("masses: all masses must be finite and positive")
    return m


def _check_spin(symbols: tuple[str, ...], charge: int, mult: int) -> None:
    """Multiplicity must be >= 1 and match the electron count's parity."""
    if mult < 1:
        raise ValueError(f"mult: multiplicity must be >= 1, got {mult}")
    n_electrons = sum(element(s).atomic_number for s in symbols) - charge
    n_unpaired = mult - 1
    if n_unpaired > n_electrons or n_unpaired % 2 != n_electrons % 2:
        raise ValueError(
            f"mult: multiplicity {mult} is inconsistent with "
            f"{n_electrons} electrons (charge {charge})"
        )
