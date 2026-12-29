"""Electronic levels of atoms and molecules.

A level is a (degeneracy, energy) pair with the energy in cm⁻¹. The levels of a
:class:`~pyvtst.core.molecule.Molecule` are relative to the electronic energy
that an engine gives for it, so a negative energy is a level that spin-orbit
coupling lowers.
"""

from __future__ import annotations

import math
import numbers
import operator
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

Levels = tuple[tuple[int, float], ...]


def check_levels(levels: Iterable[Sequence[Any]]) -> Levels:
    """Return ``levels`` as a tuple of pairs, sorted by energy, then degeneracy.

    Raises:
        ValueError: The sequence is empty, an entry is not a pair, a degeneracy
            is not an integer of at least 1, or an energy is not a finite
            number.
    """
    if isinstance(levels, str):
        hint = (
            f"; use pyvtst.ELECTRONIC_LEVELS[{levels!r}]"
            if levels in ELECTRONIC_LEVELS
            else ""
        )
        raise ValueError(
            "electronic_levels: expected (degeneracy, energy) pairs, "
            f"got {levels!r}{hint}"
        )
    try:
        entries = list(levels)
    except TypeError:
        raise ValueError(
            f"electronic_levels: expected (degeneracy, energy) pairs, got {levels!r}"
        ) from None
    if not entries:
        raise ValueError("electronic_levels: at least one level is necessary")
    checked = [_check_level(entry) for entry in entries]
    return tuple(sorted(checked, key=lambda level: (level[1], level[0])))


def _check_level(entry: Any) -> tuple[int, float]:
    try:
        degeneracy, energy = entry
    except (TypeError, ValueError):
        raise ValueError(
            f"electronic_levels: expected a (degeneracy, energy) pair, got {entry!r}"
        ) from None
    try:
        count = None if isinstance(degeneracy, bool) else operator.index(degeneracy)
    except TypeError:
        count = None
    if count is None or count < 1:
        raise ValueError(
            "electronic_levels: a degeneracy must be an integer >= 1, "
            f"got {degeneracy!r}"
        )
    try:
        real = isinstance(energy, numbers.Real) and not isinstance(energy, bool)
        value = float(energy) if real else math.nan
    except OverflowError:  # an integer too large for a float
        value = math.inf
    if not math.isfinite(value):
        raise ValueError(
            f"electronic_levels: an energy must be a finite number, got {energy!r}"
        )
    return count, value


def center_levels(levels: Iterable[Sequence[Any]]) -> Levels:
    """Levels from a table, shifted to the energy zero of an engine.

    Tables give the lowest fine-structure level of a term the energy 0. An
    energy without spin-orbit coupling lies at the degeneracy-weighted mean of
    the term, so this function subtracts that mean. Use it only for engine
    energies without spin-orbit coupling.

    Args:
        levels: (degeneracy, energy in cm⁻¹) pairs of all the fine-structure
            levels of one term, with any energy zero.

    Returns:
        The levels for ``Molecule(..., electronic_levels=...)``, sorted by
        energy.

    Raises:
        ValueError: A level is invalid, or there are fewer than two levels.
    """
    checked = check_levels(levels)
    if len(checked) < 2:
        raise ValueError(
            "electronic_levels: at least two levels are necessary, "
            "because one level has no splitting"
        )
    mean = math.fsum(g * e for g, e in checked) / sum(g for g, _ in checked)
    return tuple((g, e - mean) for g, e in checked)


# The values as their sources list them, in cm⁻¹ from the lowest level. Atoms:
# NIST Atomic Spectra Database 5.12. Radicals: NIST Chemistry WebBook,
# "Constants of diatomic molecules" (Huber and Herzberg).
PUBLISHED_LEVELS: Mapping[str, Levels] = MappingProxyType(
    {
        "F": ((4, 0.0), (2, 404.141)),
        "Cl": ((4, 0.0), (2, 882.3515)),
        "Br": ((4, 0.0), (2, 3685.24)),
        "I": ((4, 0.0), (2, 7602.9762)),
        "O": ((5, 0.0), (3, 158.265), (1, 226.977)),
        "S": ((5, 0.0), (3, 396.05648), (1, 573.59573)),
        "C": ((1, 0.0), (3, 16.4167130), (5, 43.4134567)),
        "Si": ((1, 0.0), (3, 77.115), (5, 223.157)),
        "B": ((2, 0.0), (4, 15.287)),
        "Al": ((2, 0.0), (4, 112.061)),
        "OH": ((2, 0.0), (2, 139.21)),
        "SH": ((2, 0.0), (2, 376.96)),
        "NO": ((2, 0.0), (2, 119.82)),
        "CH": ((2, 0.0), (2, 27.95)),
        "ClO": ((2, 0.0), (2, 318.0)),
    }
)

ELECTRONIC_LEVELS: Mapping[str, Levels] = MappingProxyType(
    {name: center_levels(levels) for name, levels in PUBLISHED_LEVELS.items()}
)
