"""An engine that serves results from a store and computes only on a miss."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TypeVar, cast

import numpy as np
import numpy.typing as npt

from pyvtst.core.keys import cache_key, molecule_key
from pyvtst.core.level import LevelOfTheory
from pyvtst.core.molecule import Molecule
from pyvtst.ports.engine import (
    Derivatives,
    Engine,
    EngineResult,
    check_derivatives,
)
from pyvtst.ports.store import Record, Store, Value

FloatArray = npt.NDArray[np.float64]
T = TypeVar("T", bound=Value)

_RANK = {"energy": 0, "gradient": 1, "hessian": 2}


@dataclass
class _Flight:
    """A call of the wrapped engine that is running now."""

    derivatives: Derivatives
    done: threading.Event = field(default_factory=threading.Event)
    result: EngineResult | None = None


class CachedEngine:
    """Wrap an engine so its energies, gradients and Hessians are stored.

    Args:
        engine: The engine that computes results on a miss.
        store: Where results are kept.
        engine_id: Identity of the wrapped engine in cache keys. Defaults to
            its fully qualified class name; pin it to keep a cache valid
            across a class rename.

    A request for ``derivatives`` is a hit when every part up to that level
    is stored: the energy for ``"energy"``, the energy and gradient for
    ``"gradient"``, all three for ``"hessian"``. On a miss the wrapped
    engine's :meth:`~pyvtst.ports.Engine.compute` runs once with the same
    ``derivatives``, and every part it returns is stored: a Hessian run also
    stores the energy and gradient, and an energy-only run stores only the
    energy. :meth:`energy`, :meth:`gradient` and :meth:`hessian` go through
    :meth:`compute`.

    A result is reused when the result kind, the molecule (without masses,
    which Born-Oppenheimer results do not depend on), the level of theory and
    the engine identity all match. Each record also holds the inputs it was
    computed from, and a record whose inputs do not match is recomputed and
    overwritten rather than trusted. Results from the wrapped engine are
    checked before they are stored; a bad one raises ``ValueError``.

    With :class:`pyvtst.Reaction`, pass ``Reaction(store=...)`` instead; it
    wraps the engine itself. ``CachedEngine`` is for scripts that call engines
    or optimizers directly.

    Calls from several threads are safe. A thread that asks for a result that
    another thread is computing now waits for that call, and the wrapped
    engine does not run a second time. If the running call fails, the waiting
    thread calls the wrapped engine itself. Requests for different molecules
    do not wait for each other.
    """

    def __init__(
        self, engine: Engine, store: Store, *, engine_id: str | None = None
    ) -> None:
        self._engine = engine
        self._store = store
        cls = type(engine)
        self.engine_id = engine_id or f"{cls.__module__}.{cls.__qualname__}"
        self._lock = threading.Lock()
        self._flights: dict[str, list[_Flight]] = {}

    @property
    def level(self) -> LevelOfTheory:
        return self._engine.level

    def compute(self, mol: Molecule, *, derivatives: Derivatives) -> EngineResult:
        derivatives = check_derivatives(derivatives)
        stored = self.lookup(mol, derivatives)
        if stored is not None:
            return stored
        key = self._key("energy", mol)
        while True:
            with self._lock:
                flights = self._flights.setdefault(key, [])
                running = next(
                    (f for f in flights if _RANK[f.derivatives] >= _RANK[derivatives]),
                    None,
                )
                if running is None:
                    mine = _Flight(derivatives)
                    flights.append(mine)
            if running is not None:
                running.done.wait()
                if running.result is not None:
                    return _trimmed(running.result, derivatives)
                continue
            return self._lead(key, mine, mol, derivatives)

    def _lead(
        self, key: str, flight: _Flight, mol: Molecule, derivatives: Derivatives
    ) -> EngineResult:
        """Run the wrapped engine for ``flight``, then tell the waiting threads."""
        try:
            # Another thread may have stored the result since the first look.
            result = self.lookup(mol, derivatives)
            if result is None:
                result = self._computed(mol, derivatives)
            flight.result = result
            return result
        finally:
            with self._lock:
                flights = self._flights[key]
                flights.remove(flight)
                if not flights:
                    del self._flights[key]
            flight.done.set()

    def lookup(self, mol: Molecule, derivatives: Derivatives) -> EngineResult | None:
        """The stored result for ``derivatives``, or ``None`` on a miss.

        This makes no engine call.
        """
        derivatives = check_derivatives(derivatives)
        energy = self._stored("energy", mol, _energy)
        gradient = (
            None
            if derivatives == "energy"
            else self._stored("gradient", mol, _gradient)
        )
        full = (
            self._stored("hessian", mol, _hessian) if derivatives == "hessian" else None
        )
        hit = energy is not None and (
            derivatives == "energy"
            or (
                gradient is not None and (derivatives == "gradient" or full is not None)
            )
        )
        if not hit:
            return None
        return EngineResult(cast(float, energy), gradient, full)

    def energy(self, mol: Molecule) -> float:
        return self.compute(mol, derivatives="energy").energy

    def gradient(self, mol: Molecule) -> FloatArray:
        return self.compute(mol, derivatives="gradient").require("gradient")

    def hessian(self, mol: Molecule) -> FloatArray:
        return self.compute(mol, derivatives="hessian").require("hessian")

    def _key(self, kind: str, mol: Molecule) -> str:
        level = self._engine.level
        return cache_key(kind, mol, level, include_masses=False, engine=self.engine_id)

    def _stored(
        self, kind: str, mol: Molecule, check: Callable[[object, Molecule], T]
    ) -> T | None:
        """Return the stored result of this kind, or None if there is none."""
        record = self._store.get(self._key(kind, mol))
        if record is None:
            return None
        return self._verified(record, kind, mol, self._engine.level, check)

    def _computed(self, mol: Molecule, derivatives: Derivatives) -> EngineResult:
        """Run the wrapped engine once and store every result it returns."""
        raw = self._engine.compute(mol, derivatives=derivatives)
        if not isinstance(raw, EngineResult):
            raise ValueError(
                f"compute: expected an EngineResult, got {type(raw).__name__}"
            )
        # Every part asked for must be there; each is checked before any is
        # stored.
        if derivatives != "energy":
            raw.require("gradient")
        if derivatives == "hessian":
            raw.require("hessian")
        result = EngineResult(
            _energy(raw.energy, mol),
            None if raw.gradient is None else _gradient(raw.gradient, mol),
            None if raw.hessian is None else _hessian(raw.hessian, mol),
        )
        values: dict[str, Value | None] = {
            "energy": result.energy,
            "gradient": result.gradient,
            "hessian": result.hessian,
        }
        for kind, value in values.items():
            if value is not None:
                self._put(kind, mol, value)
        return result

    def _put(self, kind: str, mol: Molecule, value: Value) -> None:
        """Store one checked result with the inputs it was computed from."""
        inputs: Record = {
            "level": self._engine.level.key(),
            "engine": self.engine_id,
            "symbols": " ".join(mol.symbols),
            "coords": np.array(mol.coords),
        }
        self._store.put(self._key(kind, mol), {kind: value, **inputs})

    def _verified(
        self,
        record: Record,
        kind: str,
        mol: Molecule,
        level: LevelOfTheory,
        check: Callable[[object, Molecule], T],
    ) -> T | None:
        """Return the stored result if the record's inputs match, else None."""
        symbols, coords = record.get("symbols"), record.get("coords")
        if (
            record.get("level") != level.key()
            or record.get("engine") != self.engine_id
            or not isinstance(symbols, str)
            or not isinstance(coords, np.ndarray)
        ):
            return None
        try:
            stored = Molecule(
                symbols.split(" "),
                coords,
                units="bohr",
                charge=mol.charge,
                mult=mol.mult,
            )
            if molecule_key(stored, include_masses=False) != molecule_key(
                mol, include_masses=False
            ):
                return None
            return check(record.get(kind), mol)
        except (TypeError, ValueError):
            return None


def _trimmed(result: EngineResult, derivatives: Derivatives) -> EngineResult:
    """``result`` cut down to the parts that ``derivatives`` asks for."""
    return EngineResult(
        result.energy,
        result.gradient if derivatives != "energy" else None,
        result.hessian if derivatives == "hessian" else None,
    )


def _energy(value: object, mol: Molecule) -> float:
    if isinstance(value, bool) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise ValueError(f"energy: expected a float, got {type(value).__name__}")
    energy = float(value)
    if not np.isfinite(energy):
        raise ValueError(f"energy: not finite ({energy})")
    return energy


def _gradient(value: object, mol: Molecule) -> FloatArray:
    return _array("gradient", value, (mol.n_atoms, 3))


def _hessian(value: object, mol: Molecule) -> FloatArray:
    n = 3 * mol.n_atoms
    return _array("hessian", value, (n, n))


def _array(kind: str, value: object, shape: tuple[int, int]) -> FloatArray:
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "iuf":
        raise ValueError(f"{kind}: expected a real numpy array, got {value!r:.80}")
    if value.shape != shape:
        raise ValueError(f"{kind}: expected shape {shape}, got {value.shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{kind}: contains non-finite values")
    return np.array(value, dtype=np.float64)
