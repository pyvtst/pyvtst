# Caching and restarts

Optimizations, energies, gradients and Hessians are cached, so a repeated
call costs nothing. With `Reaction`, pass `store=`:

- omitted: results are kept in memory for the life of the `Reaction`;
- a path such as `"h3.h5"`: results are kept in an HDF5 file (needs the
  `hdf5` extra), and a later session with the same inputs reuses all of them;
- a store object from `pyvtst.stores` (`MemoryStore`, `HDF5Store`).

`CachedEngine` is for scripts that call engines or optimizers directly:

```python
from pyvtst.engines import CachedEngine, PySCFEngine
from pyvtst.stores import HDF5Store

engine = CachedEngine(PySCFEngine("B3LYP", "def2-SVP"), HDF5Store("results.h5"))
engine.hessian(h2)  # computed once, then read from results.h5
```

On a miss the engine runs once and every result it gives is stored: a Hessian
request also stores the energy and gradient at that geometry, and an energy
request also stores the gradient.

A `CachedEngine` passed to `Reaction` is used as it is: its results stay in
its own store, and the `Reaction`'s optimized geometries go to `store=`.

Results are keyed by the level of theory and by the engine, so two programs
that name the same method and basis never share optimizations, path points or
energies. The engine is identified by its class name; pass
`CachedEngine(engine, store, engine_id=...)` to keep a cache across a class
rename.

## Threads

With `jobs` above 1, several threads use one store and one `CachedEngine`.
Both are safe for this. When two threads ask for the same result at the same
time, the wrapped engine runs once and the second thread waits for it. A
failed call is not shared: the waiting thread then calls the engine itself.

With a scheduler runner, only the driver process writes the store. The jobs
on the compute nodes write only their job directories. A
`JobsPendingError` stores nothing, so a later run stores the result when the
job has finished.

## Restarts

Every optimized geometry and every path point goes to the store as soon as it
is computed, so with an HDF5 store an interrupted script loses at most the
calculation in progress. Run it again with the same inputs:

- optimizations already finished are read back, not repeated;
- an interrupted `compute_mep()` resumes from the last stored point;
- wider `s_min` or `s_max` compute only the new points;
- a repeated call is free.

A different `method`, `ds`, `hessian_every` or engine starts a new path; see
[Reaction path](mep.md).
