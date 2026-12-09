# Quantum chemistry engines

An engine computes energies, gradients and Hessians for a `Molecule`, at one
level of theory. `Reaction` calls it for every optimization step, stationary
point and path point. PyVTST ships engines for PySCF, Gaussian 16 and ORCA 6, and
any other program can be connected through the `Engine` protocol.

## PySCF

`PySCFEngine` computes energies, gradients and Hessians with HF, MP2 or any
DFT functional PySCF knows. It needs the `pyscf` extra. All results are in
atomic units.

```python
from pyvtst import Molecule
from pyvtst.engines import PySCFEngine

water = Molecule(
    ["O", "H", "H"],
    [[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.0, -0.76, -0.47]],  # ångström
)
engine = PySCFEngine("B3LYP", "def2-SVP")

engine.energy(water)  # hartree
engine.gradient(water)  # hartree/bohr, shape (3, 3)
engine.hessian(water)  # hartree/bohr², shape (9, 9), not mass-weighted
engine.compute(water, derivatives="hessian")  # all three from one SCF
```

The molecule's charge and multiplicity are used as given. Singlets get a
restricted reference and everything else an unrestricted one:

```python
hydroxyl = Molecule(["O", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]], mult=2)
PySCFEngine("MP2", "cc-pVDZ").energy(hydroxyl)  # UHF-based MP2
```

Keyword options:

| Option | Default | Meaning |
| --- | --- | --- |
| `reference` | `"auto"` | `"restricted"` or `"unrestricted"` to override the choice above |
| `hessian` | `"auto"` | Analytic for HF and DFT, finite differences of gradients for MP2; `"analytic"` or `"fd"` to force |
| `fd_step` | `5e-3` | Finite-difference step in bohr |
| `conv_tol` | `1e-10` | SCF energy convergence threshold in hartree |
| `grid_level` | `3` | DFT integration grid level |
| `max_cycle` | `50` | Maximum SCF iterations |
| `max_memory_mb` | `None` | Memory budget for PySCF; `None` uses PySCF's default |
| `frozen_core` | `False` | Freeze the core orbitals in CCSD and CCSD(T) |
| `verbose` | `False` | Print PySCF's output |

`"CCSD"` and `"CCSD(T)"` are also methods. They give energies only, with a
restricted or unrestricted reference by the rule above. Use them as the
`high_level` engine of a [dual-level calculation](dual-level.md).
`gradient()` and `hessian()` raise `ValueError` for them. `frozen_core=True`
freezes the core orbitals that PySCF counts for each element.

```python
PySCFEngine("CCSD(T)", "cc-pVDZ", frozen_core=True).energy(hydroxyl)
```

PySCF keeps integrals in memory when they fit its budget, so keep it below the
RAM you have. Set it once with the `PYSCF_MAX_MEMORY` environment variable,
or per engine with `max_memory_mb`.

Each call runs a fresh SCF. A failed SCF raises `pyvtst.ports.EngineError`; a
basis set that lacks an element raises `ValueError`.

`engine.level.key()` is a string identifying the settings that change a
result, for use as a cache key. `max_cycle`, `max_memory_mb` and `verbose` are
not part of it.

## Gaussian

`GaussianEngine` runs Gaussian 16 for each geometry, converts the checkpoint
with `formchk` and reads the energy, gradient and Hessian from the formatted
checkpoint. Gaussian is licensed separately; PyVTST neither ships nor
downloads it. Importing `pyvtst.engines` works without Gaussian; only
constructing a `GaussianEngine` needs it.

```python
from pyvtst.engines import GaussianEngine

engine = GaussianEngine(
    "B3LYP",
    "def2SVP",
    keywords="EmpiricalDispersion=GD3BJ Int=UltraFine",
    nprocs=8,
    memory="16GB",
)
result = engine.compute(water, derivatives="hessian")  # one Freq job
result.energy, result.gradient, result.hessian
```

Method, basis and `keywords` take any Gaussian names, written as in a route
section. Case and repeated spaces in `keywords` do not matter. Keywords that
name a job type or that the engine sets itself are rejected: `Opt`, `Freq`,
`Force`, `SP`, `IRC`, `Scan`, `Geom`, `Guess`, `Units`, `NoSymm` and
`Symmetry`. `Gen` and `GenECP` basis sets are not supported, since they need
extra input sections.

Keyword options:

| Option | Default | Meaning |
| --- | --- | --- |
| `keywords` | `""` | Extra route keywords, e.g. `"SCF=Tight Int=UltraFine"` |
| `reference` | `"auto"` | `"auto"` leaves it to Gaussian (restricted for singlets, unrestricted otherwise); `"restricted"` or `"unrestricted"` force it |
| `nprocs` | `1` | Processors per job (`%NProcShared`) |
| `memory` | `"2GB"` | Memory per job (`%Mem`) |
| `executable` | `None` | The Gaussian executable; see the lookup order below |
| `formchk` | `None` | The `formchk` utility; see the lookup order below |
| `workdir` | `None` | Keep each job's input, log and formatted checkpoint in a new subdirectory here, named in run order (`0001-freq-HCN`, `0002-force-HCN`, ...); by default a temporary directory, removed afterwards |
| `timeout` | `None` | Seconds after which a job is stopped and `EngineError` raised |
| `verbose` | `False` | Pass Gaussian's own output through |

The executables are found in this order, separately for each:

1. The `executable` or `formchk` argument.
2. The environment variable `PYVTST_G16` or `PYVTST_FORMCHK`.
3. `g16` or `formchk` on `PATH`.

An argument or a set variable that does not name an executable file is an
error; PyVTST does not fall back to `PATH`, so it never runs a different
Gaussian install than the one you chose. An empty variable counts as unset.

Gaussian runs with your environment unchanged, so source `g16.profile` (or
set `g16root`) as you would to run Gaussian by hand. Scratch files go to
`GAUSS_SCRDIR` when it is set, and to the job's directory otherwise.

Each call runs one Gaussian job: an `SP` job for `energy` and
`compute(mol, derivatives="energy")`, a `Force` job for `gradient` and
`"gradient"`, and a `Freq` job for `hessian` and `"hessian"`. The engine keeps
no results itself; `Reaction` and `CachedEngine` store every result a job
gives, so after a `Freq` job the energy and gradient at that geometry cost
nothing, and a path point is one `Freq` job. Jobs use `NoSymm` and coordinates in ångström
(`Units=Ang`), so results are in the molecule's own orientation.

A job that ends without normal termination, a failed `formchk`, a missing
result or a timeout raises `pyvtst.ports.EngineError`, with the end of the
Gaussian log in the message. Results never depend on earlier calls: each job
starts from Gaussian's default SCF guess.

`engine.level` holds the method, basis, `keywords` and `reference`. The other
options are not part of it, so they do not change cache keys.

## ORCA

`OrcaEngine` runs ORCA 6 for each geometry and reads the energy and gradient
from `job.engrad` and the Hessian from `job.hess`. ORCA is licensed
separately (free for academic use after registration). PyVTST does not ship
or download it. Importing `pyvtst.engines` works without ORCA. Only the
construction of an `OrcaEngine` needs it.

```python
from pyvtst.engines import OrcaEngine

engine = OrcaEngine(
    "B3LYP",
    "def2-SVP",
    keywords="D3BJ RIJCOSX def2/J",
    nprocs=8,
    maxcore=3000,
)
result = engine.compute(water, derivatives="hessian")  # one EnGrad Freq job
result.energy, result.gradient, result.hessian
```

Method, basis and `keywords` take any ORCA names, as on the `!` line of an
ORCA input. Case and repeated spaces in `keywords` do not matter. For a
composite method that sets its own basis, such as `r2SCAN-3c`, `B97-3c` or
`HF-3c`, leave out the basis: `OrcaEngine("r2SCAN-3c")`.

Use `blocks` for settings that have no simple keyword. Write them as in an
ORCA input:

```python
engine = OrcaEngine(
    "B3LYP",
    "def2-SVP",
    blocks="""
%scf
  MaxIter 300
end
""",
)
```

The engine writes some parts of the input itself, so it rejects these:

- Keywords for job types (`SP`, `EnGrad`, `Opt` and every keyword that ends
  in `Opt`, `OptTS`, `Freq`, `NumFreq`, `IRC`, `MD`, `NEB`, `GOAT` and
  others), coordinate units (`Bohrs`, `Angs`), `PAL<n>`, references (`RHF`,
  `UHF`, `RKS`, `UKS`, `ROHF`, `ROKS`), `MORead` and `UseSym`.
- The blocks `%pal`, `%maxcore`, `%geom`, `%freq`, `%coords`, `%irc`, `%neb`
  and `%md`, and the word `RunTyp`. Use `nprocs` and `maxcore` instead of
  `%pal` and `%maxcore`.
- The character `#` in `keywords` or `blocks`. ORCA reads the rest of the
  line as a comment, so it would hide input that the engine writes.

Keyword options:

| Option | Default | Meaning |
| --- | --- | --- |
| `basis` | `None` | The basis set; `None` for a method that sets its own basis |
| `keywords` | `""` | Extra simple-input keywords, e.g. `"D3BJ RIJCOSX def2/J"` |
| `blocks` | `""` | Extra `%` blocks, e.g. `"%scf MaxIter 300 end"` |
| `reference` | `"auto"` | `"auto"` leaves it to ORCA (restricted for singlets, unrestricted otherwise); `"restricted"` or `"unrestricted"` force it (`RHF`/`UHF`, which also select RKS/UKS for DFT) |
| `hessian` | `"analytic"` | `"analytic"` (`Freq`) or `"numerical"` (`NumFreq`, central differences of gradients) |
| `nprocs` | `1` | Processes per job (`%pal nprocs`) |
| `maxcore` | `2000` | Memory per process in MB (`%maxcore`), not the total |
| `executable` | `None` | The ORCA executable; see the lookup order below |
| `workdir` | `None` | Keep each job's input, log and result files in a new subdirectory here, named in run order (`0001-freq-HCN`, `0002-engrad-HCN`, ...); by default a temporary directory, removed afterwards |
| `timeout` | `None` | Seconds after which a job is stopped and `EngineError` raised |
| `verbose` | `False` | Print where each job runs and where its log is |

The executable is found in this order:

1. The `executable` argument.
2. The environment variable `PYVTST_ORCA`.
3. `orca` on `PATH`.

An argument or a set variable that does not name an executable file is an
error. PyVTST does not fall back to `PATH`, so it never runs a different ORCA
install than the one you chose. An empty variable counts as unset.

PyVTST follows symbolic links to the real executable. ORCA finds its helper
programs (`orca_scf`, `orca_leanscf_mpi` and others) in the directory of the
path it is called with, so a link such as `~/bin/orca6` works for parallel
runs too.

```{warning}
Set `PYVTST_ORCA` on Linux desktops. On many of them, `orca` on `PATH` is the
GNOME screen reader, not the quantum chemistry program. If the program that
PyVTST runs does not write ORCA output, the engine raises `EngineError` and
names `PYVTST_ORCA`.
```

ORCA runs with your environment unchanged. For `nprocs` above 1, ORCA needs
OpenMPI on `PATH` and `LD_LIBRARY_PATH`, as when you run ORCA by hand.

Each call runs one ORCA job:

- `energy` and `compute(mol, derivatives="energy")` run `SP`, with
  `TightSCF` unless `keywords` choose an SCF convergence.
- `gradient` and `"gradient"` run `EnGrad`.
- `hessian` and `"hessian"` run `EnGrad Freq`, or `EnGrad NumFreq` with
  `hessian="numerical"`.

Every job is a gradient job. Thus every job uses the same SCF convergence,
and the energy and gradient at a geometry do not depend on whether you asked
for a Hessian. A `Freq` job alone would use a looser SCF in ORCA.
`Reaction` and `CachedEngine` store every result that a job gives, so a path
point is one ORCA job.

The engine keeps the molecule in its own orientation and checks that ORCA
did too. ORCA writes the Hessian geometry moved to the centre of mass; the
engine accepts that shift, but no rotation.

ORCA has analytic Hessians for SCF methods (HF and DFT) only. For MP2,
double hybrids and other methods, use `hessian="numerical"`. Otherwise ORCA
stops, and the engine raises `EngineError` that says so.

The exit status of ORCA does not show every failure: ORCA exits with status
0 after a non-converged SCF. The engine thus reads the log. A job that does
not report normal termination, reports an error termination, writes no
result file or runs longer than `timeout` raises `pyvtst.ports.EngineError`,
with the end of the ORCA log in the message. Each job starts from ORCA's
default SCF guess, so results never depend on earlier calls.

`engine.level` holds the method, basis, `keywords`, `blocks`, `reference`
and `hessian`. The other options are not part of it, so they do not change
cache keys. PyVTST is tested with ORCA 6.0.1.

## Runners

Each Gaussian or ORCA job goes through a runner. The default runner,
`LocalRunner`, runs the job as a local process, as described above. To send
the jobs to a batch scheduler, give `runner=HTCondorRunner(...)` or
`runner=SlurmRunner(...)` from `pyvtst.programs` to the engine and to the
optimizer:

```python
# Needs an HTCondor pool; not run in the tests.
from pyvtst.engines import GaussianEngine
from pyvtst.programs import HTCondorRunner

engine = GaussianEngine(
    "B3LYP",
    "def2SVP",
    nprocs=8,
    memory="16GB",
    workdir="jobs",
    runner=HTCondorRunner(setup=["module load gaussian/16"]),
)
```

The runner is not part of `engine.level`, so a result that one runner
computed is a cache hit for every other runner. A scheduler runner needs
`workdir`, and it does not look for the executables on this computer. See
[Clusters and batch schedulers](clusters.md).

One Gaussian job holds both `g16` and `formchk`. `formchk` runs only when
Gaussian wrote the checkpoint.

## Other programs

`Reaction` accepts any engine that implements the `Engine` protocol in
`pyvtst.ports`. Subclass `Engine` and write `level` and `compute`; `energy`,
`gradient` and `hessian` are inherited as wrappers over `compute`. All values
are in atomic units:

```python
from pyvtst import Molecule
from pyvtst.ports import Derivatives, Engine, EngineResult, LevelOfTheory


class MyEngine(Engine):
    @property
    def level(self) -> LevelOfTheory:
        # Every setting that can change a result belongs here: it is the cache key.
        return LevelOfTheory("ccsd(t)", "cc-pvtz")

    def compute(self, mol: Molecule, *, derivatives: Derivatives) -> EngineResult:
        # derivatives is "energy", "gradient" or "hessian": the highest
        # derivative to compute. Energy in hartree; gradient in hartree/bohr,
        # shape (N, 3); Hessian in hartree/bohr², shape (3N, 3N), not
        # mass-weighted. Leave out (None) what was not asked for and not
        # computed anyway.
        raise NotImplementedError
```

`compute` is the only method that calculates. Each call runs one calculation
that gives everything up to `derivatives`, and the cache stores every part it
returns, so a program that writes the energy, gradient and Hessian in one run
is run once per geometry. An energy request asks for no gradient, so a method
without analytic gradients still gives energies, for example as the high level
of a dual-level calculation.

Use the molecule's `charge` and `mult`, leave the molecule unchanged, and
raise `pyvtst.ports.EngineError` when a calculation cannot give a trustworthy
result. Results are cached under the level of theory and the engine's class
name; see [Caching and restarts](caching.md).
