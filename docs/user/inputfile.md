# Input files

A calculation can also be described in a TOML input file and run from the
shell, as with ORCA or Gaussian. The input file drives the same `Reaction` as
the Python API, so both give the same rate constants.

```toml
title = "H2 + H -> H + H2, B3LYP/def2-SVP"
store = "h3.h5"          # HDF5 cache next to this file; omit to keep results in memory
freq_scale = 1.0

[engine]
type = "pyscf"
method = "B3LYP"
basis = "def2-SVP"

[optimizer]              # optional; geomeTRIC with its defaults when omitted
type = "geometric"
convergence = "GAU_TIGHT"

[reactants.r1]
name = "H2"
symmetry_number = 2
xyz = """
H 0.00 0.0 0.0
H 0.74 0.0 0.0
"""

[reactants.r2]
name = "H"
mult = 2
xyz = "H 0.0 0.0 0.0"

[ts]
name = "H3"
mult = 2
symmetry_number = 2
xyz = """
H -0.85 0.0  0.0
H  0.00 0.0  0.0
H  1.00 0.04 0.0
"""

[mep]                    # optional; compute_mep() defaults when omitted
s_min = -1.0
s_max = 1.0

[[rates]]
T = [300, 500, 1000]
tunneling = "eckart"

[[rates]]
T = { start = 200, stop = 1000, step = 100 }
theory = "cvt"
tunneling = "sct"
arrhenius = "modified"  # optional; fit k(T), see Arrhenius fits
```

Run it with the `pyscf`, `geometric` and `hdf5` extras installed:

```bash
pyvtst h3.toml           # writes h3.out next to h3.toml
pyvtst h3.toml -o runs/h3-b3lyp.out
python -m pyvtst h3.toml # the same
pyvtst h3.toml --jobs 4  # at most 4 engine and optimizer calls at the same time
pyvtst h3.toml --no-wait # submit the scheduler jobs, stop with exit code 3
pyvtst submit h3.toml    # send the driver itself to HTCondor, see Clusters
```

All `[[rates]]` jobs share one `Reaction`: the stationary points and the path
are computed once, and a rerun with the same `store` costs nothing.

## Keys

Every key not listed here is an error, so a typo stops the run before any
calculation starts. All errors in a file are reported together, each with the
file name and the key path, e.g. `h3.toml: reactants.r2.multt: unknown key,
did you mean 'mult'?`. Array indices (in `T` or `internals`) count from 0.

### Top level

| Key | Type | Default | Meaning |
|---|---|---|---|
| `title` | string | none | Free text, printed in the report |
| `store` | string | in memory | Path of the HDF5 result store (needs `hdf5`) |
| `freq_scale` | number | 1.0 | Frequency scale factor; see [Frequency scaling](scaling.md) |
| `jobs` | integer | 1 | The largest number of engine and optimizer calls at the same time, over all channels; see [Clusters](clusters.md#parallel-work-jobs) |

A file has either one `[ts]` table or `[channels.<name>]` tables.

### `[reactants.r1]`, `[ts]`, `[products.p1]`

Reactants are numbered tables `[reactants.r1]` and, for a bimolecular
reaction, `[reactants.r2]`. One `[ts]` is required. Products are optional,
numbered `[products.p1]`, `[products.p2]`, …; they make Eckart tunneling
asymmetric and bound the ICVT and µVT threshold.

Numbers start at 1 without gaps, and the molecules are taken in number order,
whatever their order in the file. That order matters for the reaction path:
the transition state's atoms should be the reactants' atoms in order, r1's
first.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `name` | string | the key (`r1`, `p1`) or `ts` | Name in the report and in messages |
| `charge` | integer | 0 | Total charge |
| `mult` | integer | 1 | Spin multiplicity |
| `symmetry_number` | integer | 1 | Rotational symmetry number |
| `optical_isomers` | integer | 1 | 2 for a chiral species, 1 otherwise; see [Molecules](molecules.md#symmetry-numbers-and-optical-isomers) |
| `masses` | array of numbers | standard isotopes | Atomic masses in amu, one per atom |
| `electronic_levels` | array or string | one level, `mult` | [degeneracy, energy in cm⁻¹] pairs, or a species name such as `"OH"`; see [Electronic levels](molecules.md#electronic-levels) |
| `xyz` | string | | Inline geometry: one `symbol x y z` line per atom |
| `zmatrix` | string | | Inline [Z-matrix](molecules.md#z-matrices); its angles are in degrees |
| `units` | string | `"angstrom"` | Unit of `xyz` and of the distances in `zmatrix`: `"angstrom"` or `"bohr"` |
| `file` | string | | Path of an XYZ file (always in Ångström) |

Give exactly one of `xyz`, `zmatrix` and `file`. Inline `xyz` blocks have no
atom-count or comment line. A `zmatrix` has no dummy atoms in the molecule, so
`masses` gives one mass for each real atom. A molecule read from a file takes
the file's comment line as its name unless `name` is set.

```toml
[ts]
name = "H2O guess"
zmatrix = """
O
H 1 roh
H 1 roh 2 104.5

roh = 0.96
"""
```

### `[channels.<name>]`

For a reaction with [several channels](channels.md) from the same reactants,
write one `[channels.<name>]` table for each channel, in place of `[ts]` and
`[products]`. A file with `[channels]` must not have `[ts]` or `[products]`. A
channel name starts with a letter and has only letters, digits, `_` and `-`.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `[channels.<name>.ts]` | molecule table | required | The channel's transition-state guess |
| `[channels.<name>.products.p1]`, … | molecule tables | none | The channel's products |
| `[channels.<name>.mep]` | table | the top-level `[mep]` | The channel's path settings; they replace `[mep]` as a whole |

A channel molecule without `name` is named after the channel and its key, for
example `addition.ts` or `addition.p1`. All channels share the reactants, the
engine, the optimizer, `[high_level]`, the store and `freq_scale`. Each job
gives one result with all channels, their sum and the branching ratios.

### `[engine]` and `[optimizer]`

`type` selects the adapter; the other keys are its options, with the defaults
of the Python class.

| `type` | Required | Optional |
|---|---|---|
| engine `"pyscf"` | `method`, `basis` | `reference`, `hessian`, `fd_step`, `conv_tol`, `grid_level`, `max_cycle`, `max_memory_mb`, `frozen_core`, `verbose` |
| engine `"gaussian"` | `method`, `basis` | `keywords`, `reference`, `nprocs`, `memory`, `executable`, `formchk`, `workdir`, `timeout`, `verbose` |
| engine `"orca"` | `method` | `basis`, `keywords`, `blocks`, `reference`, `hessian`, `nprocs`, `maxcore`, `executable`, `workdir`, `timeout`, `verbose` |
| optimizer `"geometric"` | | `convergence`, `max_iterations`, `coordsys`, `workdir`, `verbose` |
| optimizer `"gaussian"` | | `convergence`, `max_cycles`, `workdir`, `timeout`, `verbose` |
| optimizer `"orca"` | | `convergence`, `max_cycles`, `workdir`, `timeout`, `verbose` |

See [Engines](engines.md) and [Geometry optimizers](optimization.md) for what
each option does.

The `"gaussian"` optimizer needs the `"gaussian"` engine, and takes `nprocs`,
`memory`, `executable` and `formchk` from the `[engine]` table:

```toml
[engine]
type = "gaussian"
method = "B3LYP"
basis = "6-31G(d)"
keywords = "EmpiricalDispersion=GD3BJ"
nprocs = 8
memory = "16GB"
# executable = "/opt/g16/g16"   # default: $PYVTST_G16, else g16 on PATH

[optimizer]
type = "gaussian"
convergence = "verytight"
```

Unset `executable` and `formchk` are looked up as described in
[Engines](engines.md#gaussian).

The `"orca"` optimizer needs the `"orca"` engine, and takes `nprocs`,
`maxcore` and `executable` from the `[engine]` table. Leave out `basis` for a
composite method such as `r2SCAN-3c`. Write `blocks` as a multi-line string:

```toml
[engine]
type = "orca"
method = "B3LYP"
basis = "def2-SVP"
keywords = "D3BJ RIJCOSX def2/J"
blocks = """
%scf
  MaxIter 300
end
"""
nprocs = 8
maxcore = 3000   # MB per process
# executable = "/opt/orca_6_0_1/orca"   # default: $PYVTST_ORCA, else orca on PATH

[optimizer]
type = "orca"
convergence = "verytight"
```

An unset `executable` is looked up as described in
[Engines](engines.md#orca).

### `[high_level]`

An optional table for [dual-level calculations](dual-level.md). It takes the
same `type` and options as `[engine]`, and the same engine types. It gives the
engine that computes the high-level energies. A method that gives energies
only, such as `"CCSD(T)"` with `type = "pyscf"`, is accepted here and not in
`[engine]`. A job that needs a path needs `[products.p1]`, … too.

```toml
[engine]
type = "pyscf"
method = "B3LYP"
basis = "def2-SVP"

[high_level]
type = "pyscf"
method = "CCSD(T)"
basis = "cc-pVDZ"
frozen_core = true
```

### `[scheduler]`

An optional table that sends the Gaussian and ORCA jobs to a batch
scheduler. `type` is `"htcondor"`. The other keys are the
arguments of the runner; see
[Clusters and batch schedulers](clusters.md#runner-arguments).

| `type` | Optional |
|---|---|
| `"htcondor"` | `setup`, `extra`, `memory_mb`, `queue_timeout`, `poll_interval`, `requirements`, `transfer_files` |

The scheduler applies to `[engine]`, `[optimizer]` and `[high_level]` when they
run Gaussian or ORCA. A file with a scheduler needs one of them. Without
`workdir`, the jobs of `h3.toml` go to the directory `h3-jobs` next to the
file. Loading a file does not need the scheduler commands; the run looks for
them when it starts.

### `[mep]`

The options of `Reaction.compute_mep()`: `s_min`, `s_max`, `ds` (bohr),
`method` (`"lqa"` or `"euler"`), `hessian_every`, `coordinates`
(`"redundant"` or `"cartesian"`) and `internals`, written as arrays such as
`[["bond", 0, 1], ["linear_bend", 0, 1, 2]]` with 0-based atom indices. See
[Reaction path](mep.md).

The path is computed when `[mep]` is present or a job needs one (CVT, ICVT,
µVT, ZCT or SCT), once, and used by every job that needs it.

### `[[rates]]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `T` | number, array, or `{ start, stop, step }` | required | Temperatures in K; a range includes `stop` |
| `theory` | string | `"tst"` | `"tst"`, `"cvt"`, `"icvt"` or `"muvt"` |
| `tunneling` | string | `"none"` | `"none"`, `"wigner"`, `"eckart"`, `"zct"` or `"sct"` |
| `arrhenius` | string | `"none"` | Fit k(T) to `"arrhenius"` or `"modified"` ([Arrhenius fits](arrhenius.md)); needs 2 or 3 distinct temperatures |
| `high_level_points` | integer or array of numbers | 3 | With `[high_level]` and a job that needs a path: HL points on each side of the TS, or s values in bohr (non-zero) |
| `ispe_range` | number > 0 | from the LL barrier | With `[high_level]` and a job that needs a path: range L of the ISPE coordinate, in bohr |
| `imaginary_modes` | string | `"zero"` | With `"zct"` or `"sct"`: `"zero"` or `"exclude"`, the rule for [imaginary modes on the path](imaginary-modes-on-the-path) |
| `[rates.overrides.<name>]` | table | none | With `[channels]`: `theory`, `tunneling`, `high_level_points` and `ispe_range` for the channel `<name>` only |

In a file with channels, the shared `high_level_points` and `ispe_range` apply
only to the channels whose calculation needs a path, and `imaginary_modes`
only to the channels with `"zct"` or `"sct"`:

```toml
[[rates]]
T = [300, 500, 1000]
theory = "cvt"
tunneling = "sct"

[rates.overrides.addition]
theory = "muvt"
tunneling = "none"
```

## Paths

Relative paths (`store`, `file`, `workdir`, `executable`, `formchk`) are relative to the input file's
directory, not to the directory `pyvtst` is run from. `~` is the home
directory.

## The report

`pyvtst h3.toml` writes `h3.out`, replacing an existing one. It has, in order:
a header with the pyvtst version and date, the input file verbatim, the
settings with every default filled in, the stationary points (energy in
hartree, geometry in Ångström, frequencies in cm⁻¹ with imaginary ones marked
`i`), the ZPE-corrected barrier with the reaction-path degeneracy L, the reaction
path, one rate table per job (followed by its Arrhenius fit when `arrhenius`
is set), the warnings, and a last line `pyvtst finished normally`.

For a file with channels, the report lists the reactants one time, then the
transition state and products of each channel. It gives the barrier, L and
the path of each channel. Each job has the rate table of each channel, then
the total and the branching ratios. With `arrhenius`, the report gives the fit
of the total and the fits of the channels.

When the run computes a reaction path, its geometries go to `h3_mep.xyz` next
to the report (`run1_mep.xyz` for `-o run1.out`): one frame per path point in
order of s, in Ångström. Each comment line reads
`index=… s_bohr=… energy_hartree=… v_mep_kcal_mol=…`, with V_MEP relative to
the reactants, so the file opens as an animation in Avogadro, VMD or Jmol, and
`ase.io.read("h3_mep.xyz", index=":")` puts the values in each frame's
`atoms.info`. For a file with channels, each channel with a path gets its own
file, for example `c6h6_oh_addition_mep.xyz`.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Every job finished |
| 1 | A calculation failed (no convergence, wrong number of imaginary frequencies, missing extra); the report ends with the error |
| 2 | The input could not be loaded; nothing was computed and no report written |
| 3 | Scheduler jobs are pending after `--no-wait`; the report lists them. Run the same command again later |
| 130 | Interrupted with Ctrl-C; the report has what finished |
| 143 | Stopped by SIGTERM (for example `condor_rm` of a driver job); the report has what finished |

## From Python

```python
from pyvtst import inputfile

spec = inputfile.load("h3.toml")  # validate only; raises InputError
results = inputfile.run("h3.toml", output="h3.out")
print(results[1].table())
```

`run` also takes `jobs=`, which replaces the `jobs` value of the file, and
`wait=False`, which gives the scheduler the no-wait mode. With pending jobs,
`run` writes the report and then raises `JobsPendingError`.
