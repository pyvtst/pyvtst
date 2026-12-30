# Clusters and batch schedulers

On a cluster, Gaussian and ORCA usually run as jobs of a batch scheduler.
PyVTST can send each Gaussian or ORCA job to HTCondor, and it can run
independent jobs at the same time. This page tells you how.

## Two ways to use a cluster

You can use a cluster in two ways:

- **Submit all of PyVTST as one job.** Write a job script that runs
  `pyvtst h3.toml` or your Python script, and submit it. PyVTST then runs
  Gaussian or ORCA as local processes on the compute node, as on a laptop.
  This is the easiest way. Use it when one node has enough cores for the
  work.
- **Use a scheduler runner.** PyVTST runs on the login node (the "driver"),
  and each Gaussian or ORCA job goes to the scheduler as a separate job. With
  `jobs` above 1, independent jobs run at the same time on different nodes.
  Use it when the jobs are large or when you have many of them.

A scheduler runner applies only to Gaussian and ORCA. PySCF and geomeTRIC
always run in the driver process.

## Parallel work: `jobs`

`Reaction(..., jobs=N)` runs independent work at the same time in threads,
with at most `N` engine and optimizer calls in progress. The independent work
is:

- the optimization and the Hessian of each reactant, of the transition state
  and of each product;
- the two Hessians next to the saddle point that the first step needs;
- the two branches of the reaction path, and then the Hessians along the
  path;
- the high-level energies of a dual-level calculation.

`MultiChannelReaction(jobs=N)` also runs its channels at the same time, with
one limit of `N` for all the channels. A species that several channels share
is computed one time.

Some steps stay serial, because each step needs the result of the step before
it:

- the steps of one geomeTRIC optimization (also, only one geomeTRIC
  optimization runs at a time in a process);
- the points of one branch of the reaction path;
- PySCF calculations: one runs at a time in a process. PySCF already uses all
  the cores of the node through OpenMP threads, so `jobs` above 1 does not
  make PySCF faster. Set `OMP_NUM_THREADS` instead.

Results do not depend on `jobs`, and `jobs` is not part of any cache key.

```{note}
With `method="euler"` and `jobs` above 1, the walk asks only for gradients,
and the Hessians at the path points run in parallel after the walk. Each
Hessian point then costs two runs: a gradient job during the walk and a
frequency job after it. The wall time decreases when the frequency jobs run
on different nodes. With PySCF, this only adds cost: keep `jobs = 1` for an
Euler path with PySCF.
```

## A scheduler runner in Python

Give the runner to the engine and to the optimizer. The runner needs a
`workdir`, because a scheduler job cannot use a temporary directory of the
login node.

```python
# Needs an HTCondor pool; not run in the tests.
from pyvtst import Reaction
from pyvtst.engines import GaussianEngine
from pyvtst.optimizers import GaussianOptimizer
from pyvtst.programs import HTCondorRunner

runner = HTCondorRunner(setup=["module load gaussian/16"], queue_timeout=3600)
engine = GaussianEngine(
    "B3LYP", "6-31G(d)", nprocs=8, memory="16GB", workdir="h3-jobs", runner=runner
)
optimizer = GaussianOptimizer(nprocs=8, memory="16GB", workdir="h3-jobs", runner=runner)
rxn = Reaction([h2, h], h3_guess, engine, optimizer=optimizer, store="h3.h5", jobs=8)
result = rxn.rates([300, 500, 1000], theory="cvt", tunneling="sct")
```

### Runner arguments

| Argument | Default | Meaning |
|---|---|---|
| `setup` | `()` | Shell lines that each job runs before Gaussian or ORCA, for example `module load gaussian/16` |
| `extra` | `()` | Lines added to the submit description, as given |
| `memory_mb` | `None` | The memory request in MB; see below |
| `queue_timeout` | `None` | Seconds that a job can wait for its start; a job that waits longer is removed and the call fails |
| `poll_interval` | 30 | Seconds between two status queries |
| `wait` | `True` | `False` submits the jobs and stops; see [No-wait mode](#no-wait-mode) |
| `requirements` | `None` | A `requirements` expression |
| `transfer_files` | `True` | Let HTCondor copy the job files; `False` needs a shared file system |

### Resource requests

Each job asks for:

- **CPU cores:** the `nprocs` of the engine or optimizer.
- **Memory:** `memory_mb` of the runner when you set it. Otherwise 1.25 times
  the program memory: Gaussian's `memory` (`"4GB"` gives 5120 MB), or ORCA's
  `maxcore` times `nprocs`. The extra 25 % is for the program itself, because
  the scheduler stops a job that uses more memory than it asked for.
- **Wall time:** the `timeout` of the engine or optimizer, rounded up to a
  whole minute. Without `timeout`, the job asks for no time, so the default of
  the scheduler applies.

### The executables

The runner does not look for Gaussian or ORCA on the login node. Gaussian
runs as `g16` and `formchk` on the compute node, after the `setup` lines,
unless you give `executable` and `formchk` (or `PYVTST_G16` and
`PYVTST_FORMCHK`). ORCA needs its absolute path on the compute nodes, from
`executable` or `PYVTST_ORCA`, because a parallel ORCA run must start from the
full path of its executable.

## A scheduler in an input file

Add a `[scheduler]` table, and set `jobs` at the top level:

```toml
jobs = 8

[engine]
type = "gaussian"
method = "B3LYP"
basis = "6-31G(d)"
nprocs = 8
memory = "16GB"

[optimizer]
type = "gaussian"

[scheduler]
type = "htcondor"
setup = ["module load gaussian/16"]
queue_timeout = 3600
```

The scheduler applies to `[engine]`, `[optimizer]` and `[high_level]` when
they run Gaussian or ORCA. Without `workdir`, the jobs of `calc/h3.toml` go
to `calc/h3-jobs`. The keys of `[scheduler]` are the runner arguments above,
except `wait`. See [Input files](inputfile.md#scheduler).

## The job directory

Each job gets its own new directory in `workdir`, for example
`h3-jobs/0007-freq-H3`. It holds:

- the input (`job.gjf` or `job.inp`), the log and the result files;
- `job.sh`, the job script, and `job.sub` for HTCondor;
- `pyvtst-status`, with the exit status of each program, written at the end
  of the job;
- `pyvtst-job.json`, the job record: the scheduler, the job identifier and a
  fingerprint of the job.

With HTCondor and `transfer_files = true`, HTCondor copies the input to the
execute point and the results back. Otherwise the job runs in its job
directory, which must be on a file system that the login node and the compute
nodes share. PyVTST does not check this.

Only the driver writes the result store. The jobs write only their job
directories.

## Restarts

A second run with the same `workdir` reads the job records. For each job that
it needs, it uses an earlier job with the same fingerprint:

- when that job finished without error, the run reads its results and submits
  nothing;
- when that job is still in the queue or runs, the run waits for it;
- when that job failed, was removed or was cancelled, the run submits a new
  job in a new directory.

Thus, if the driver stops, start it again with the same command. It does not
submit the jobs again.

## No-wait mode

`pyvtst h3.toml --no-wait` submits every job that can start now, writes the
report with the list of pending jobs and stops with exit code 3. Run the same
command again later. Each run continues where the last one stopped, and the
last run ends with exit code 0.

In Python, use a runner with `wait=False`, or `inputfile.run(path, wait=False)`.
A call that needs a pending job then raises `JobsPendingError`, whose `jobs`
lists the pending jobs.

Work that needs a pending result does not start. Thus a no-wait run makes one
step of a reaction-path branch for each run of the command. For the path,
use a run that waits, or use `pyvtst submit` to run the driver as an HTCondor job.

## The driver as an HTCondor job

The driver must run for the full calculation. With HTCondor, you can submit
the driver itself as a job:

```bash
pyvtst submit h3.toml
```

The command loads the input file, writes `h3-driver.sub` next to it and runs
`condor_submit`. It prints the cluster identifier and the report path, and it
stops. The calculation runs in the driver job. You can log out.

The driver job uses the HTCondor *local universe*. It starts at once on the
access point, and from there it submits the Gaussian and ORCA jobs. It runs
`python -m pyvtst h3.toml` with the Python interpreter that ran `pyvtst
submit`, and it gets your environment (`getenv = true`). `-o PATH` and
`--jobs N` apply to the driver job as they do to `pyvtst h3.toml`.

The command writes these files next to the input file:

- `h3-driver.sub`, the submit description;
- `h3-driver.stdout`, `h3-driver.stderr` and `h3-driver.log`, the output and
  the HTCondor log of the driver;
- `h3-driver.json`, the driver record with the cluster identifier.

The report and the result store are the same as after `pyvtst h3.toml`.

`pyvtst submit` accepts only an input that sends its heavy work to HTCondor.
The input needs `[scheduler]` with `type = "htcondor"`, and `[engine]` and
`[high_level]` must run Gaussian or ORCA. A geomeTRIC optimizer is acceptable.
Otherwise the work, for example a PySCF calculation, would run on the access
point. The command refuses a second driver for the same input while the first
one is in the queue. Remove the first one with `condor_rm`.

Use `condor_q` to see the driver and `condor_rm` to stop it. `condor_rm` sends
SIGTERM to the driver. The driver then cancels its Gaussian and ORCA jobs,
writes the report with what finished, and stops with exit code 143. If the
driver stops in another way, the job records let the next run continue. The
same is true after a restart of the HTCondor `schedd`, which starts the driver
again from the beginning.

An input file with the name `submit` runs as `pyvtst ./submit`.

```{note}
Some pools turn off the local universe. The driver job then stays idle in
`condor_q`; ask your administrator. A pool can also refuse `getenv = true`.
Then `condor_submit` fails with a message, and you can write the submit
description by hand with an `environment` line.
```

For a Python script, write the submit description by hand:

```text
universe   = local
executable = /path/to/venv/bin/python
arguments  = "my_script.py"
initialdir = /path/to/calc
getenv     = true
output     = my_script.stdout
error      = my_script.stderr
log        = my_script.log
queue
```

On a login node, you can also keep the driver alive in another way:

- `nohup pyvtst h3.toml > h3.log 2>&1 &`
- a `tmux` or `screen` session;
- `--no-wait`, run again from time to time.

If the driver stops, the job records let the next run continue.

## Ctrl-C and SIGTERM

Ctrl-C in the driver cancels every scheduler job that the run waits for, and
the run stops with exit code 130. SIGTERM does the same, and the run stops with
exit code 143. A cancelled job is submitted again by the
next run. The jobs of a no-wait run stay in the queue.

## Failures

A job that the scheduler stops gives an `EngineError` with the job identifier
and the reason:

- an HTCondor job that is held (for example, too little memory): the runner
  removes it, and the error gives the hold reason;
- a job that did not start within `queue_timeout`;
- a job stopped at its time limit;
- a job that someone removed or cancelled.

A failed job does not stop the other jobs of the run. The errors of the
Gaussian or ORCA logs are the same as for a local run.
