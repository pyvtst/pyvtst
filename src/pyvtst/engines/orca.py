"""ORCA 6 engine. ORCA is run as an external program, one job per geometry,
and results are read from its ``.engrad`` and ``.hess`` files."""

from __future__ import annotations

import os

from pyvtst.core.level import LevelOfTheory
from pyvtst.core.molecule import Molecule
from pyvtst.ports.engine import Derivatives, Engine, EngineResult, check_derivatives
from pyvtst.ports.errors import EngineError
from pyvtst.programs import orca
from pyvtst.programs.runners import (
    Runner,
    checks_executables,
    rejects_failed_jobs,
    use_runner,
)


class OrcaEngine(Engine):
    """Energies, gradients and Hessians from ORCA 6.

    Args:
        method: Any ORCA method name, e.g. ``"B3LYP"``, ``"MP2"`` or the
            composite ``"r2SCAN-3c"``.
        basis: Any ORCA basis-set name, e.g. ``"def2-SVP"``, or ``None`` for a
            method that sets its own basis (``r2SCAN-3c``, ``B97-3c``,
            ``HF-3c``). The level's basis is then ``"-"``.
        keywords: Extra simple-input keywords for the ``!`` line, e.g.
            ``"D3BJ RIJCOSX def2/J"``. Job types, coordinate units, ``PAL<n>``
            and reference keywords are set by pyvtst and rejected
            (:data:`~pyvtst.programs.orca.RESERVED_KEYWORDS`).
        blocks: Extra ``%`` input blocks, e.g. ``"%scf\\n MaxIter 300\\nend"``.
            ``%pal``, ``%maxcore``, ``%geom``, ``%freq`` and ``%coords`` are set
            by pyvtst and rejected.
        reference: ``"auto"`` leaves the choice to ORCA (restricted for
            singlets, unrestricted otherwise); ``"restricted"`` or
            ``"unrestricted"`` force it (``RHF``/``UHF``, which also select
            RKS/UKS for DFT).
        hessian: ``"analytic"`` (``Freq``) or ``"numerical"`` (``NumFreq``:
            central differences of analytic gradients). ORCA has analytic
            Hessians for SCF methods only; MP2 and double hybrids need
            ``"numerical"``.
        nprocs: Processes per job (``%pal nprocs``). ORCA needs OpenMPI for
            more than 1.
        maxcore: Memory per process in MB (``%maxcore``).
        executable: The ORCA executable. Default: ``$PYVTST_ORCA``, else
            ``orca`` on ``PATH``. Symbolic links are resolved, because ORCA
            finds its helper programs next to the path it is called with.
        workdir: Keep each job's input, log and result files in a new
            subdirectory here. By default each job runs in a temporary
            directory that is removed afterwards.
        timeout: Seconds after which a job is stopped and an
            :class:`~pyvtst.ports.EngineError` raised. ``None`` waits forever.
        verbose: Say where each job runs and where its log is.
        runner: How to run each job: a :class:`~pyvtst.programs.LocalRunner`
            (the default) or a scheduler runner. It does not change a result.

    Only ``method``, ``basis``, ``keywords``, ``blocks``, ``reference`` and
    ``hessian`` are part of :attr:`level`.

    Each :meth:`compute` call runs one job: ``SP`` for
    ``derivatives="energy"``, ``EnGrad`` for ``"gradient"``, and ``EnGrad
    Freq`` (or ``EnGrad NumFreq``) for ``"hessian"``. The gradient jobs share
    ORCA's gradient-level SCF convergence, so the energy and gradient do not
    depend on whether a Hessian was asked for. The single point adds
    ``TightSCF``, the same convergence, unless ``keywords`` already choose
    one, and needs no analytic gradient, so methods such as ``CCSD(T)`` work
    for energies. Wrap the engine in :class:`~pyvtst.engines.CachedEngine` (as
    :class:`pyvtst.Reaction` does) so a gradient or Hessian job also serves
    later energy requests, and a Hessian job later gradient requests.
    """

    def __init__(
        self,
        method: str,
        basis: str | None = None,
        *,
        keywords: str = "",
        blocks: str = "",
        reference: str = "auto",
        hessian: str = "analytic",
        nprocs: int = 1,
        maxcore: int = 2000,
        executable: str | os.PathLike[str] | None = None,
        workdir: str | os.PathLike[str] | None = None,
        timeout: float | None = None,
        verbose: bool = False,
        runner: Runner | None = None,
    ) -> None:
        if basis is not None and (not isinstance(basis, str) or not basis.strip()):
            raise ValueError(
                f"basis: expected a non-empty string, or None for a method that "
                f"sets its own basis, got {basis!r}"
            )
        if reference not in orca.REFERENCES:
            raise ValueError(f"reference: unknown reference {reference!r}")
        if hessian not in orca.HESSIANS:
            raise ValueError(
                f"hessian: unknown Hessian mode {hessian!r}; expected one of "
                f"{', '.join(orca.HESSIANS)}"
            )
        orca.check_run_settings(nprocs, maxcore, timeout)
        self._level = LevelOfTheory(
            method,
            orca.NO_BASIS if basis is None else basis,
            (
                ("program", "orca"),
                ("reference", reference),
                ("hessian", hessian),
                ("keywords", orca.normalize_keywords(keywords)),
                ("blocks", orca.normalize_blocks(blocks)),
            ),
        )
        run = use_runner(runner, workdir)
        self._settings = orca.RunSettings(
            orca=orca.find_orca(executable, check=checks_executables(run)),
            nprocs=int(nprocs),
            maxcore=int(maxcore),
            workdir=workdir,
            timeout=None if timeout is None else float(timeout),
            verbose=verbose,
            runner=run,
        )

    @property
    def level(self) -> LevelOfTheory:
        return self._level

    @rejects_failed_jobs
    def compute(self, mol: Molecule, *, derivatives: Derivatives) -> EngineResult:
        if check_derivatives(derivatives) == "energy":
            return EngineResult(self._single_point(mol))
        return self._gradient_job(mol, hessian=derivatives == "hessian")

    def _single_point(self, mol: Molecule) -> float:
        """The energy from one ``SP`` job, with no gradient."""
        level = self._level
        options = dict(level.options)
        deck = orca.single_point_deck(
            mol,
            method=level.method,
            basis=level.basis,
            reference=str(options["reference"]),
            keywords=str(options["keywords"]),
            blocks=str(options["blocks"]),
            nprocs=self._settings.nprocs,
            maxcore=self._settings.maxcore,
        )
        context = f"{level.key()}: ORCA SP for {orca.label(mol)}"
        result = orca.run_job(self._settings, deck, orca.job_name("sp", mol))
        if result.failure is not None:
            raise EngineError(result.describe(f"{context}: {result.failure}"))
        try:
            return orca.final_energy(result.log)
        except ValueError as exc:
            raise EngineError(result.describe(f"{context}: {exc}")) from None

    def _gradient_job(self, mol: Molecule, *, hessian: bool) -> EngineResult:
        """The energy and gradient (``EnGrad``), and the Hessian too when
        ``hessian`` (``Freq`` or ``NumFreq``), from one job."""
        level = self._level
        options = dict(level.options)
        numerical = options["hessian"] == "numerical"
        deck = orca.engine_deck(
            mol,
            method=level.method,
            basis=level.basis,
            reference=str(options["reference"]),
            keywords=str(options["keywords"]),
            blocks=str(options["blocks"]),
            hessian=hessian,
            numerical=numerical,
            nprocs=self._settings.nprocs,
            maxcore=self._settings.maxcore,
        )
        job = "EnGrad" + ((" NumFreq" if numerical else " Freq") if hessian else "")
        title = "freq" if hessian else "engrad"
        context = f"{level.key()}: ORCA {job} for {orca.label(mol)}"
        result = orca.run_job(self._settings, deck, orca.job_name(title, mol))
        if result.failure is not None:
            raise EngineError(result.describe(f"{context}: {result.failure}"))
        needed = [orca.ENGRAD_NAME] + ([orca.HESS_NAME] if hessian else [])
        missing = [name for name in needed if name not in result.files]
        if missing:
            raise EngineError(
                result.describe(f"{context}: ORCA wrote no {', '.join(missing)}")
            )
        try:
            energy, gradient = orca.engrad_results(
                orca.parse_engrad(result.files[orca.ENGRAD_NAME]), mol
            )
            full = (
                orca.hess_result(orca.parse_hess(result.files[orca.HESS_NAME]), mol)
                if hessian
                else None
            )
        except ValueError as exc:
            raise EngineError(f"{context}: {exc}") from None
        return EngineResult(energy, gradient, full)
