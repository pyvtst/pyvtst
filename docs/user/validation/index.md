# Comparison with Polyrate

To check the rate theory in PyVTST, we calculated the rate constants of six reactions with
PyVTST and with [Polyrate 2023](#references), a long-established program for variational
transition state theory. This page describes how the comparison was made and summarizes the
results. The numbers, plots and input files are on the page of each reaction.

## Results

| Reaction | What it tests | Rate constant | Transmission coefficient | Notes |
|---|---|---|---|---|
| [H + H₂](reactions/h-h2.md) | linear transition state | 0.02 % | 0.27 % | [1](#diff-second-bend), [2](#diff-linear-molecule-bend), [3](#diff-collinear-sct) |
| [D + H₂](reactions/d-h2.md) | isotope masses | 0.03 % | 0.10 % | [1](#diff-second-bend), [2](#diff-linear-molecule-bend), [3](#diff-collinear-sct) |
| [HCN → HNC](reactions/hcn-hnc.md) | unimolecular reaction | 0.07 % | 0.09 % | – |
| [OH + H₂](reactions/oh-h2.md) | nearly linear angle, electronic states, CCSD(T) energies | 0.03 % | 0.34 % | [4](#diff-nearly-linear-angle), [6](#diff-dual-level) |
| [H + CH₄](reactions/h-ch4.md) | both directions, equilibrium constant | 0.04 % | 0.19 % | – |
| [OH + CH₄](reactions/oh-ch4.md) | seven atoms, nearly linear angle, soft vibration | 0.35 % | 0.91 % | [4](#diff-nearly-linear-angle), [5](#diff-imaginary-frequencies) |

*Largest difference between PyVTST and Polyrate from 200 to 2000 K, when both programs do the
same calculation. The rate constant is without tunneling (TST and CVT); the transmission
coefficient is ZCT and SCT (for H + H₂ and D + H₂ only ZCT, in Cartesian coordinates).*

The programs agree within 1 % for every reaction. For HCN → HNC and H + CH₄ they agree as
released. For the other four reactions, the numbers that the two programs print differ, and
the notes give the cause. Each cause is described, with the evidence, on the page
[Differences between the programs](differences.md). For causes 1, 2, 4 and 6, a check that
does not depend on the other program supports the PyVTST result.

## Method

A calculated rate constant combines quantum chemistry, which supplies energies and forces,
with a rate theory that turns them into a rate. Only the second part is tested here.
PyVTST calculated each reaction path with PySCF, and the geometry, energy, gradient and
Hessian of every point were then passed to Polyrate. From these data each program computed
its own vibrational frequencies, zero-point energies, partition functions, transmission
coefficients and rate constants.

All paths were calculated at the HF/6-31G(d) level. Hartree-Fock barriers are too high, so
the rate constants have no predictive value, but the method is fast enough to give a
Hessian at every point on the path, and the comparison does not depend on the quality of the
surface.

### Criteria for agreement

The following limits were fixed before the results were compared:

| Quantity | Limit (%) |
|---|---|
| Conventional rate constant (TST) | 0.1 |
| Variational rate constant (CVT, µVT) | 0.5 |
| Transmission coefficient (ZCT, SCT) at 300 K and above | 2 |
| Transmission coefficient (ZCT, SCT) below 300 K | 5 |

Transmission coefficients depend exponentially on the shape of the barrier, so small
numerical differences are amplified at low temperature. This is why their limits are wider.

### Tracing the differences

A disagreement does not show which program is right. Whenever a limit was exceeded, we first
located the step at which the two calculations diverge, and then put the Polyrate version of
that step into a copy of the PyVTST calculation to see whether the difference disappeared.
Where possible we added a check that needs neither program; for example, vibrational
frequencies must not change when the whole molecule is rotated.

(validation-changes)=
### Changes to PyVTST

Polyrate was used as distributed. In PyVTST the comparison led to four changes, which are
part of version 1.0.0. All results shown here were obtained with them.

1. κ(SCT) was wrong because of the path points next to the transition state. This was an
   error, and it has been corrected.
2. In a [dual-level calculation](../dual-level.md), the corrections at the high-level points
   are now joined by a spline under tension, as in the published method.
3. In a dual-level calculation with a path, conventional TST is now evaluated at the maximum
   of the corrected energy, not at the saddle point of the lower level.
4. In ZCT and SCT, a path point at which a vibration has an imaginary frequency is now kept,
   with a zero-point energy of zero for that vibration
   ([details](#imaginary-modes-on-the-path)). Before, such a point was left out, which could
   remove most of the barrier.

Changes 2 to 4 replace choices that were defensible but unusual. PyVTST now follows the same
conventions as Polyrate there, so these points no longer appear as differences.

## Limitations

The reaction paths are not checked independently, because Polyrate only reads the paths that
PyVTST produced. The comparison also says nothing about agreement with experiment: it shows
that the theory is implemented correctly, not how accurate the theory is. Finally, the
systems are small, with three to seven atoms, and all vibrations are treated as harmonic.

## Repeating the comparison

The PyVTST part of each page needs only one input file. After
[installing PyVTST](../install.md) with the `pyscf`, `geometric` and `hdf5` extras, copy the
input file from the reaction page, run it with `pyvtst`, and compare the output with the
table of final results on that page.

For the full comparison you also need Polyrate 2023, which is available from
[Zenodo](https://doi.org/10.5281/zenodo.8213313) and is compiled as described in its manual.
The simplest way is to run it with [our input files](input-files.md), and take the rate
constants from the output file `fu6`. To prepare the input yourself, write the path to a file
named `fu40` in the format given in the Polyrate manual, and set up the main input as
described for [H + H₂](reactions/h-h2.md#with-polyrate). The other pages list only what
changes.

PyVTST does not write `fu40`, but the data are easy to reach from Python. This example reads
the H + H₂ path after the `pyvtst` run, without repeating any calculation:

```python
from pyvtst import Reaction, inputfile
from pyvtst.engines import CachedEngine, PySCFEngine
from pyvtst.stores import HDF5Store

spec = inputfile.load("h-h2.toml")
store = HDF5Store("h-h2.h5")  # filled by the pyvtst command
engine = CachedEngine(PySCFEngine("HF", "6-31G(d)"), store)
rxn = Reaction(spec.reactants, spec.ts, engine, products=spec.products, store=store)
path = rxn.compute_mep(s_min=-3.0, s_max=3.0)

for s, mol, energy, gradient in zip(
    path.s, path.molecules, path.energies, path.gradients
):
    hessian = engine.hessian(mol)  # hartree/bohr²
    # Write s, energy, mol.coords, gradient and hessian to fu40 here.
```

Use the same step size, scaling mass (1 amu) and atomic masses in both programs, and write
all digits. Polyrate silently truncates lines longer than 80 characters.

## References

R. Meana-Pañeda *et al.*, Polyrate 2023: A computer program for the calculation of
chemical reaction rates for polyatomics. New version announcement, *Comput. Phys.
Commun.* 294, 108933 (2024);
[doi:10.1016/j.cpc.2023.108933](https://doi.org/10.1016/j.cpc.2023.108933).
