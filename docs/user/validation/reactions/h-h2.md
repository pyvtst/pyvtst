# H + H₂ → H₂ + H

Hydrogen exchange is the simplest reaction with a barrier and the usual first test for
any rate theory. Its transition state, H···H···H, is linear and symmetric. Here we
calculate the rate constant with PyVTST and with [Polyrate 2023](#references), using the
same energies and the same reaction path in both programs, so that any disagreement must
come from the rate calculation rather than the quantum chemistry.

## Summary

| Quantity | Largest difference | Result |
|---|---|---|
| Conventional rate constant (TST) | 0.02 % | agrees (note 1) |
| Variational rate constant (CVT) | 0.02 % | agrees (note 1) |
| Transmission coefficient, ZCT | 0.27 % | agrees (note 2) |
| Transmission coefficient, SCT | – | no Polyrate value (note 3) |

*Largest difference between PyVTST and Polyrate from 200 to 2000 K.*

1. Polyrate counts only one of the two bends of the linear transition state, so the rate
   constants that it prints are up to 57 times larger. The table includes the second bend.
   [Details](#diff-second-bend)
2. ZCT is compared in Cartesian coordinates, because the Polyrate bending frequencies in
   internal coordinates do not agree with a direct calculation of the bend. [Details](#diff-linear-molecule-bend)
3. Polyrate finds no curvature for a collinear path, so its SCT result is equal to ZCT.
   [Details](#diff-collinear-sct)

## The reaction

| | |
|---|---|
| Level of theory | HF/6-31G(d) |
| Barrier height | 17.9 kcal/mol |
| Barrier height with zero-point energy | 17.4 kcal/mol |
| Vibrations of the transition state | 2394i cm⁻¹ (reaction coordinate) |
| | 1124 cm⁻¹ (bend, doubly degenerate) |
| | 2021 cm⁻¹ (symmetric stretch) |

The Hartree-Fock barrier is far too high for this reaction. That is harmless when two
programs are compared on the same surface, but the rate constants below should not be
compared with experiment.

The point group of H···H···H is D∞h, with a rotational symmetry number of 2, but we give
the transition state a symmetry number of 1. The twofold rotation exchanges reactants and
products, so it does not make the two ends of H₂ equivalent to a single path. With 1, the
rate constants count attack on both ends, as they do for [D + H₂](d-h2.md). With 2 they
would be half as large. The choice has no effect on the comparison.

## Results

Rate constants are in cm³ molecule⁻¹ s⁻¹, and all differences are relative to Polyrate.

### Conventional transition state theory

| T (K) | PyVTST | Polyrate | Polyrate with the second bend | Difference (%) |
|---|---|---|---|---|
| 200 | 1.869 × 10⁻²⁹ | 1.067 × 10⁻²⁷ | 1.869 × 10⁻²⁹ | 0.02 |
| 250 | 1.057 × 10⁻²⁵ | 2.684 × 10⁻²⁴ | 1.057 × 10⁻²⁵ | 0.02 |
| 300 | 3.315 × 10⁻²³ | 4.893 × 10⁻²² | 3.316 × 10⁻²³ | 0.02 |
| 400 | 4.329 × 10⁻²⁰ | 3.213 × 10⁻¹⁹ | 4.329 × 10⁻²⁰ | 0.01 |
| 500 | 3.224 × 10⁻¹⁸ | 1.562 × 10⁻¹⁷ | 3.224 × 10⁻¹⁸ | 0.01 |
| 700 | 4.657 × 10⁻¹⁶ | 1.332 × 10⁻¹⁵ | 4.657 × 10⁻¹⁶ | 0.01 |
| 1000 | 2.175 × 10⁻¹⁴ | 3.916 × 10⁻¹⁴ | 2.175 × 10⁻¹⁴ | 0.00 |
| 1500 | 5.293 × 10⁻¹³ | 5.990 × 10⁻¹³ | 5.293 × 10⁻¹³ | 0.00 |
| 2000 | 3.041 × 10⁻¹² | 2.527 × 10⁻¹² | 3.041 × 10⁻¹² | 0.00 |

[Conventional theory](../../tst.md) (TST) uses only the reactants and the saddle point. As
delivered, the Polyrate rate constant is 57 times larger than ours at 200 K
([explanation](#h-h2-difference-1)); the last two columns include the second bend.

```{raw} html
:file: ../../../_generated/figures/h_h2_rates.html
```

*Rate constants without tunneling. Dashed line: Polyrate with one bend. Circles: Polyrate
with both bends, which fall on the PyVTST line.*

### Variational transition state theory

[Canonical variational theory](../../cvt.md) (CVT) places the dividing surface where the
rate is lowest. Here that is the saddle point at every temperature, and both programs
return their TST result.

### Tunneling

ZCT [transmission coefficients](../../tunneling.md) κ, calculated in Cartesian coordinates:

| T (K) | κ, PyVTST | κ, Polyrate | Difference (%) |
|---|---|---|---|
| 200 | 1.230 × 10⁵ | 1.233 × 10⁵ | 0.27 |
| 250 | 884.6 | 884.7 | 0.01 |
| 300 | 74.16 | 74.16 | 0.00 |
| 400 | 8.896 | 8.896 | 0.00 |
| 500 | 3.818 | 3.818 | 0.00 |
| 700 | 1.939 | 1.939 | 0.00 |
| 1000 | 1.377 | 1.377 | 0.00 |
| 1500 | 1.152 | 1.152 | 0.00 |
| 2000 | 1.082 | 1.082 | 0.00 |

The programs agree within our limits. ZCT in internal coordinates and SCT could not be
compared ([explanation](#h-h2-difference-2), [explanation](#h-h2-difference-3)).

## Final PyVTST results

Results with the default settings of PyVTST:

| T (K) | k, no tunneling | κ(ZCT) | k(ZCT) | κ(SCT) | k(SCT) |
|---|---|---|---|---|---|
| 200 | 1.869 × 10⁻²⁹ | 1.017 × 10⁴ | 1.901 × 10⁻²⁵ | 1.491 × 10⁶ | 2.787 × 10⁻²³ |
| 250 | 1.057 × 10⁻²⁵ | 169.6 | 1.793 × 10⁻²³ | 9247 | 9.776 × 10⁻²² |
| 300 | 3.315 × 10⁻²³ | 25.71 | 8.524 × 10⁻²² | 549.0 | 1.820 × 10⁻²⁰ |
| 400 | 4.329 × 10⁻²⁰ | 5.450 | 2.359 × 10⁻¹⁹ | 33.43 | 1.447 × 10⁻¹⁸ |
| 500 | 3.224 × 10⁻¹⁸ | 2.893 | 9.327 × 10⁻¹⁸ | 9.325 | 3.006 × 10⁻¹⁷ |
| 700 | 4.657 × 10⁻¹⁶ | 1.710 | 7.963 × 10⁻¹⁶ | 3.108 | 1.447 × 10⁻¹⁵ |
| 1000 | 2.175 × 10⁻¹⁴ | 1.300 | 2.827 × 10⁻¹⁴ | 1.741 | 3.788 × 10⁻¹⁴ |
| 1500 | 5.293 × 10⁻¹³ | 1.124 | 5.947 × 10⁻¹³ | 1.279 | 6.772 × 10⁻¹³ |
| 2000 | 3.041 × 10⁻¹² | 1.068 | 3.247 × 10⁻¹² | 1.149 | 3.493 × 10⁻¹² |

```{important}
Cartesian coordinates are used on this page only to make the ZCT comparison possible. They
make the bends too soft away from the transition state and the barrier too thin; at 200 K,
κ comes out 12 times larger than in internal coordinates. Use internal coordinates, the
PyVTST default, for actual calculations.
```

## Limits of this comparison

The columns κ(ZCT) and κ(SCT) of the final table are untested on this page: they are
calculated in internal coordinates, where neither could be compared
([explanation](#h-h2-difference-2), [explanation](#h-h2-difference-3)).

Microcanonical theory (µVT) is not included, because Polyrate stops when the second bend
is missing. The reaction path was calculated by PyVTST and only read by Polyrate, so the
path itself is not tested.

## Repeating the calculation

### With PyVTST

Install PyVTST with the `pyscf`, `geometric` and `hdf5` extras
([installation](../../install.md)) and take `h-h2.toml` from the
[input files](../input-files.md) page.

Then run

```bash
pyvtst h-h2.toml
```

This takes less than a minute on a laptop, and `h-h2.out` contains the values listed under
[Final PyVTST results](#final-pyvtst-results). PyVTST warns that the path ends
0.29 kcal/mol above the products. We repeated the calculation with a longer path and the
rate constants did not change.

For the tunneling table in Cartesian coordinates, add this line below `s_max` and run the
file again:

```toml
coordinates = "cartesian"
```

The format is described in [Input files](../../inputfile.md).

### With Polyrate

Polyrate 2023 is available from [Zenodo](https://doi.org/10.5281/zenodo.8213313). It reads
the path (geometry, energy, gradient and Hessian of each point) from a file named `fu40`,
which PyVTST does not write. [Our Polyrate input files](../input-files.md), including
the path, can be downloaded. The settings that matter are:

| Section | Setting | Meaning |
|---|---|---|
| `*energetics` | `potential unit40` | read the path from `fu40` |
| `*react1`, `*prod1` | `species linrp` | H₂ is linear |
| `*start` | `species lints`, `linaxis z-axis` | the transition state is linear and on the z axis |
| `*path` | `scalemass 1.0`, `sstep 0.01` | same units and step as in PyVTST |
| `*path` | `slm -3.0`, `slp 3.0` | same ends of the path as in PyVTST |
| `*path` | `curv dgrad` | path curvature from the gradients |
| `*path` | `coord cart` | Cartesian coordinates |
| | `coord curv3`, with `1-2 2-3 1=2=3` in `intdef` | internal coordinates |
| `*tunnel` | `zct`, `sct` | tunneling methods |
| `*rate` | `tst`, `cvt`, `sigmaf 2`, `sigmar 2` | rate theories; two equivalent paths in each direction |
| `fu40` | `freqsource hessian`, `gradder twoextra` | frequencies from the Hessians |

Take the results from the output file `fu6`; the summary in `fu15` has fewer digits.

### Technical details

| | |
|---|---|
| Programs | PyVTST 0.3.0 with the [later changes](#validation-changes), PySCF 2.14.0, Polyrate 2023 (2023-08-31), unmodified |
| Path | Page-McIver method, −3 to 3 bohr, step 0.01 bohr, scaling mass 1 amu, Hessian at each point |
| Internal coordinates | two bonds and one linear bend (selected automatically) |
| Symmetry numbers | 2 for H₂ and 1 for the transition state |
| Limits for agreement, fixed in advance | 0.1 % for TST, 0.5 % for CVT, 2 % for tunneling (5 % below 300 K) |

The published version 0.3.0 does not have the path correction, and its κ(SCT) is up to
13 % smaller for this reaction.

## References

R. Meana-Pañeda *et al.*, Polyrate 2023: A computer program for the calculation of
chemical reaction rates for polyatomics. New version announcement, *Comput. Phys.
Commun.* 294, 108933 (2024);
[doi:10.1016/j.cpc.2023.108933](https://doi.org/10.1016/j.cpc.2023.108933).
