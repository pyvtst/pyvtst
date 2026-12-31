# D + H₂ → HD + H

Replacing the attacking hydrogen atom by deuterium leaves the potential energy surface of
[H + H₂](h-h2.md) unchanged and alters only the masses. The reaction is therefore a good
test of how isotopic masses are handled, and it gives a kinetic isotope effect. Because
the symmetry between the two ends is lost, it is also the first case in which variational
theory has something to do.

As for H + H₂, PyVTST and [Polyrate 2023](#references) use the same energies and the same
reaction path.

## Summary

| Quantity | Largest difference | Result |
|---|---|---|
| Conventional rate constant (TST) | 0.02 % | agrees (note 1) |
| Variational rate constant (CVT) | 0.03 % | agrees (note 1) |
| Transmission coefficient, ZCT | 0.10 % | agrees (note 2) |
| Transmission coefficient, SCT | – | no Polyrate value (note 3) |
| Kinetic isotope effect, TST | 0.005 % | agrees (note 1) |

*Largest difference between PyVTST and Polyrate from 200 to 2000 K; CVT and ZCT are compared in Cartesian coordinates.*

1. Polyrate counts only one of the two bends of the linear transition state, so the rate
   constants that it prints are up to 49 times larger. The table includes the second bend.
   [Details](#diff-second-bend)
2. ZCT is compared in Cartesian coordinates, because the Polyrate bending frequencies in
   internal coordinates do not agree with a direct calculation of the bend. [Details](#diff-linear-molecule-bend)
3. Polyrate finds no curvature for a collinear path, so its SCT result is equal to ZCT.
   [Details](#diff-collinear-sct)

## The reaction

| | D + H₂ | H + H₂ |
|---|---|---|
| Barrier height (kcal/mol) | 17.9 | 17.9 |
| Barrier height with zero-point energy (kcal/mol) | 16.8 | 17.4 |
| Reaction coordinate (cm⁻¹) | 2280i | 2394i |
| Bend, doubly degenerate (cm⁻¹) | 1077 | 1124 |
| In-phase stretch (cm⁻¹) | 1734 | 2021 |

*Level of theory: HF/6-31G(d).*

Deuterium lowers the vibrational frequencies of the transition state and hence its
zero-point energy, while the reactant H₂ is the same in both reactions. The barrier with
zero-point energy is therefore lower for D + H₂.

As before, the Hartree-Fock barrier is much too high, and the rate constants are meant for
comparing the programs, not for comparison with experiment.

## Results

Rate constants are in cm³ molecule⁻¹ s⁻¹.

### Conventional transition state theory

| T (K) | PyVTST | Polyrate | Polyrate with the second bend | Difference (%) |
|---|---|---|---|---|
| 200 | 5.553 × 10⁻²⁹ | 2.668 × 10⁻²⁷ | 5.554 × 10⁻²⁹ | 0.02 |
| 250 | 2.386 × 10⁻²⁵ | 5.277 × 10⁻²⁴ | 2.387 × 10⁻²⁵ | 0.02 |
| 300 | 6.236 × 10⁻²³ | 8.198 × 10⁻²² | 6.237 × 10⁻²³ | 0.01 |
| 400 | 6.507 × 10⁻²⁰ | 4.417 × 10⁻¹⁹ | 6.507 × 10⁻²⁰ | 0.01 |
| 500 | 4.256 × 10⁻¹⁸ | 1.913 × 10⁻¹⁷ | 4.257 × 10⁻¹⁸ | 0.01 |
| 700 | 5.357 × 10⁻¹⁶ | 1.443 × 10⁻¹⁵ | 5.357 × 10⁻¹⁶ | 0.00 |
| 1000 | 2.291 × 10⁻¹⁴ | 3.914 × 10⁻¹⁴ | 2.291 × 10⁻¹⁴ | 0.01 |
| 1500 | 5.283 × 10⁻¹³ | 5.701 × 10⁻¹³ | 5.283 × 10⁻¹³ | 0.00 |
| 2000 | 2.975 × 10⁻¹² | 2.362 × 10⁻¹² | 2.975 × 10⁻¹² | 0.00 |

The Polyrate rate constant is 48 times larger than ours at 200 K
([explanation](#d-h2-difference-1)). The last column compares PyVTST with Polyrate after the
second bend has been included.

```{raw} html
:file: ../../../_generated/figures/d_h2_rates.html
```

*Rate constants without tunneling. Dashed line: Polyrate with one bend. Circles: Polyrate
with both bends, which fall on the PyVTST line.*

### Variational transition state theory

[Canonical variational theory](../../cvt.md) (CVT) moves the dividing surface along the
path to the position s\* where the rate is lowest. In H + H₂ symmetry fixes this at the
saddle point; here it does not. The comparison is in Cartesian coordinates, with one bend
in both calculations ([explanation](#d-h2-difference-1)).

| T (K) | s\*, PyVTST with one bend (bohr) | s\*, Polyrate (bohr) | k, PyVTST with one bend | k, Polyrate | Difference in k (%) |
|---|---|---|---|---|---|
| 200 | −0.0134 | −0.0133 | 2.609 × 10⁻²⁷ | 2.609 × 10⁻²⁷ | 0.03 |
| 250 | −0.0134 | −0.0133 | 5.183 × 10⁻²⁴ | 5.184 × 10⁻²⁴ | 0.03 |
| 300 | −0.0134 | −0.0132 | 8.076 × 10⁻²² | 8.078 × 10⁻²² | 0.02 |
| 400 | −0.0134 | −0.0132 | 4.368 × 10⁻¹⁹ | 4.369 × 10⁻¹⁹ | 0.02 |
| 500 | −0.0135 | −0.0134 | 1.895 × 10⁻¹⁷ | 1.896 × 10⁻¹⁷ | 0.01 |
| 700 | −0.0143 | −0.0141 | 1.432 × 10⁻¹⁵ | 1.432 × 10⁻¹⁵ | 0.01 |
| 1000 | −0.0164 | −0.0162 | 3.888 × 10⁻¹⁴ | 3.888 × 10⁻¹⁴ | 0.00 |
| 1500 | −0.0216 | −0.0214 | 5.659 × 10⁻¹³ | 5.659 × 10⁻¹³ | 0.00 |
| 2000 | −0.0282 | −0.0280 | 2.341 × 10⁻¹² | 2.341 × 10⁻¹² | 0.00 |

Negative s\* means that the variational transition state lies on the reactant side. The
programs agree on its position and on the rate constant.

### Tunneling

ZCT [transmission coefficients](../../tunneling.md) κ for the variational rate constant, in
Cartesian coordinates:

| T (K) | κ, PyVTST | κ, Polyrate | Difference (%) |
|---|---|---|---|
| 200 | 2.734 × 10⁴ | 2.735 × 10⁴ | 0.04 |
| 250 | 345.6 | 345.4 | 0.05 |
| 300 | 40.65 | 40.62 | 0.06 |
| 400 | 6.627 | 6.624 | 0.05 |
| 500 | 3.198 | 3.196 | 0.03 |
| 700 | 1.777 | 1.777 | 0.01 |
| 1000 | 1.320 | 1.320 | 0.03 |
| 1500 | 1.129 | 1.130 | 0.08 |
| 2000 | 1.068 | 1.069 | 0.10 |

The programs agree within our limits. In Cartesian coordinates more than half of the points
on the path have an imaginary bending frequency, and both programs then set the zero-point
energy of the bend to [zero](#diff-imaginary-frequencies). ZCT in internal coordinates and
SCT could not be compared ([explanation](#d-h2-difference-2),
[explanation](#d-h2-difference-3)).

## Additional tests

### Kinetic isotope effect

Both D and H can attack either end of H₂, so each reaction has two equivalent paths, and
both sets of rate constants include them. The table gives the ratio k(D + H₂)/k(H + H₂),
heavy over light.

| T (K) | TST, PyVTST | TST, Polyrate with the second bend | CVT, PyVTST | CVT/ZCT, PyVTST | CVT/SCT, PyVTST |
|---|---|---|---|---|---|
| 200 | 2.97 | 2.97 | 2.89 | 0.518 | 0.468 |
| 250 | 2.26 | 2.26 | 2.21 | 0.834 | 0.621 |
| 300 | 1.88 | 1.88 | 1.85 | 1.02 | 0.737 |
| 400 | 1.50 | 1.50 | 1.48 | 1.09 | 0.863 |
| 500 | 1.32 | 1.32 | 1.31 | 1.07 | 0.916 |
| 700 | 1.15 | 1.15 | 1.14 | 1.03 | 0.947 |
| 1000 | 1.05 | 1.05 | 1.04 | 0.992 | 0.953 |
| 1500 | 0.998 | 0.998 | 0.989 | 0.965 | 0.948 |
| 2000 | 0.978 | 0.978 | 0.967 | 0.950 | 0.941 |

```{raw} html
:file: ../../../_generated/figures/d_h2_isotope.html
```

*Kinetic isotope effect k(D + H₂)/k(H + H₂), from the PyVTST results.*

With both bends counted, the programs agree on the TST isotope effect within 0.005 %.

Without tunneling, D + H₂ is faster at low temperature because of its lower zero-point
corrected barrier. Tunneling works against this. The atom that is transferred is H in both
reactions, but with H as the attacking atom the effective mass along the path is smaller
(2394i against 2280i cm⁻¹ at the saddle point) and the barrier is higher. At 200 K, SCT
tunneling changes the ratio from 2.9 to 0.47, so that H + H₂ becomes the faster reaction.

## Final PyVTST results

Results with the default settings of PyVTST:

| T (K) | s\* (bohr) | k, no tunneling (CVT) | κ(ZCT) | k(ZCT) | κ(SCT) | k(SCT) |
|---|---|---|---|---|---|---|
| 200 | −0.0146 | 5.410 × 10⁻²⁹ | 1821 | 9.849 × 10⁻²⁶ | 2.409 × 10⁵ | 1.303 × 10⁻²³ |
| 250 | −0.0146 | 2.337 × 10⁻²⁵ | 64.02 | 1.496 × 10⁻²³ | 2599 | 6.075 × 10⁻²² |
| 300 | −0.0145 | 6.130 × 10⁻²³ | 14.20 | 8.702 × 10⁻²² | 218.8 | 1.341 × 10⁻²⁰ |
| 400 | −0.0146 | 6.422 × 10⁻²⁰ | 4.009 | 2.575 × 10⁻¹⁹ | 19.45 | 1.249 × 10⁻¹⁸ |
| 500 | −0.0148 | 4.210 × 10⁻¹⁸ | 2.378 | 1.001 × 10⁻¹⁷ | 6.537 | 2.752 × 10⁻¹⁷ |
| 700 | −0.0158 | 5.311 × 10⁻¹⁶ | 1.544 | 8.197 × 10⁻¹⁶ | 2.582 | 1.371 × 10⁻¹⁵ |
| 1000 | −0.0184 | 2.272 × 10⁻¹⁴ | 1.235 | 2.806 × 10⁻¹⁴ | 1.588 | 3.608 × 10⁻¹⁴ |
| 1500 | −0.0248 | 5.234 × 10⁻¹³ | 1.096 | 5.738 × 10⁻¹³ | 1.226 | 6.416 × 10⁻¹³ |
| 2000 | −0.0336 | 2.940 × 10⁻¹² | 1.050 | 3.086 × 10⁻¹² | 1.118 | 3.286 × 10⁻¹² |

The variational transition state lies slightly on the reactant side, which lowers the rate
constant by only 1 to 3 % relative to conventional theory.

```{important}
Cartesian coordinates are used on this page only to make the ZCT comparison possible. In
internal coordinates, the PyVTST default, this path has no imaginary frequencies, and
κ(ZCT) at 200 K is 1821 instead of 2.734 × 10⁴. Use internal coordinates for actual
calculations.
```

## Limits of this comparison

The same restrictions apply as for H + H₂. The columns κ(ZCT) and κ(SCT) of the final table
are untested on this page: ZCT could be compared only in Cartesian coordinates
([explanation](#d-h2-difference-2)), and SCT not at all ([explanation](#d-h2-difference-3)).

Polyrate does not run microcanonical theory (µVT) with the second bend missing. The
reaction path comes from PyVTST in both cases and is not tested.

## Repeating the calculation

### With PyVTST

Install PyVTST with the `pyscf`, `geometric` and `hdf5` extras
([installation](../../install.md)) and take `d-h2.toml` from the
[input files](../input-files.md) page. Deuterium keeps
the symbol `H`, and its mass is set by `masses`.

Then run

```bash
pyvtst d-h2.toml
```

This takes less than a minute on a laptop, and `d-h2.out` contains the values listed under
[Final PyVTST results](#final-pyvtst-results). PyVTST warns that the path ends
0.49 kcal/mol above the reactants. We repeated the calculation with a longer path and the
rate constants did not change.

For Cartesian coordinates, add this line below `s_max` and run the file again:

```toml
coordinates = "cartesian"
```

### With Polyrate

[Our Polyrate input files](../input-files.md) can be downloaded. They follow the
[settings for H + H₂](h-h2.md#with-polyrate), with these changes:

| Section | Setting | Meaning |
|---|---|---|
| `atoms` | 2.014102 for the first atom | mass of deuterium |
| `*react1`, `*react2` | `species atomic`, `species linrp` | the first reactant is D, the second is H₂ |
| `*path` | `slm -3.2`, `slp 3.0` | same ends of the path as in PyVTST |
| `*rate` | `sigmaf 2`, `sigmar 1` | two equivalent paths forward, one in reverse |

### Technical details

| | |
|---|---|
| Programs | PyVTST 0.3.0 with the [later changes](#validation-changes), PySCF 2.14.0, Polyrate 2023 (2023-08-31), unmodified |
| Path | Page-McIver method, −3.2 to 3 bohr, step 0.01 bohr, scaling mass 1 amu, Hessian at each point |
| Internal coordinates | two bonds and one linear bend (selected automatically) |
| Symmetry numbers | 2 for H₂, 1 for HD and for the transition state |
| Limits for agreement, fixed in advance | 0.1 % for TST, 0.5 % for CVT, 2 % for tunneling (5 % below 300 K) |

The published version 0.3.0 does not have the path correction, and its κ(SCT) is up to
10 % smaller for this reaction.

## References

R. Meana-Pañeda *et al.*, Polyrate 2023: A computer program for the calculation of
chemical reaction rates for polyatomics. New version announcement, *Comput. Phys.
Commun.* 294, 108933 (2024);
[doi:10.1016/j.cpc.2023.108933](https://doi.org/10.1016/j.cpc.2023.108933).
