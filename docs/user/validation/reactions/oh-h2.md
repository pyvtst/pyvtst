# OH + H₂ → H₂O + H

Hydrogen abstraction from H₂ by the hydroxyl radical is important in combustion and in the
atmosphere, and has long served as a test case for rate theory. Its transition state is
bent, but the O–H–H angle at the transferred atom is 170.6°, close to linear. Most of the
differences below come from how that angle is described.

As for [H + H₂](h-h2.md), PyVTST and [Polyrate 2023](#references) use the same energies and
the same reaction path.

## Summary

| Quantity | Largest difference | Result |
|---|---|---|
| Conventional rate constant (TST) | 0.04 % | agrees |
| Variational rate constant (CVT) | 0.03 % | agrees (note 1) |
| Microcanonical rate constant (µVT) | 0.28 % | agrees (note 1) |
| Transmission coefficient, ZCT | 0.34 % | agrees (note 1) |
| Transmission coefficient, SCT | 0.16 % | agrees (note 1) |
| Spin-orbit states of OH | 0.005 % | agrees |
| CCSD(T) energies, TST and CVT | 0.02 % | agrees (note 1) |
| CCSD(T) energies, TST with ZCT or SCT | – | differs (note 2) |

*Largest difference between PyVTST and Polyrate from 200 to 2000 K, in the automatic internal coordinates of PyVTST.*

1. Polyrate describes the bend of the nearly linear O–H–H angle with a formula that is valid
   only at 180°. The table was obtained with this formula in a test version of PyVTST, which
   shows that the formula is the only cause. The released PyVTST differs from Polyrate by
   1.21 % for CVT and by up to 26 % for κ, and a rotation test supports the PyVTST
   frequencies. [Details](#diff-nearly-linear-angle)
2. With CCSD(T) energies the energy maximum moves away from the saddle point, and both
   programs evaluate conventional TST there. For TST with ZCT or SCT, Polyrate still refers
   the transmission coefficient to the saddle point, and its rate constant at 200 K is
   2100 times smaller than that of PyVTST. CVT is not affected. [Details](#diff-dual-level)

## The reaction

| | |
|---|---|
| Level of theory | HF/6-31G(d) |
| Barrier height | 26.6 kcal/mol |
| Barrier height with zero-point energy | 26.5 kcal/mol |
| Reaction energy, without and with zero-point energy | 0.2 and 2.2 kcal/mol |
| Vibrations of the transition state | 3148i cm⁻¹ (reaction coordinate) |
| | 705, 762, 1439, 1624 and 4014 cm⁻¹ |

At this level of theory the barrier is much too high, and the reaction, which is exothermic in
reality, comes out slightly endothermic. The rate constants should not be compared with
experiment.

## Results

Rate constants are in cm³ molecule⁻¹ s⁻¹, and all differences are relative to Polyrate.

### Conventional transition state theory

| T (K) | PyVTST | Polyrate | Difference (%) |
|---|---|---|---|
| 200 | 1.045 × 10⁻³⁹ | 1.045 × 10⁻³⁹ | 0.03 |
| 250 | 5.242 × 10⁻³⁴ | 5.244 × 10⁻³⁴ | 0.03 |
| 300 | 3.261 × 10⁻³⁰ | 3.262 × 10⁻³⁰ | 0.02 |
| 400 | 1.794 × 10⁻²⁵ | 1.794 × 10⁻²⁵ | 0.02 |
| 500 | 1.278 × 10⁻²² | 1.278 × 10⁻²² | 0.02 |
| 700 | 2.519 × 10⁻¹⁹ | 2.519 × 10⁻¹⁹ | 0.01 |
| 1000 | 8.805 × 10⁻¹⁷ | 8.805 × 10⁻¹⁷ | 0.01 |
| 1500 | 1.098 × 10⁻¹⁴ | 1.098 × 10⁻¹⁴ | 0.00 |
| 2000 | 1.495 × 10⁻¹³ | 1.495 × 10⁻¹³ | 0.00 |

[Conventional theory](../../tst.md) (TST) uses only stationary points, and the programs agree.

### Variational transition state theory

| T (K) | PyVTST | PyVTST with the Polyrate formula | Polyrate | Difference (%) | Difference with the same formula (%) |
|---|---|---|---|---|---|
| 200 | 1.012 × 10⁻³⁹ | 1.024 × 10⁻³⁹ | 1.024 × 10⁻³⁹ | 1.21 | 0.03 |
| 250 | 5.105 × 10⁻³⁴ | 5.155 × 10⁻³⁴ | 5.157 × 10⁻³⁴ | 0.99 | 0.02 |
| 300 | 3.187 × 10⁻³⁰ | 3.214 × 10⁻³⁰ | 3.215 × 10⁻³⁰ | 0.86 | 0.02 |
| 400 | 1.760 × 10⁻²⁵ | 1.773 × 10⁻²⁵ | 1.773 × 10⁻²⁵ | 0.73 | 0.02 |
| 500 | 1.256 × 10⁻²² | 1.264 × 10⁻²² | 1.264 × 10⁻²² | 0.68 | 0.03 |
| 700 | 2.476 × 10⁻¹⁹ | 2.492 × 10⁻¹⁹ | 2.492 × 10⁻¹⁹ | 0.64 | 0.03 |
| 1000 | 8.636 × 10⁻¹⁷ | 8.687 × 10⁻¹⁷ | 8.688 × 10⁻¹⁷ | 0.60 | 0.01 |
| 1500 | 1.071 × 10⁻¹⁴ | 1.078 × 10⁻¹⁴ | 1.078 × 10⁻¹⁴ | 0.65 | 0.01 |
| 2000 | 1.447 × 10⁻¹³ | 1.458 × 10⁻¹³ | 1.458 × 10⁻¹³ | 0.72 | 0.00 |

The [CVT](../../cvt.md) rate constants differ by about 1 %, above our limit of 0.5 %
([explanation](#oh-h2-difference-1)).

### Tunneling

SCT [transmission coefficients](../../tunneling.md) κ for the variational rate constant:

| T (K) | PyVTST | PyVTST with the Polyrate formula | Polyrate | Difference (%) | Difference with the same formula (%) |
|---|---|---|---|---|---|
| 200 | 2.145 × 10¹¹ | 1.702 × 10¹¹ | 1.704 × 10¹¹ | 25.85 | 0.16 |
| 250 | 3.827 × 10⁷ | 3.272 × 10⁷ | 3.276 × 10⁷ | 16.81 | 0.14 |
| 300 | 2.232 × 10⁵ | 2.008 × 10⁵ | 2.011 × 10⁵ | 11.01 | 0.14 |
| 400 | 902.9 | 860.8 | 861.7 | 4.79 | 0.10 |
| 500 | 65.54 | 64.02 | 64.06 | 2.32 | 0.06 |
| 700 | 7.377 | 7.313 | 7.314 | 0.86 | 0.02 |
| 1000 | 2.539 | 2.531 | 2.531 | 0.34 | 0.01 |
| 1500 | 1.485 | 1.485 | 1.485 | 0.03 | 0.00 |
| 2000 | 1.233 | 1.234 | 1.234 | 0.09 | 0.01 |

The very large values at 200 K reflect the high, thin Hartree-Fock barrier. The differences
exceed our limits below 500 K ([explanation](#oh-h2-difference-1)).

```{raw} html
:file: ../../../_generated/figures/oh_h2_rates.html
```

*Rate constants with and without tunneling. On this scale the Polyrate values (circles) fall
on the PyVTST lines.*

## Additional tests

### Spin-orbit states of OH

The ²Π ground state of OH is split by spin-orbit coupling into two levels 139 cm⁻¹ apart,
and the tables above include only the lower one. Including both [electronic levels](../../molecules.md#electronic-levels) increases the
reactant partition function and lowers the rate constant by 27 % at 200 K and 47 % at 2000 K.
The programs agree on this factor within 0.005 %.

### CCSD(T) energies

In a [dual-level calculation](../../dual-level.md) the Hartree-Fock path is kept and its
energies are corrected at a higher level. We used CCSD(T)/6-31G(d) for the reactants, products
and saddle point, and for four more points on the path (s = −1, −0.4, 0.4 and 1 bohr). This
lowers the energy at the Hartree-Fock saddle point from 26.6 to 11.0 kcal/mol. The corrected
energy does not peak there, however, but 0.19 bohr earlier on the path, at 12.9 kcal/mol,
and both programs place the dividing surface of conventional TST at this maximum.

| Coordinates | TST (%) | CVT (%) | κ(ZCT) (%) | κ(SCT) (%) |
|---|---|---|---|---|
| Cartesian | 0.16 | 0.34 | 0.61 | 1.05 |
| Automatic internal | 1.70 | 0.92 | 13.22 | 15.26 |
| Automatic internal, same bend formula and energy curve | 0.01 | 0.02 | 0.13 | 0.69 |

*Largest differences between PyVTST and Polyrate from 200 to 2000 K; κ is for the variational
rate constant. In the last row a test version of PyVTST uses the Polyrate formula for the
linear bend and the energy curve printed by Polyrate.*

In Cartesian coordinates the programs agree as released, except for the TST rate constant
below 300 K, which is just above our limit of 0.1 %. In the automatic internal coordinates
the differences are those of the linear bend ([explanation](#oh-h2-difference-1)). When
conventional TST is combined with tunneling, however, the two programs differ by a large
factor ([explanation](#oh-h2-difference-2)).

### Other coordinate systems

The results above use the automatic internal coordinates of PyVTST. We repeated the
comparison in two coordinate systems without a linear bend:

| Coordinates | Points with an imaginary frequency (of 631) | CVT (%) | κ(ZCT) (%) | κ(SCT) (%) | κ(SCT) at 200 K, PyVTST |
|---|---|---|---|---|---|
| With a linear bend (automatic) | 0 | 1.21 | 23.60 | 25.85 | 2.145 × 10¹¹ |
| With an angle and a torsion | 295 | 0.02 | 0.03 | 0.14 | 5.621 × 10¹¹ |
| Cartesian | 518 | 0.05 | 0.04 | 1.66 | 7.526 × 10¹² |

*Percentages are the largest differences between the programs from 200 to 2000 K. The first
row repeats the results above.*

Without the linear bend the programs agree within our limits, although a vibration has an
imaginary frequency at about half of the path points, or more. Both programs give such a
vibration a zero-point energy of [zero](#diff-imaginary-frequencies). This rule has no
rigorous basis, and the Polyrate manual warns that results from such a path may be wrong. The
table shows why: at 200 K, κ(SCT) varies by a factor of 35 between the three coordinate
systems. The automatic coordinates give no imaginary frequency for this reaction, which is
why we use them.

## Final PyVTST results

Results with the default settings of PyVTST:

| T (K) | s\* (bohr) | k, no tunneling (CVT) | κ(ZCT) | k(ZCT) | κ(SCT) | k(SCT) |
|---|---|---|---|---|---|---|
| 200 | −0.0112 | 1.012 × 10⁻³⁹ | 6.325 × 10⁸ | 6.398 × 10⁻³¹ | 2.145 × 10¹¹ | 2.170 × 10⁻²⁸ |
| 250 | −0.0113 | 5.105 × 10⁻³⁴ | 3.278 × 10⁵ | 1.674 × 10⁻²⁸ | 3.827 × 10⁷ | 1.954 × 10⁻²⁶ |
| 300 | −0.0115 | 3.187 × 10⁻³⁰ | 4579 | 1.460 × 10⁻²⁶ | 2.232 × 10⁵ | 7.115 × 10⁻²⁵ |
| 400 | −0.0121 | 1.760 × 10⁻²⁵ | 66.56 | 1.172 × 10⁻²³ | 902.9 | 1.589 × 10⁻²² |
| 500 | −0.0129 | 1.256 × 10⁻²² | 11.69 | 1.468 × 10⁻²¹ | 65.54 | 8.229 × 10⁻²¹ |
| 700 | −0.0151 | 2.476 × 10⁻¹⁹ | 3.209 | 7.946 × 10⁻¹⁹ | 7.377 | 1.827 × 10⁻¹⁸ |
| 1000 | −0.0193 | 8.636 × 10⁻¹⁷ | 1.737 | 1.500 × 10⁻¹⁶ | 2.539 | 2.193 × 10⁻¹⁶ |
| 1500 | −0.0275 | 1.071 × 10⁻¹⁴ | 1.265 | 1.355 × 10⁻¹⁴ | 1.485 | 1.591 × 10⁻¹⁴ |
| 2000 | −0.0367 | 1.447 × 10⁻¹³ | 1.128 | 1.633 × 10⁻¹³ | 1.233 | 1.784 × 10⁻¹³ |

The variational transition state (s\*) stays very close to the saddle point at s = 0, on the
reactant side.

```{important}
The low-temperature transmission coefficients depend strongly on the coordinates chosen for
the vibrations, far more than on the program. In a dual-level calculation whose energy
maximum moves away from the saddle point, use CVT instead of TST, and add high-level points
near the maximum until the rate constant no longer changes.
```

## Limits of this comparison

The reaction path was calculated by PyVTST and only read by Polyrate, and the CCSD(T) energies
are the same in both programs, so neither is tested. The path ends 0.10 kcal/mol above the
products, which PyVTST reports in a warning. As a result κ is slightly too small at low
temperature; we did not repeat the calculation with a longer path.

## Repeating the calculation

### With PyVTST

Install PyVTST with the `pyscf`, `geometric` and `hdf5` extras
([installation](../../install.md)) and take `oh-h2.toml` from the
[input files](../input-files.md) page.

Then run

```bash
pyvtst oh-h2.toml
```

The file `oh-h2.out` contains the values listed under
[Final PyVTST results](#final-pyvtst-results) and the µVT rate constants.

The other calculations on this page need small changes to the file. For Cartesian
coordinates, add `coordinates = "cartesian"` below `s_max`. For the angle and torsion, add
this line in the same place:

  ```toml
  internals = [["bond", 0, 1], ["bond", 0, 2], ["bond", 2, 3], ["angle", 1, 0, 2], ["angle", 0, 2, 3], ["torsion", 1, 0, 2, 3]]
  ```

To include both states of OH, add `electronic_levels = [[2, 0.0], [2, 139.21]]` to the
reactant OH. For the CCSD(T) energies, add a
[`[high_level]` table](../../inputfile.md#high_level) with the method `CCSD(T)`, and
`high_level_points = [-1.0, -0.4, 0.4, 1.0]` to each job. The output then gives the position
of the TST dividing surface, and the column `k_TST` of each job is the rate constant there.

### With Polyrate

[Our Polyrate input files](../input-files.md) can be downloaded. They follow the
[settings for H + H₂](h-h2.md#with-polyrate), with these changes:

| Section | Setting | Meaning |
|---|---|---|
| `*react1`, `*react2` | `species linrp` | OH and H₂ are linear |
| `*prod1`, `*prod2` | `species nonlinrp`, `species atomic` | the products are H₂O and H |
| `*start` | `species nonlints`, no `linaxis` | the transition state is not linear |
| `*path` | `slm -2.5`, `slp 3.8` | same ends of the path as in PyVTST |
| `*path` | `coord curv3`, with `1-2 1-3 3-4 2-1-3 1=3=4` in `intdef` | automatic internal coordinates of PyVTST |
| | `coord curv3`, with `1-2 1-3 3-4 2-1-3 1-3-4 2-1-3-4` in `intdef` | an angle and a torsion in place of the linear bend |
| `*rate` | `sigmaf 2`, `sigmar 2` | symmetry numbers of H₂ and H₂O |
| `*rate` | `muvt`, with `slower -1.0` and `supper 1.0` in `muvtopt` | µVT; with the torsion, use `supper 0.29`, because it stops at frequencies near zero |

### Technical details

| | |
|---|---|
| Programs | PyVTST 0.3.0 with the [later changes](#validation-changes), PySCF 2.14.0, Polyrate 2023 (2023-08-31), unmodified |
| Path | Page-McIver method, −2.5 to 3.8 bohr, step 0.01 bohr, scaling mass 1 amu, Hessian at each point |
| Internal coordinates | three bonds, one angle and one linear bend (selected automatically) |
| Symmetry numbers | 2 for H₂ and H₂O, 1 for OH and for the transition state |
| Limits for agreement, fixed in advance | 0.1 % for TST, 0.5 % for CVT and µVT, 2 % for tunneling (5 % below 300 K) |

The published version 0.3.0 has none of these changes. Without the path correction, κ(SCT) is up to 3 %
smaller for this reaction.

## References

R. Meana-Pañeda *et al.*, Polyrate 2023: A computer program for the calculation of
chemical reaction rates for polyatomics. New version announcement, *Comput. Phys.
Commun.* 294, 108933 (2024);
[doi:10.1016/j.cpc.2023.108933](https://doi.org/10.1016/j.cpc.2023.108933).
