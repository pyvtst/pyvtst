# HCN → HNC

In the isomerization of hydrogen cyanide to hydrogen isocyanide, the hydrogen atom migrates
from carbon to nitrogen through a bent transition state. It is the only unimolecular
reaction in this set.

As for [H + H₂](h-h2.md), PyVTST and [Polyrate 2023](#references) use the same energies and
the same reaction path.

## Summary

| Quantity | Largest difference | Result |
|---|---|---|
| Conventional rate constant (TST) | 0.07 % | agrees |
| Variational rate constant (CVT) | 0.07 % | agrees |
| Microcanonical rate constant (µVT) | 0.29 % | agrees |
| Transmission coefficient, ZCT | 0.02 % | agrees |
| Transmission coefficient, SCT | 0.09 % | agrees |
| Cartesian coordinates, all quantities | 0.29 % | agrees |

*Largest difference between PyVTST and Polyrate from 200 to 2000 K, in the automatic internal coordinates of PyVTST unless stated otherwise. The programs agree as they are; no adjustment was needed.*

## The reaction

| | HCN | Transition state | HNC |
|---|---|---|---|
| Energy (kcal/mol) | 0 | 52.2 | 12.6 |
| Energy with zero-point energy (kcal/mol) | 0 | 48.2 | 12.0 |
| Reaction coordinate (cm⁻¹) | | 1227i | |
| Bend, doubly degenerate (cm⁻¹) | 888 | | 533 |
| C–N stretch (cm⁻¹) | 2437 | 2239 | 2309 |
| C–H or N–H stretch (cm⁻¹) | 3678 | 2858 | 4091 |

*Level of theory: HF/6-31G(d).*

At the transition state the hydrogen atom sits beside the C–N bond, 1.16 Å from carbon and
1.45 Å from nitrogen, with an H–C–N angle of 77°. HCN and HNC are linear, but the bent
transition state has only three vibrations and no degenerate bend, which was the source of
the discrepancy in H + H₂.

The Hartree-Fock barrier is not accurate, so these rate constants should not be compared
with experiment.

```{raw} html
:file: ../../../_generated/figures/hcn_profile.html
```

*Energy along the reaction path, relative to HCN without zero-point energy. The upper curve
includes the zero-point energy; circles are Polyrate values.*

## Results

Rate constants are in s⁻¹, and all differences are relative to Polyrate.

### Conventional transition state theory

| T (K) | PyVTST | Polyrate | Difference (%) |
|---|---|---|---|
| 200 | 4.730 × 10⁻⁴⁰ | 4.733 × 10⁻⁴⁰ | 0.07 |
| 250 | 2.202 × 10⁻²⁹ | 2.203 × 10⁻²⁹ | 0.06 |
| 300 | 2.965 × 10⁻²² | 2.967 × 10⁻²² | 0.05 |
| 400 | 2.556 × 10⁻¹³ | 2.557 × 10⁻¹³ | 0.03 |
| 500 | 6.062 × 10⁻⁸ | 6.063 × 10⁻⁸ | 0.03 |
| 700 | 8.639 × 10⁻² | 8.641 × 10⁻² | 0.02 |
| 1000 | 3.597 × 10³ | 3.598 × 10³ | 0.02 |
| 1500 | 1.399 × 10⁷ | 1.399 × 10⁷ | 0.01 |
| 2000 | 8.604 × 10⁸ | 8.605 × 10⁸ | 0.01 |

[Conventional theory](../../tst.md) (TST) uses only stationary points, and the programs agree.

### Variational transition state theory

[Canonical variational theory](../../cvt.md) (CVT) places the dividing surface at the
position s\* where the rate constant is lowest:

| T (K) | s\*, PyVTST (bohr) | s\*, Polyrate (bohr) | k, PyVTST | k, Polyrate | Difference in k (%) |
|---|---|---|---|---|---|
| 200 | −0.0174 | −0.0174 | 4.667 × 10⁻⁴⁰ | 4.670 × 10⁻⁴⁰ | 0.07 |
| 250 | −0.0173 | −0.0173 | 2.179 × 10⁻²⁹ | 2.180 × 10⁻²⁹ | 0.06 |
| 300 | −0.0173 | −0.0173 | 2.939 × 10⁻²² | 2.941 × 10⁻²² | 0.05 |
| 400 | −0.0172 | −0.0172 | 2.540 × 10⁻¹³ | 2.541 × 10⁻¹³ | 0.04 |
| 500 | −0.0170 | −0.0170 | 6.031 × 10⁻⁸ | 6.033 × 10⁻⁸ | 0.03 |
| 700 | −0.0169 | −0.0169 | 8.608 × 10⁻² | 8.610 × 10⁻² | 0.02 |
| 1000 | −0.0170 | −0.0170 | 3.588 × 10³ | 3.589 × 10³ | 0.01 |
| 1500 | −0.0182 | −0.0182 | 1.396 × 10⁷ | 1.396 × 10⁷ | 0.01 |
| 2000 | −0.0205 | −0.0205 | 8.588 × 10⁸ | 8.589 × 10⁸ | 0.01 |

Microcanonical variational theory (µVT) optimizes the dividing surface for each energy
instead of each temperature:

| T (K) | PyVTST | Polyrate | Difference (%) |
|---|---|---|---|
| 200 | 4.667 × 10⁻⁴⁰ | 4.653 × 10⁻⁴⁰ | 0.29 |
| 250 | 2.179 × 10⁻²⁹ | 2.175 × 10⁻²⁹ | 0.19 |
| 300 | 2.939 × 10⁻²² | 2.935 × 10⁻²² | 0.15 |
| 400 | 2.540 × 10⁻¹³ | 2.535 × 10⁻¹³ | 0.19 |
| 500 | 6.031 × 10⁻⁸ | 6.024 × 10⁻⁸ | 0.10 |
| 700 | 8.608 × 10⁻² | 8.601 × 10⁻² | 0.08 |
| 1000 | 3.588 × 10³ | 3.589 × 10³ | 0.02 |
| 1500 | 1.396 × 10⁷ | 1.397 × 10⁷ | 0.03 |
| 2000 | 8.587 × 10⁸ | 8.589 × 10⁸ | 0.03 |

### Tunneling

The table compares the [transmission coefficients](../../tunneling.md) κ for the variational
rate constant. ZCT follows the reaction path, while SCT also accounts for its curvature,
which could not be tested for H + H₂.

| T (K) | κ(ZCT), PyVTST | κ(ZCT), Polyrate | Difference (%) | κ(SCT), PyVTST | κ(SCT), Polyrate | Difference (%) |
|---|---|---|---|---|---|---|
| 200 | 8684 | 8682 | 0.02 | 4.458 × 10⁴ | 4.460 × 10⁴ | 0.07 |
| 250 | 42.59 | 42.58 | 0.01 | 85.50 | 85.58 | 0.09 |
| 300 | 7.463 | 7.462 | 0.00 | 10.10 | 10.11 | 0.06 |
| 400 | 2.530 | 2.530 | 0.00 | 2.832 | 2.833 | 0.02 |
| 500 | 1.740 | 1.740 | 0.00 | 1.853 | 1.853 | 0.01 |
| 700 | 1.307 | 1.307 | 0.00 | 1.346 | 1.346 | 0.01 |
| 1000 | 1.137 | 1.137 | 0.00 | 1.152 | 1.152 | 0.01 |
| 1500 | 1.058 | 1.058 | 0.00 | 1.064 | 1.064 | 0.00 |
| 2000 | 1.032 | 1.032 | 0.00 | 1.035 | 1.035 | 0.00 |

```{raw} html
:file: ../../../_generated/figures/hcn_rates.html
```

*Variational rate constants with and without SCT tunneling. The Polyrate values (circles)
fall on the PyVTST lines.*

## Additional tests

### Cartesian coordinates

The results above use internal coordinates, the PyVTST default. In Cartesian coordinates the
programs agree equally well, with differences of at most 0.07 % for CVT, 0.29 % for µVT, 0.02 % for ZCT
and 0.08 % for SCT. No point on the path has an
imaginary frequency other than the reaction coordinate in either coordinate system.

## Final PyVTST results

Results with the default settings of PyVTST:

| T (K) | s\* (bohr) | k, no tunneling (CVT) | κ(ZCT) | k(ZCT) | κ(SCT) | k(SCT) |
|---|---|---|---|---|---|---|
| 200 | −0.0174 | 4.667 × 10⁻⁴⁰ | 8684 | 4.053 × 10⁻³⁶ | 4.458 × 10⁴ | 2.080 × 10⁻³⁵ |
| 250 | −0.0173 | 2.179 × 10⁻²⁹ | 42.59 | 9.278 × 10⁻²⁸ | 85.50 | 1.863 × 10⁻²⁷ |
| 300 | −0.0173 | 2.939 × 10⁻²² | 7.463 | 2.194 × 10⁻²¹ | 10.10 | 2.969 × 10⁻²¹ |
| 400 | −0.0172 | 2.540 × 10⁻¹³ | 2.530 | 6.425 × 10⁻¹³ | 2.832 | 7.193 × 10⁻¹³ |
| 500 | −0.0170 | 6.031 × 10⁻⁸ | 1.740 | 1.049 × 10⁻⁷ | 1.853 | 1.117 × 10⁻⁷ |
| 700 | −0.0169 | 8.608 × 10⁻² | 1.307 | 1.125 × 10⁻¹ | 1.346 | 1.158 × 10⁻¹ |
| 1000 | −0.0170 | 3.588 × 10³ | 1.137 | 4.078 × 10³ | 1.152 | 4.134 × 10³ |
| 1500 | −0.0182 | 1.396 × 10⁷ | 1.058 | 1.477 × 10⁷ | 1.064 | 1.486 × 10⁷ |
| 2000 | −0.0205 | 8.588 × 10⁸ | 1.032 | 8.862 × 10⁸ | 1.035 | 8.892 × 10⁸ |

The variational transition state lies slightly on the HCN side of the saddle point
(negative s\*), which lowers the rate constant by only 0.2 to 1.3 % relative to conventional
theory. At 200 K the reaction proceeds almost entirely by tunneling, and SCT raises the rate
constant by a factor of 45 000; at 1000 K the increase is only 15 %. The choice of
coordinates has little effect on κ, which is 5 % larger in Cartesian coordinates at 200 K.

## Limits of this comparison

The reaction path was calculated by PyVTST and only read by Polyrate, so it is not tested.
Since the path has no imaginary frequencies, this reaction also says nothing about how they
are handled; for that, see [OH + CH₄](#oh-ch4-difference-2).

## Repeating the calculation

### With PyVTST

Install PyVTST with the `pyscf`, `geometric` and `hdf5` extras
([installation](../../install.md)) and take `hcn-hnc.toml` from the
[input files](../input-files.md) page.

Then run

```bash
pyvtst hcn-hnc.toml
```

The path has 581 points and takes about 7 minutes on a laptop. The file `hcn-hnc.out`
contains the values listed under [Final PyVTST results](#final-pyvtst-results) and the µVT
rate constants. There should be no warnings.

For Cartesian coordinates, add this line below `s_max` and run the file again:

```toml
coordinates = "cartesian"
```

### With Polyrate

[Our Polyrate input files](../input-files.md) can be downloaded. They follow the
[settings for H + H₂](h-h2.md#with-polyrate), with these changes:

| Section | Setting | Meaning |
|---|---|---|
| `*react1`, `*prod1` | `species linrp` | HCN and HNC are linear; there is no second reactant or product |
| `*start` | `species nonlints`, no `linaxis` | the transition state is bent |
| `*path` | `slm -2.0`, `slp 3.8` | same ends of the path as in PyVTST |
| `*path` | `coord curv3`, with `1-2 2-3 1-2-3` in `intdef` | internal coordinates: two bonds and one angle |
| `*rate` | `muvt`, with `slower -1.0` and `supper 1.0` in `muvtopt` | microcanonical theory |

### Technical details

| | |
|---|---|
| Programs | PyVTST 0.3.0 with the [later changes](#validation-changes), PySCF 2.14.0, Polyrate 2023 (2023-08-31), unmodified |
| Path | Page-McIver method, −2 to 3.8 bohr, step 0.01 bohr, scaling mass 1 amu, Hessian at each point |
| Internal coordinates | the H–C and C–N bonds and the H–C–N angle (selected automatically) |
| Symmetry numbers | 1 for all species |
| Limits for agreement, fixed in advance | 0.1 % for TST, 0.5 % for CVT and µVT, 2 % for tunneling (5 % below 300 K) |

The published version 0.3.0 does not have the path correction, and its κ(SCT) is up to
38 % larger for this reaction.

## References

R. Meana-Pañeda *et al.*, Polyrate 2023: A computer program for the calculation of
chemical reaction rates for polyatomics. New version announcement, *Comput. Phys.
Commun.* 294, 108933 (2024);
[doi:10.1016/j.cpc.2023.108933](https://doi.org/10.1016/j.cpc.2023.108933).
