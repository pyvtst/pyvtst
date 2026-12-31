# H + CH₄ → H₂ + CH₃

Hydrogen abstraction from methane involves six atoms and twelve vibrations at the transition
state, which makes it a more demanding test than [H + H₂](h-h2.md). We also calculate the
reverse reaction, CH₃ + H₂ → CH₄ + H. The ratio of the two rate constants must equal the
equilibrium constant, a check that needs no second program.

PyVTST and [Polyrate 2023](#references) again use the same energies and the same reaction path.

## Summary

| Quantity | Largest difference | Result |
|---|---|---|
| Conventional rate constant (TST) | 0.04 % | agrees |
| Variational rate constant (CVT) | 0.04 % | agrees |
| Microcanonical rate constant (µVT) | 0.48 % | agrees |
| Transmission coefficient, ZCT | 0.02 % | agrees |
| Transmission coefficient, SCT | 0.2 % | agrees |
| Forward and reverse rate constants against the equilibrium constant | 0.005 % | agrees |

*Largest difference between PyVTST and Polyrate from 200 to 2000 K, in both directions and in internal coordinates, the PyVTST default. For the equilibrium constant the entry is the largest deviation of the ratio of the rate constants from K in either program.*

The programs agree as they are; no adjustment was needed. They also agree in
[Cartesian coordinates](#h-ch4-cartesian), which we do not recommend for this reaction, apart
from one µVT value just above the limit. [Details](#diff-muvt-grid)

## The reaction

| | H + CH₄ | CH₃ + H₂ |
|---|---|---|
| Barrier height (kcal/mol) | 25.2 | 20.5 |
| Barrier height with zero-point energy (kcal/mol) | 23.5 | 22.7 |
| Equivalent paths | 4 | 4 |

*Level of theory: HF/6-31G(d).*

The transition state has C3v symmetry, with C···H···H on the threefold axis. The imaginary
frequency is 2243i cm⁻¹, and the softest vibrations are the two C···H···H bends at 610 cm⁻¹.

The reaction is endothermic by 4.7 kcal/mol, but only by 0.8 kcal/mol once zero-point energy is
included, because CH₄ loses a stiff C–H stretch and the associated bends.

The Hartree-Fock barrier is much too high, so the rate constants should not be compared with
experiment.

## Results

Rate constants are in cm³ molecule⁻¹ s⁻¹, and all differences are relative to Polyrate. The
results in this section are for internal coordinates, in which every frequency on the path is
real.

### Conventional transition state theory

The tables list the [conventional](../../tst.md) (TST) and
[canonical variational](../../cvt.md) (CVT) rate constants for each direction.

#### H + CH₄ → H₂ + CH₃

| T (K) | TST, PyVTST | TST, Polyrate | Difference (%) | CVT, PyVTST | CVT, Polyrate | Difference (%) |
|---|---|---|---|---|---|---|
| 200 | 2.213 × 10⁻³⁶ | 2.214 × 10⁻³⁶ | 0.03 | 2.182 × 10⁻³⁶ | 2.183 × 10⁻³⁶ | 0.04 |
| 250 | 2.763 × 10⁻³¹ | 2.763 × 10⁻³¹ | 0.03 | 2.732 × 10⁻³¹ | 2.733 × 10⁻³¹ | 0.03 |
| 300 | 6.983 × 10⁻²⁸ | 6.984 × 10⁻²⁸ | 0.02 | 6.920 × 10⁻²⁸ | 6.922 × 10⁻²⁸ | 0.02 |
| 400 | 1.312 × 10⁻²³ | 1.312 × 10⁻²³ | 0.02 | 1.304 × 10⁻²³ | 1.304 × 10⁻²³ | 0.02 |
| 500 | 5.123 × 10⁻²¹ | 5.124 × 10⁻²¹ | 0.01 | 5.100 × 10⁻²¹ | 5.100 × 10⁻²¹ | 0.01 |
| 700 | 5.402 × 10⁻¹⁸ | 5.402 × 10⁻¹⁸ | 0.01 | 5.386 × 10⁻¹⁸ | 5.387 × 10⁻¹⁸ | 0.01 |
| 1000 | 1.235 × 10⁻¹⁵ | 1.235 × 10⁻¹⁵ | 0.01 | 1.233 × 10⁻¹⁵ | 1.233 × 10⁻¹⁵ | 0.00 |
| 1500 | 1.103 × 10⁻¹³ | 1.103 × 10⁻¹³ | 0.00 | 1.101 × 10⁻¹³ | 1.101 × 10⁻¹³ | 0.01 |
| 2000 | 1.230 × 10⁻¹² | 1.230 × 10⁻¹² | 0.01 | 1.228 × 10⁻¹² | 1.228 × 10⁻¹² | 0.00 |

#### CH₃ + H₂ → CH₄ + H

| T (K) | TST, PyVTST | TST, Polyrate | Difference (%) | CVT, PyVTST | CVT, Polyrate | Difference (%) |
|---|---|---|---|---|---|---|
| 200 | 4.615 × 10⁻³⁶ | 4.617 × 10⁻³⁶ | 0.03 | 4.551 × 10⁻³⁶ | 4.552 × 10⁻³⁶ | 0.03 |
| 250 | 2.857 × 10⁻³¹ | 2.858 × 10⁻³¹ | 0.03 | 2.825 × 10⁻³¹ | 2.826 × 10⁻³¹ | 0.03 |
| 300 | 4.267 × 10⁻²⁸ | 4.268 × 10⁻²⁸ | 0.02 | 4.229 × 10⁻²⁸ | 4.230 × 10⁻²⁸ | 0.02 |
| 400 | 3.748 × 10⁻²⁴ | 3.749 × 10⁻²⁴ | 0.02 | 3.725 × 10⁻²⁴ | 3.725 × 10⁻²⁴ | 0.02 |
| 500 | 8.570 × 10⁻²² | 8.571 × 10⁻²² | 0.01 | 8.530 × 10⁻²² | 8.531 × 10⁻²² | 0.01 |
| 700 | 4.456 × 10⁻¹⁹ | 4.456 × 10⁻¹⁹ | 0.01 | 4.443 × 10⁻¹⁹ | 4.443 × 10⁻¹⁹ | 0.01 |
| 1000 | 5.669 × 10⁻¹⁷ | 5.670 × 10⁻¹⁷ | 0.01 | 5.659 × 10⁻¹⁷ | 5.659 × 10⁻¹⁷ | 0.01 |
| 1500 | 3.302 × 10⁻¹⁵ | 3.302 × 10⁻¹⁵ | 0.01 | 3.298 × 10⁻¹⁵ | 3.298 × 10⁻¹⁵ | 0.00 |
| 2000 | 3.166 × 10⁻¹⁴ | 3.166 × 10⁻¹⁴ | 0.00 | 3.162 × 10⁻¹⁴ | 3.162 × 10⁻¹⁴ | 0.00 |

The TST rate constants agree within 0.04 % in both directions.

### Variational transition state theory

The CVT rate constants in the two tables above also agree within 0.04 %. The variational
transition state lies only 0.01 bohr from the saddle point, on the CH₃ + H₂ side, and CVT
lowers the rate constant by at most 1.4 %. The two programs find the same position within
0.0001 bohr.

#### Microcanonical theory

Microcanonical variational theory (µVT) optimizes the dividing surface for each energy instead
of each temperature.

| T (K) | H + CH₄, PyVTST | H + CH₄, Polyrate | Difference (%) | CH₃ + H₂, PyVTST | CH₃ + H₂, Polyrate | Difference (%) |
|---|---|---|---|---|---|---|
| 200 | 2.182 × 10⁻³⁶ | 2.175 × 10⁻³⁶ | 0.31 | 4.551 × 10⁻³⁶ | 4.536 × 10⁻³⁶ | 0.31 |
| 250 | 2.732 × 10⁻³¹ | 2.725 × 10⁻³¹ | 0.27 | 2.825 × 10⁻³¹ | 2.818 × 10⁻³¹ | 0.27 |
| 300 | 6.920 × 10⁻²⁸ | 6.915 × 10⁻²⁸ | 0.08 | 4.229 × 10⁻²⁸ | 4.226 × 10⁻²⁸ | 0.08 |
| 400 | 1.303 × 10⁻²³ | 1.304 × 10⁻²³ | 0.04 | 3.724 × 10⁻²⁴ | 3.726 × 10⁻²⁴ | 0.03 |
| 500 | 5.099 × 10⁻²¹ | 5.075 × 10⁻²¹ | 0.48 | 8.529 × 10⁻²² | 8.488 × 10⁻²² | 0.48 |
| 700 | 5.386 × 10⁻¹⁸ | 5.367 × 10⁻¹⁸ | 0.35 | 4.443 × 10⁻¹⁹ | 4.427 × 10⁻¹⁹ | 0.35 |
| 1000 | 1.233 × 10⁻¹⁵ | 1.228 × 10⁻¹⁵ | 0.36 | 5.659 × 10⁻¹⁷ | 5.639 × 10⁻¹⁷ | 0.36 |
| 1500 | 1.101 × 10⁻¹³ | 1.100 × 10⁻¹³ | 0.11 | 3.298 × 10⁻¹⁵ | 3.294 × 10⁻¹⁵ | 0.11 |
| 2000 | 1.228 × 10⁻¹² | 1.228 × 10⁻¹² | 0.05 | 3.162 × 10⁻¹⁴ | 3.161 × 10⁻¹⁴ | 0.05 |

The differences are larger than for CVT and remain below our limit of 0.5 %.

### Tunneling

The [transmission coefficient](../../tunneling.md) κ is calculated along the reaction path in
the zero-curvature approximation (ZCT), and with corner cutting on the curved path in the
small-curvature approximation (SCT).

| T (K) | ZCT, PyVTST | ZCT, Polyrate | Difference (%) | SCT, PyVTST | SCT, Polyrate | Difference (%) |
|---|---|---|---|---|---|---|
| 200 | 2.155 × 10⁵ | 2.155 × 10⁵ | 0.01 | 3.361 × 10⁷ | 3.356 × 10⁷ | 0.15 |
| 250 | 934.3 | 934.2 | 0.01 | 4.396 × 10⁴ | 4.388 × 10⁴ | 0.19 |
| 300 | 58.63 | 58.63 | 0.01 | 1088 | 1086 | 0.17 |
| 400 | 6.424 | 6.424 | 0.00 | 33.94 | 33.90 | 0.13 |
| 500 | 2.960 | 2.960 | 0.00 | 8.286 | 8.278 | 0.10 |
| 700 | 1.676 | 1.676 | 0.00 | 2.771 | 2.769 | 0.06 |
| 1000 | 1.278 | 1.278 | 0.00 | 1.625 | 1.624 | 0.03 |
| 1500 | 1.113 | 1.113 | 0.01 | 1.237 | 1.237 | 0.02 |
| 2000 | 1.062 | 1.062 | 0.00 | 1.126 | 1.126 | 0.01 |

*κ for the variational rate constant of H + CH₄.*

The reverse reaction passes through the same barrier and has the same κ. Path curvature
raises the transmission coefficient 156-fold at 200 K, so this is a meaningful test of SCT.

```{raw} html
:file: ../../../_generated/figures/h_ch4_kappa.html
```

*Transmission coefficients from PyVTST (lines) and Polyrate (circles).*

The vibrational frequencies agree as well: at 557 points along the path the largest difference
is 0.006 cm⁻¹. This includes the C···H···H bends, for which the three atoms stay exactly
collinear along the whole path.

## Additional tests

### Forward and reverse rate constants

Detailed balance requires the ratio of the forward and reverse rate constants to equal the
equilibrium constant K. We calculated K from the partition functions of CH₄, H, CH₃ and H₂,
without reference to the transition state.

| T (K) | K | k(H + CH₄) / k(CH₃ + H₂), PyVTST | k(H + CH₄) / k(CH₃ + H₂), Polyrate |
|---|---|---|---|
| 200 | 0.4795 | 0.4795 | 0.4796 |
| 250 | 0.9671 | 0.9671 | 0.9671 |
| 300 | 1.636 | 1.636 | 1.636 |
| 400 | 3.500 | 3.500 | 3.500 |
| 500 | 5.979 | 5.979 | 5.979 |
| 700 | 12.12 | 12.12 | 12.12 |
| 1000 | 21.78 | 21.78 | 21.78 |
| 1500 | 33.39 | 33.39 | 33.40 |
| 2000 | 38.84 | 38.84 | 38.84 |

*Rate constants are CVT with SCT tunneling.*

PyVTST reproduces K to all digits shown, and Polyrate within 0.005 %.

```{raw} html
:file: ../../../_generated/figures/h_ch4_rates.html
```

*Rate constants (CVT with SCT) in both directions from PyVTST (lines) and Polyrate (circles).*

(h-ch4-cartesian)=
### Cartesian coordinates

The comparison was repeated in Cartesian coordinates. There two bends become imaginary on the
H + CH₄ side, at 168 of the 561 path points, and both programs set the zero-point energy of
such a bend to [zero](#diff-imaginary-frequencies).

| T (K) | PyVTST | Polyrate | Difference (%) | PyVTST, internal coordinates |
|---|---|---|---|---|
| 200 | 3.810 × 10⁸ | 3.804 × 10⁸ | 0.16 | 3.361 × 10⁷ |
| 250 | 3.103 × 10⁵ | 3.100 × 10⁵ | 0.08 | 4.396 × 10⁴ |
| 300 | 5206 | 5205 | 0.02 | 1088 |
| 400 | 90.87 | 90.85 | 0.03 | 33.94 |
| 500 | 15.69 | 15.68 | 0.06 | 8.286 |
| 700 | 3.815 | 3.813 | 0.06 | 2.771 |
| 1000 | 1.894 | 1.893 | 0.04 | 1.625 |
| 1500 | 1.322 | 1.322 | 0.02 | 1.237 |
| 2000 | 1.168 | 1.168 | 0.01 | 1.126 |

*κ(SCT) for the variational rate constant of H + CH₄. The last column is given for reference.*

The programs agree within 0.18 % for ZCT and 0.16 % for SCT, and within 0.04 % for TST and
CVT. The values themselves are a different matter. At 200 K, κ(SCT) is 11 times larger
than in internal coordinates, because a zero-point energy of zero for the two bends makes the
barrier too thin. PyVTST prints a warning for such a path, and the Polyrate manual advises
the same: use curvilinear coordinates, and treat results from a path with imaginary
frequencies as unreliable. Internal coordinates give no imaginary frequency for this
reaction, which is why we use them.

## Final PyVTST results

Results for H + CH₄ with the default settings of PyVTST:

| T (K) | s\* (bohr) | k, no tunneling (CVT) | κ(ZCT) | k(ZCT) | κ(SCT) | k(SCT) |
|---|---|---|---|---|---|---|
| 200 | 0.0109 | 2.182 × 10⁻³⁶ | 2.155 × 10⁵ | 4.703 × 10⁻³¹ | 3.361 × 10⁷ | 7.335 × 10⁻²⁹ |
| 250 | 0.0108 | 2.732 × 10⁻³¹ | 934.3 | 2.553 × 10⁻²⁸ | 4.396 × 10⁴ | 1.201 × 10⁻²⁶ |
| 300 | 0.0106 | 6.920 × 10⁻²⁸ | 58.63 | 4.057 × 10⁻²⁶ | 1088 | 7.528 × 10⁻²⁵ |
| 400 | 0.0102 | 1.304 × 10⁻²³ | 6.424 | 8.374 × 10⁻²³ | 33.94 | 4.424 × 10⁻²² |
| 500 | 0.0097 | 5.100 × 10⁻²¹ | 2.960 | 1.510 × 10⁻²⁰ | 8.286 | 4.225 × 10⁻²⁰ |
| 700 | 0.0089 | 5.386 × 10⁻¹⁸ | 1.676 | 9.028 × 10⁻¹⁸ | 2.771 | 1.493 × 10⁻¹⁷ |
| 1000 | 0.0083 | 1.233 × 10⁻¹⁵ | 1.278 | 1.575 × 10⁻¹⁵ | 1.625 | 2.003 × 10⁻¹⁵ |
| 1500 | 0.0082 | 1.101 × 10⁻¹³ | 1.113 | 1.226 × 10⁻¹³ | 1.237 | 1.362 × 10⁻¹³ |
| 2000 | 0.0089 | 1.228 × 10⁻¹² | 1.062 | 1.304 × 10⁻¹² | 1.126 | 1.383 × 10⁻¹² |

For CH₃ + H₂ the values of κ are the same and s\* has the opposite sign:

| T (K) | k, no tunneling (CVT) | k(ZCT) | k(SCT) |
|---|---|---|---|
| 200 | 4.551 × 10⁻³⁶ | 9.808 × 10⁻³¹ | 1.530 × 10⁻²⁸ |
| 250 | 2.825 × 10⁻³¹ | 2.640 × 10⁻²⁸ | 1.242 × 10⁻²⁶ |
| 300 | 4.229 × 10⁻²⁸ | 2.480 × 10⁻²⁶ | 4.601 × 10⁻²⁵ |
| 400 | 3.725 × 10⁻²⁴ | 2.393 × 10⁻²³ | 1.264 × 10⁻²² |
| 500 | 8.530 × 10⁻²² | 2.525 × 10⁻²¹ | 7.067 × 10⁻²¹ |
| 700 | 4.443 × 10⁻¹⁹ | 7.447 × 10⁻¹⁹ | 1.231 × 10⁻¹⁸ |
| 1000 | 5.659 × 10⁻¹⁷ | 7.231 × 10⁻¹⁷ | 9.194 × 10⁻¹⁷ |
| 1500 | 3.298 × 10⁻¹⁵ | 3.671 × 10⁻¹⁵ | 4.079 × 10⁻¹⁵ |
| 2000 | 3.162 × 10⁻¹⁴ | 3.358 × 10⁻¹⁴ | 3.562 × 10⁻¹⁴ |

```{important}
Cartesian coordinates should not be used for this reaction. The two programs agree there,
but κ(SCT) at 200 K is 11 times larger than in internal coordinates.
```

## Limits of this comparison

The reaction path was calculated by PyVTST and only read by Polyrate, so it is not tested, and
the shared Hartree-Fock energies mean that nothing can be concluded about agreement with
experiment. Because C···H···H is exactly linear, this reaction does not probe nearly linear
angles either; [OH + H₂](oh-h2.md) does.

## Repeating the calculation

### With PyVTST

Install PyVTST with the `pyscf`, `geometric` and `hdf5` extras
([installation](../../install.md)) and take `h-ch4.toml` from the
[input files](../input-files.md) page.

Then run

```bash
pyvtst h-ch4.toml
```

This takes about 5 minutes on a laptop. The file `h-ch4.out` contains the values in the first
table under [Final PyVTST results](#final-pyvtst-results). PyVTST warns that the path ends
1.01 kcal/mol above the products. This has no practical effect: shortening the path by another
1.2 bohr changes κ by less than 0.03 %.

An input file covers one direction. For the reverse reaction, copy the file to `ch3-h2.toml`
and make these changes:

1. Rename `[reactants.r1]` and `[reactants.r2]` to `[products.p1]` and `[products.p2]`, and the
   original product tables to `[reactants.r1]` and `[reactants.r2]`.
2. Set `s_min = -3.6` and `s_max = 2.0`.
3. Change the title, but keep the same `store`, so that the energies already calculated are
   reused.

For Cartesian coordinates, add this line below `s_max` and run the file again:

```toml
coordinates = "cartesian"
```

### With Polyrate

[Our Polyrate input files](../input-files.md) can be downloaded. They follow the
[settings for H + H₂](h-h2.md#with-polyrate), with these changes:

| Section | Setting | Meaning |
|---|---|---|
| `*react1`, `*react2` | `species nonlinrp`, `species atomic` | the reactants are CH₄ and H |
| `*prod1`, `*prod2` | `species nonlinrp`, `species linrp` | the products are CH₃ and H₂ |
| `*start` | `species nonlints`, without `linaxis` | the transition state is not linear |
| `*start` | `demin 2.0` | include high energies in µVT |
| `*path` | `slm -2.0`, `slp 3.6` | same ends of the path as in PyVTST |
| `*path` | `coord curv3`, with the coordinates below in `intdef` | internal coordinates |
| `*rate` | `sigmaf 4`, `sigmar 4` | four equivalent paths in each direction |
| `*rate` | `muvt`, with `egrid 1.0`, `slower -1.0`, `supper 1.0` in `muvtopt` | microcanonical theory |

The internal coordinates are

```text
1-2 1-3 1-4 1-5 2-6
2-1-3 2-1-4 2-1-5 3-1-4 3-1-5
4-1-5 1=2=6
```

The `demin` setting is important. With the default value Polyrate omits high energies, and the
µVT rate constant at 2000 K is wrong by 12 %. In Cartesian coordinates, also set
`slower -0.31`, because Polyrate stops when the µVT search meets a frequency near zero.

For the reverse reaction, exchange reactants and products and use `slm -3.6` and `slp 2.0`. We
ran each direction separately.

### Technical details

| | |
|---|---|
| Programs | PyVTST 0.3.0 with the [later changes](#validation-changes), PySCF 2.14.0, Polyrate 2023 (2023-08-31), unmodified |
| Path | Page-McIver method, −2 to 3.6 bohr, step 0.01 bohr, scaling mass 1 amu, Hessian at each point |
| Internal coordinates | five bonds, six angles and one linear bend (selected automatically) |
| Symmetry numbers | 12 for CH₄, 6 for CH₃, 2 for H₂ and 3 for the transition state |
| Limits for agreement, fixed in advance | 0.1 % for TST, 0.5 % for CVT and µVT, 2 % for tunneling (5 % below 300 K) |

The published version 0.3.0 does not have the path correction, and its κ(SCT) is up to 9 %
smaller for this reaction.

## References

R. Meana-Pañeda *et al.*, Polyrate 2023: A computer program for the calculation of
chemical reaction rates for polyatomics. New version announcement, *Comput. Phys.
Commun.* 294, 108933 (2024);
[doi:10.1016/j.cpc.2023.108933](https://doi.org/10.1016/j.cpc.2023.108933).
