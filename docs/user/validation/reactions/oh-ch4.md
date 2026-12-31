# OH + CH₄ → CH₃ + H₂O

Reaction with OH removes most of the methane in the atmosphere. With seven atoms and 14
vibrations orthogonal to the reaction path, it is the largest system in this set, and also the
most difficult one: the C–H–O angle is nearly but not exactly linear, and the OH group rotates
almost freely about the C···O axis.

As for [H + H₂](h-h2.md), PyVTST and [Polyrate 2023](#references) use the same energies and the
same reaction path.

## Summary

| Quantity | Largest difference | Result |
|---|---|---|
| Conventional rate constant (TST) | 0.05 % | agrees |
| Variational rate constant (CVT) | 0.35 % | agrees |
| Microcanonical rate constant (µVT) | 0.25 % | agrees |
| Transmission coefficient, ZCT | 0.31 % | agrees (note 1) |
| Transmission coefficient, SCT | 0.91 % | agrees (note 1) |

*Largest difference between PyVTST and Polyrate from 200 to 2000 K, for coordinate set A.*

1. Polyrate describes the bend of the nearly linear C–H–O angle with a formula that is valid
   only at 180°. The table was obtained with the Polyrate procedure for this bend, and the
   Polyrate treatment of small imaginary frequencies, in a test version of PyVTST. The
   released PyVTST differs from Polyrate by up to 4.5 % for κ, and a rotation test supports
   the PyVTST frequencies. [Details](#diff-nearly-linear-angle)

In two other coordinate systems the path has many imaginary frequencies. For set B the
programs still agree. In Cartesian coordinates κ(SCT) differs by up to 6.7 %, because the
programs treat small imaginary frequencies differently.
[Details](#diff-imaginary-frequencies)

## The reaction

| | |
|---|---|
| Barrier height | 31.0 kcal/mol |
| Barrier height with zero-point energy | 29.3 kcal/mol |
| Reaction coordinate at the saddle point | 3171i cm⁻¹ |
| Lowest vibration of the transition state | 46 cm⁻¹ |
| C–H–O angle at the saddle point | 175° |
| C–H–O angle along the path, s = −2 to 2 bohr | 163° to 175° |

*Level of theory: HF/6-31G(d).*

The Hartree-Fock barrier is much too high, so the rate constants should not be compared with
experiment.

The vibrations along the path depend on the coordinates that describe them. We used three
sets:

| Set | Description |
|---|---|
| Set A | bonds, angles, OH rotation, and a *linear bend* for C–H–O |
| Set B | bonds, angles and OH rotation, but no linear bend: H–C–O angles give the position of O |
| Cartesian | x, y and z of each atom |

A linear bend describes three collinear atoms, for which an ordinary valence angle is not
usable.

PyVTST normally builds internal coordinates from the bonds. Here the automatic set is
incomplete, because it contains nothing that describes the rotation of OH about the C···O axis;
torsions along a linear chain of atoms are undefined. PyVTST detects this and stops with a
message, and the coordinates then have to be given in the input file. Set A is the automatic
set with three H–C···O–H torsions added.

## Results

Rate constants are in cm³ molecule⁻¹ s⁻¹ and refer to set A. All differences are relative to
Polyrate.

### Conventional transition state theory

| T (K) | PyVTST | Polyrate | Difference (%) |
|---|---|---|---|
| 200 | 4.734 × 10⁻⁴³ | 4.736 × 10⁻⁴³ | 0.05 |
| 250 | 1.153 × 10⁻³⁶ | 1.154 × 10⁻³⁶ | 0.03 |
| 300 | 2.189 × 10⁻³² | 2.190 × 10⁻³² | 0.03 |
| 400 | 5.479 × 10⁻²⁷ | 5.481 × 10⁻²⁷ | 0.02 |
| 500 | 1.075 × 10⁻²³ | 1.075 × 10⁻²³ | 0.02 |
| 700 | 7.902 × 10⁻²⁰ | 7.903 × 10⁻²⁰ | 0.02 |
| 1000 | 8.724 × 10⁻¹⁷ | 8.725 × 10⁻¹⁷ | 0.01 |
| 1500 | 3.042 × 10⁻¹⁴ | 3.042 × 10⁻¹⁴ | 0.01 |
| 2000 | 7.322 × 10⁻¹³ | 7.323 × 10⁻¹³ | 0.01 |

[Conventional theory](../../tst.md) (TST) uses only stationary points, and the programs agree.

### Variational transition state theory

| T (K) | s\*, PyVTST (bohr) | s\*, Polyrate (bohr) | k, PyVTST | k, Polyrate | Difference in k (%) |
|---|---|---|---|---|---|
| 200 | −0.0069 | −0.0062 | 4.662 × 10⁻⁴³ | 4.679 × 10⁻⁴³ | 0.35 |
| 250 | −0.0062 | −0.0054 | 1.142 × 10⁻³⁶ | 1.145 × 10⁻³⁶ | 0.30 |
| 300 | −0.0055 | −0.0046 | 2.174 × 10⁻³² | 2.181 × 10⁻³² | 0.30 |
| 400 | −0.0043 | −0.0030 | 5.465 × 10⁻²⁷ | 5.473 × 10⁻²⁷ | 0.16 |
| 500 | −0.0033 | −0.0017 | 1.074 × 10⁻²³ | 1.075 × 10⁻²³ | 0.11 |
| 700 | −0.0018 | 0.0005 | 7.900 × 10⁻²⁰ | 7.903 × 10⁻²⁰ | 0.04 |
| 1000 | −0.0002 | 0.0032 | 8.724 × 10⁻¹⁷ | 8.721 × 10⁻¹⁷ | 0.04 |
| 1500 | 0.0016 | 0.0061 | 3.041 × 10⁻¹⁴ | 3.036 × 10⁻¹⁴ | 0.17 |
| 2000 | 0.0033 | 0.0077 | 7.320 × 10⁻¹³ | 7.303 × 10⁻¹³ | 0.23 |

[Canonical variational theory](../../cvt.md) (CVT) places the dividing surface at the position
s\* where the rate constant is lowest; negative s is the OH + CH₄ side. The programs agree
within our limit of 0.5 %.

### Tunneling

ZCT and SCT [transmission coefficients](../../tunneling.md) κ for the variational rate
constant:

| T (K) | κ(ZCT), PyVTST | κ(ZCT), Polyrate | Difference (%) | κ(SCT), PyVTST | κ(SCT), Polyrate | Difference (%) |
|---|---|---|---|---|---|---|
| 200 | 9.461 × 10⁷ | 9.743 × 10⁷ | 2.90 | 5.666 × 10⁹ | 5.512 × 10⁹ | 2.79 |
| 250 | 3.605 × 10⁵ | 3.775 × 10⁵ | 4.51 | 5.314 × 10⁶ | 5.372 × 10⁶ | 1.08 |
| 300 | 1.214 × 10⁴ | 1.269 × 10⁴ | 4.40 | 8.202 × 10⁴ | 8.426 × 10⁴ | 2.65 |
| 400 | 257.5 | 266.3 | 3.30 | 777.3 | 804.4 | 3.36 |
| 500 | 34.73 | 35.54 | 2.29 | 69.16 | 71.29 | 3.00 |
| 700 | 5.668 | 5.727 | 1.03 | 7.648 | 7.788 | 1.80 |
| 1000 | 2.244 | 2.249 | 0.23 | 2.523 | 2.541 | 0.67 |
| 1500 | 1.412 | 1.409 | 0.17 | 1.475 | 1.475 | 0.03 |
| 2000 | 1.208 | 1.206 | 0.22 | 1.236 | 1.235 | 0.10 |

With a light atom crossing a high barrier, tunneling dominates at low temperature. The
differences exceed our limit of 2 % between 300 and 500 K ([explanation](#oh-ch4-difference-1)).

```{raw} html
:file: ../../../_generated/figures/oh_ch4_rates.html
```

*Rate constants with and without tunneling. On this scale the Polyrate values (circles) fall
on the PyVTST lines.*

## Final PyVTST results

PyVTST results with set A and the default settings:

| T (K) | s\* (bohr) | k, no tunneling (CVT) | κ(ZCT) | k(ZCT) | κ(SCT) | k(SCT) |
|---|---|---|---|---|---|---|
| 200 | −0.0069 | 4.662 × 10⁻⁴³ | 9.461 × 10⁷ | 4.411 × 10⁻³⁵ | 5.666 × 10⁹ | 2.642 × 10⁻³³ |
| 250 | −0.0062 | 1.142 × 10⁻³⁶ | 3.605 × 10⁵ | 4.116 × 10⁻³¹ | 5.314 × 10⁶ | 6.068 × 10⁻³⁰ |
| 300 | −0.0055 | 2.174 × 10⁻³² | 1.214 × 10⁴ | 2.639 × 10⁻²⁸ | 8.202 × 10⁴ | 1.784 × 10⁻²⁷ |
| 400 | −0.0043 | 5.465 × 10⁻²⁷ | 257.5 | 1.407 × 10⁻²⁴ | 777.3 | 4.248 × 10⁻²⁴ |
| 500 | −0.0033 | 1.074 × 10⁻²³ | 34.73 | 3.730 × 10⁻²² | 69.16 | 7.427 × 10⁻²² |
| 700 | −0.0018 | 7.900 × 10⁻²⁰ | 5.668 | 4.477 × 10⁻¹⁹ | 7.648 | 6.042 × 10⁻¹⁹ |
| 1000 | −0.0002 | 8.724 × 10⁻¹⁷ | 2.244 | 1.958 × 10⁻¹⁶ | 2.523 | 2.201 × 10⁻¹⁶ |
| 1500 | 0.0016 | 3.041 × 10⁻¹⁴ | 1.412 | 4.294 × 10⁻¹⁴ | 1.475 | 4.485 × 10⁻¹⁴ |
| 2000 | 0.0033 | 7.320 × 10⁻¹³ | 1.208 | 8.846 × 10⁻¹³ | 1.236 | 9.050 × 10⁻¹³ |

The variational transition state (s\*) almost coincides with the saddle point, and CVT lowers
the rate constant by only 1.5 % at 200 K.

```{important}
Agreement between two programs does not make a transmission coefficient correct. For this
reaction the choice of coordinates matters far more than the choice of program. We recommend
repeating the calculation with more than one set and reporting the coordinates together with
the result.
```

## Limits of this comparison

Which coordinates are best for tunneling remains [open](#oh-ch4-difference-2). Both programs treat
the rotation of OH as a small harmonic vibration, a rough approximation for such a slow, wide
motion. Only the lowest electronic level of OH is included; the effect of the second is tested
for [OH + H₂](oh-h2.md). The reaction path was calculated by PyVTST and only read by Polyrate,
so it is not tested.

## Repeating the calculation

### With PyVTST

Install PyVTST with the `pyscf`, `geometric` and `hdf5` extras
([installation](../../install.md)) and take `oh-ch4.toml` from the
[input files](../input-files.md) page. The `internals` list
is set A.

Then run

```bash
pyvtst oh-ch4.toml
```

The calculation needs Hessians at 1101 points and takes much longer than H + H₂. Every finished
point is stored in `oh-ch4.h5`, so an interrupted run can simply be started again. The file
`oh-ch4.out` contains the values listed under [Final PyVTST results](#final-pyvtst-results).

Three warnings are expected:

- The sign of s is arbitrary. The atoms of CH₃ + H₂O are not in the same order as in the
  transition state, so PyVTST cannot assign the direction. The first geometry in
  `oh-ch4_mep.xyz` is OH + CH₄, which shows that negative s is the reactant side.
- There are imaginary frequencies at the reactant end of the path.
- The first points of the path are not corrected, because the saddle point is very flat along
  one soft vibration. The effect on κ(SCT) is below 0.5 %.

For set B, use the following list. The path is the same, so with `oh-ch4.h5` in place this second
calculation is short:

```toml
internals = [
    ["bond", 0, 1],
    ["bond", 0, 2],
    ["bond", 0, 3],
    ["bond", 0, 4],
    ["bond", 1, 5],
    ["bond", 0, 5],
    ["bond", 5, 6],
    ["angle", 1, 0, 2],
    ["angle", 1, 0, 3],
    ["angle", 1, 0, 4],
    ["angle", 2, 0, 3],
    ["angle", 2, 0, 4],
    ["angle", 3, 0, 4],
    ["angle", 2, 0, 5],
    ["angle", 3, 0, 5],
    ["angle", 4, 0, 5],
    ["angle", 0, 5, 6],
    ["torsion", 2, 0, 5, 6],
    ["torsion", 3, 0, 5, 6],
    ["torsion", 4, 0, 5, 6],
]
```

For Cartesian coordinates, replace the `internals` list by this line:

```toml
coordinates = "cartesian"
```

### With Polyrate

[Our Polyrate input files](../input-files.md) can be downloaded. They follow the
[settings for H + H₂](h-h2.md#with-polyrate), with these changes:

| Section | Setting | Meaning |
|---|---|---|
| `*react1`, `*react2` | `species nonlinrp`, `species linrp` | CH₄ is not linear, OH is linear |
| `*prod1`, `*prod2` | `species nonlinrp` | CH₃ and H₂O are not linear |
| `*react2`, `*prod1`, `*start` | `elec` with `2 0.0` | OH, CH₃ and the transition state are doublets |
| `*start` | `species nonlints`, no `linaxis` | the transition state is not linear |
| `*start` | `demin 2.0` | µVT includes all energies that are important at 2000 K |
| `*path` | `slm -5.0`, `slp 6.0` | same ends of the path as in PyVTST |
| `*path` | `coord curv3`, with the list below in `intdef` | set A |
| `*rate` | `sigmaf 12`, `sigmar 12` | symmetry |
| `*rate` | `muvt`, with `egrid 1.0` in `muvtopt` | microcanonical theory |

Polyrate numbers the atoms from 1, and `=` denotes a linear bend:

```text
 1-2 1-3 1-4 1-5 2-6
 6-7 2-1-3 2-1-4 2-1-5 2-6-7
 3-1-4 3-1-5 4-1-5 1=2=6 3-1-6-7
 4-1-6-7 5-1-6-7
```

### Technical details

| | |
|---|---|
| Programs | PyVTST 0.3.0 with the [later changes](#validation-changes), PySCF 2.14.0, Polyrate 2023 (2023-08-31), unmodified |
| Path | Page-McIver method, −5 to 6 bohr, step 0.01 bohr, scaling mass 1 amu, Hessian at each point |
| Internal coordinates | set A: 17 coordinates in the input file; set B: 20 coordinates |
| Symmetry numbers | 12 for CH₄, 6 for CH₃, 2 for H₂O, 1 for OH and for the transition state |
| Limits for agreement, fixed in advance | 0.1 % for TST, 0.5 % for CVT and µVT, 2 % for tunneling (5 % below 300 K) |

## References

R. Meana-Pañeda *et al.*, Polyrate 2023: A computer program for the calculation of
chemical reaction rates for polyatomics. New version announcement, *Comput. Phys.
Commun.* 294, 108933 (2024);
[doi:10.1016/j.cpc.2023.108933](https://doi.org/10.1016/j.cpc.2023.108933).
