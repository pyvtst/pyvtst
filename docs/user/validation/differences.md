# Differences between the programs

The reaction pages compare like with like: the two programs do the same calculation, and the
results agree. As released, however, PyVTST and Polyrate 2023 do not print the same numbers for
every reaction. We traced each difference above our limits to one of the seven causes below.
This page describes each cause, the evidence for it, and its size for each reaction.

| | Cause | Quantities | Reactions | What the evidence shows |
|---|---|---|---|---|
| 1 | [The second bend of a linear transition state](#diff-second-bend) | TST, CVT | H + H₂, D + H₂ | PyVTST counts both bends |
| 2 | [Bending frequencies of linear molecules](#diff-linear-molecule-bend) | κ in internal coordinates | H + H₂, D + H₂ | a direct calculation of the bend agrees with PyVTST |
| 3 | [Curvature of a collinear path](#diff-collinear-sct) | SCT | H + H₂, D + H₂ | the path is curved; no independent check |
| 4 | [The bend of a nearly linear angle](#diff-nearly-linear-angle) | CVT, µVT, κ | OH + H₂, OH + CH₄ | the PyVTST frequencies do not change when the molecule is rotated; those of the Polyrate formula do |
| 5 | [Vibrations with an imaginary frequency](#diff-imaginary-frequencies) | κ in Cartesian coordinates | OH + CH₄ | with the same threshold the programs agree; no rigorous treatment exists |
| 6 | [Dual-level energies](#diff-dual-level) | TST with ZCT or SCT | OH + H₂ | in Polyrate, TST and CVT with tunneling contradict each other; in PyVTST they agree |
| 7 | [The energy grid of µVT](#diff-muvt-grid) | µVT | H + CH₄ | the effect is small and depends on the grid |

(diff-second-bend)=
## 1. The second bend of a linear transition state

A linear transition state of three atoms has two bends of the same frequency. Polyrate finds
both, but only one enters the partition function of the transition state, so its rate
constants without tunneling are too large at low temperature.

(h-h2-difference-1)=
### H + H₂

**What differs.** The TST and CVT rate constants. At 200 K the Polyrate value is 57 times
larger than ours; at 2000 K it is smaller.

**Cause.** A linear triatomic has 3 × 3 − 5 = 4 vibrations. In H···H···H these are the
motion along the reaction coordinate, the symmetric stretch, and a bend that occurs twice,
once in each of two perpendicular planes. Polyrate finds both bends, but only one of them
enters the partition function of the transition state. At low temperature the zero-point
energy dominates: each bend contributes 1.6 kcal/mol, so leaving one out lowers the
effective barrier by that amount. At high temperature the sign of the error changes,
because the thermal excitation of the missing bend outweighs its zero-point energy. We have
seen this problem only when Polyrate reads the path of a linear system from a file, as it
does here.

**Evidence.** PyVTST counts all four vibrations. Polyrate
itself includes both bends in the energy profile that it uses for tunneling, so the
transmission coefficients are not affected.

**With the same procedure in both programs.** Multiplying the Polyrate rate constant by the partition
function of one bend, zero-point energy included, brings the programs within 0.02 % at
every temperature.

(d-h2-difference-1)=
### D + H₂

**What differs.** The Polyrate rate constants without tunneling, which are 48 times larger
than ours at 200 K, and the TST isotope effect, which differs by up to 19 %.

**Cause.** The same as in H + H₂: Polyrate counts only one of the two bends of the linear
transition state. The details are [on the H + H₂ page](#h-h2-difference-1).

**Evidence.** A linear transition state of three atoms has two bends, and PyVTST counts
both.

**With the same procedure in both programs.** For TST the second bend can be multiplied into the Polyrate
result, and the rate constants then agree within 0.02 %. For CVT this is not possible,
since the bends vary along the path and influence s\*. We instead removed one bend from the
PyVTST calculation, and the CVT rate constants agree within 0.03 %.

(diff-linear-molecule-bend)=
## 2. Bending frequencies of linear molecules

In internal coordinates, the Polyrate bending frequencies of a linear molecule differ from a
direct calculation of the bend at every path point away from the saddle point. Tunneling for H + H₂ and D + H₂ is therefore
compared in Cartesian coordinates.

(h-h2-difference-2)=
### H + H₂

**What differs.** In internal coordinates the two programs give different bending
frequencies as soon as the geometry moves away from the saddle point. The Polyrate
frequency turns imaginary and distorts the barrier used for tunneling, so ZCT in internal
coordinates cannot be compared.

| Distance from the transition state (bohr) | Direct HF calculation | PyVTST | Polyrate |
|---|---|---|---|
| 0.01 | 1124 | 1124 | 1124 |
| 0.10 | 1112 | 1112 | 1078 |
| 0.30 | 1011 | 1011 | 468 |
| 0.50 | 854 | 854 | 571i |
| 1.00 | 539 | 539 | 523i |
| 2.00 | 209 | 209 | 214i |

*Bending frequencies in cm⁻¹; i denotes an imaginary frequency.*

```{raw} html
:file: ../../_generated/figures/h_h2_bend.html
```

*Bending frequency along the reaction path, with the transition state at s = 0. Imaginary
frequencies are plotted below zero.*

**Cause.** The Polyrate values are the mirror image of the PyVTST values about the
Cartesian result: at all 597 points, ω²(Polyrate) = 2 ω²(Cartesian) − ω²(PyVTST) within
0.005 cm⁻¹. The term that converts the Cartesian frequency into the curvilinear one is thus
applied with the opposite sign, so the frequency drops much too quickly. We have seen this
only for linear molecules; the linear C···H···H group in [H + CH₄](reactions/h-ch4.md) is not
affected.

**Evidence.** We calculated the bend independently of both
programs, by displacing the molecule through a small angle and taking the frequency from
the change in the HF energy. PyVTST reproduces this direct calculation, with a bend that
softens steadily as the atom leaves.

**With the same procedure in both programs.** Not available for internal coordinates. In Cartesian
coordinates, where this term does not occur, the ZCT transmission coefficients agree within
0.27 %. Far from the transition state some Cartesian bending frequencies become imaginary,
and both programs then set the zero-point energy of the bend to
[zero](#diff-imaginary-frequencies).

(d-h2-difference-2)=
### D + H₂

**What differs.** The bending frequency away from the saddle point, in internal coordinates.

| Position s on the path (bohr) | Direct HF calculation | PyVTST | Polyrate |
|---|---|---|---|
| −2.00 | 288 | 288 | 296i |
| −1.00 | 617 | 617 | 554i |
| −0.50 | 890 | 890 | 528i |
| −0.30 | 1016 | 1016 | 429 |
| −0.10 | 1082 | 1082 | 1055 |
| 0.01 | 1075 | 1075 | 1073 |
| 0.10 | 1051 | 1051 | 1001 |
| 0.30 | 946 | 946 | 402 |
| 0.50 | 800 | 800 | 713i |
| 1.00 | 511 | 511 | 610i |
| 2.00 | 206 | 206 | 263i |

*Bending frequencies in cm⁻¹; i denotes an imaginary frequency. Negative s is the D + H₂
side.*

**Cause.** Polyrate shows the same error as in
[H + H₂](#h-h2-difference-2), a sign error in the correction for the
curvilinear motion of the bend.

**Evidence.** We calculated the frequency directly from the
change in the HF energy on bending, as for H + H₂, and PyVTST follows this calculation on
both sides of the barrier.

**With the same procedure in both programs.** No such comparison was made. The incorrect frequencies distort
the Polyrate barrier in internal coordinates, so ZCT was compared in Cartesian coordinates
only.

(diff-collinear-sct)=
## 3. Curvature of a collinear path

For a collinear reaction, Polyrate obtains a path curvature of zero, and its SCT result is
equal to its ZCT result. There is no Polyrate value to compare the PyVTST SCT result with.

(h-h2-difference-3)=
### H + H₂

**What differs.** The SCT and ZCT results of Polyrate are identical, whereas in PyVTST
κ(SCT) is larger than κ(ZCT).

**Cause.** SCT depends on the curvature of the reaction path, which for a collinear system
lies entirely in the stretching mode, as one bond lengthens while the other shortens.
Polyrate evaluates the curvature for only two of the three vibrations, and the stretch is
not among them. The curvature it finds is zero.

**Evidence.** The path of this reaction is curved, which is consistent with a κ(SCT) larger
than κ(ZCT). The PyVTST value has no independent check on this page.

**With the same procedure in both programs.** Not available; Polyrate gives no SCT value to compare with.

(d-h2-difference-3)=
### D + H₂

**What differs.** The SCT and ZCT results of Polyrate are identical, while κ(SCT) of PyVTST
is far larger than its κ(ZCT) at low temperature.

**Cause.** Polyrate evaluates the path curvature for only two of the three vibrations and
omits the stretch, which carries all of it.

**Evidence.** The Polyrate value is not an SCT result. The PyVTST value has no
independent check on this page.

**With the same procedure in both programs.** No comparison is possible.

(diff-nearly-linear-angle)=
## 4. The bend of a nearly linear angle

When three atoms are nearly, but not exactly, collinear, both programs describe their bend as
a linear bend. Polyrate uses an expression that holds only at exactly 180°. Away from the
saddle point this changes the lowest frequencies, and with them the variational rate constant
and the transmission coefficient.

(oh-h2-difference-1)=
### OH + H₂

**What differs.** CVT and µVT rate constants by up to 1.21 % and 1.15 %, and the
transmission coefficients by up to 24 % (ZCT) and 26 % (SCT), mostly at low temperature.

**Cause.** The bending of a linear group of atoms is described by two perpendicular
displacements, a *linear bend*. Both programs choose this coordinate for O–H–H because the
angle is close to 180°; along our path it ranges from 135° to 171°. PyVTST evaluates the
linear bend at the actual angle and projects out the overall rotation. Polyrate uses an
expression that holds only at exactly 180°. For a bent group this expression mixes the bend
with the rotation of the molecule, and some terms in its second derivatives have inconsistent
units. Away from the saddle point the two lowest frequencies therefore differ:

| Position s on the path (bohr) | PyVTST (cm⁻¹) | Polyrate (cm⁻¹) |
|---|---|---|
| −1.0 | 495, 573 | 500, 565 |
| −0.1 | 757, 818 | 752, 816 |
| 0.1 | 647, 700 | 660, 697 |
| 0.5 | 461, 521 | 495, 518 |
| 1.0 | 295, 331 | 332, 385 |
| 2.0 | 122, 137 | 139, 214 |

The programs are close near the saddle point and drift apart on the product side, which
changes the zero-point energy along the path and with it the shape of the barrier. Near the
product end, from s = 3.05 bohr, Polyrate also finds an imaginary frequency at 74 points
where PyVTST finds none.

**Evidence.** Vibrational frequencies cannot depend on the
orientation of the molecule, so at ten points along the path we rotated the molecule to 20
random orientations. The PyVTST frequencies changed by less than 0.000001 cm⁻¹, and those
from the Polyrate formula by up to 24 cm⁻¹. This test was run on our copy of the formula, not
in Polyrate itself. The programs also agree without any changes for [H + CH₄](reactions/h-ch4.md),
where the corresponding group of atoms is exactly linear.

**With the same procedure in both programs.** With the Polyrate formula in a test version of PyVTST, the
differences fall to 0.03 % (CVT), 0.28 % (µVT), 0.34 % (ZCT) and 0.16 % (SCT).

```{raw} html
:file: ../../_generated/figures/oh_h2_linear_bend.html
```

*Difference in κ(SCT) relative to Polyrate, with the PyVTST formula and with the Polyrate
formula.*

(oh-ch4-difference-1)=
### OH + CH₄

**What differs.** The transmission coefficients in set A, by up to 4.5 % for ZCT and 3.4 %
for SCT. Both exceed the limit of 2 % between 300 and 500 K.

**Cause.** The same as in [OH + H₂](#oh-h2-difference-1). PyVTST evaluates
the linear bend at the actual geometry and projects out the overall rotation. Polyrate uses
the expression for exactly 180°, whereas the C–H–O angle lies between 163° and 175° near the
barrier. Away from 180° this expression mixes some overall rotation into the vibrations. The
frequencies along the path then differ between the programs, and with them the zero-point
energy, which alters both the height and the width of the barrier.

**Evidence.** Vibrational frequencies must not change when the
whole molecule is rotated, and we tested this with 20 random orientations at each point. For
Polyrate we reproduced its procedure inside PyVTST; this copy matches all Polyrate frequencies
within 0.12 cm⁻¹ along the entire path.

| Position s (bohr) | C–H–O angle | Change on rotation, PyVTST | Change on rotation, Polyrate steps | Difference between the programs |
|---|---|---|---|---|
| −2.0 | 163° | < 0.000001 | 3.2 | 117.0 |
| −1.0 | 172° | < 0.000001 | 0.5 | 6.7 |
| −0.5 | 175° | < 0.000001 | 47.6 | 36.3 |
| −0.3 | 175° | < 0.000001 | 7.1 | 55.6 |
| 0.3 | 175° | < 0.000001 | 8.7 | 17.8 |
| 0.5 | 173° | < 0.000001 | 19.1 | 28.6 |
| 1.0 | 169° | < 0.000001 | 33.6 | 11.2 |
| 2.0 | 163° | < 0.000001 | 35.0 | 66.6 |

*Largest value for any one frequency, in cm⁻¹.*

```{raw} html
:file: ../../_generated/figures/oh_ch4_rotation.html
```

*Largest change in any frequency on rotation of the molecule, on a logarithmic scale. The
correct value is zero.*

The PyVTST frequencies change by less than 0.000001 cm⁻¹, which is numerical noise. With the
Polyrate procedure the change reaches 185 cm⁻¹ elsewhere on the path. The derivatives of the linear bend in
PyVTST also agree with numerical differentiation, and the programs agree without any changes
for [H + CH₄](reactions/h-ch4.md), where the C–H–H angle is exactly 180°.

**With the same procedure in both programs.** With the Polyrate procedure for the bend and
the Polyrate treatment of small imaginary frequencies
([explanation](#oh-ch4-difference-2)) in PyVTST, all differences are within the limits. With
the bend procedure alone, κ still differs by up to 2.8 %. With the PyVTST bend, the
treatment of small imaginary frequencies changes κ by less than 0.1 %, so the bend
accounts for most of the difference.

| T (K) | ZCT, as released (%) | ZCT, same procedure (%) | SCT, as released (%) | SCT, same procedure (%) |
|---|---|---|---|---|
| 200 | 2.90 | 0.31 | 2.79 | 0.38 |
| 250 | 4.51 | 0.02 | 1.08 | 0.88 |
| 300 | 4.40 | 0.21 | 2.65 | 0.91 |
| 400 | 3.30 | 0.30 | 3.36 | 0.74 |
| 500 | 2.29 | 0.21 | 3.00 | 0.57 |
| 700 | 1.03 | 0.08 | 1.80 | 0.34 |
| 1000 | 0.23 | 0.05 | 0.67 | 0.16 |
| 1500 | 0.17 | 0.03 | 0.03 | 0.05 |
| 2000 | 0.22 | 0.04 | 0.10 | 0.01 |

*Difference in κ between PyVTST and Polyrate.*

(diff-imaginary-frequencies)=
## 5. Vibrations with an imaginary frequency

At some path points a vibration across the path can have an imaginary frequency, for which
the harmonic model gives no zero-point energy and no partition function. The accepted practice
is to avoid such frequencies by a suitable choice of internal coordinates, and the Polyrate
manual warns that results obtained with them may be unreliable or wrong.

Where they remain, both programs use the same fallback for tunneling, which has no rigorous
basis: the point is kept, the zero-point energy of the vibration is set to zero, and the
vibration is left out of the SCT effective mass (Polyrate manual, section 6.K;
[PyVTST](#imaginary-modes-on-the-path)). In the search for the variational transition state,
Polyrate gives the vibration a partition function of 10¹⁰ and PyVTST leaves the point out.
Both keep such a point from becoming the transition state. With this rule the programs agree
within our limits in Cartesian coordinates for D + H₂, OH + H₂ and H + CH₄, although up to
four fifths of the path points are affected.

One detail differs. PyVTST regards an imaginary frequency below 50i cm⁻¹ as numerical noise in
a soft vibration and counts it as a real frequency of the same size, whereas Polyrate sets
every imaginary frequency to zero. The effect exceeds our limits in one calculation.

Agreement between the programs does not make these transmission coefficients right. At 200 K
they are 11 to 35 times larger than the values in internal coordinates, and PyVTST prints a
warning. The results on the reaction pages use coordinates without imaginary
frequencies wherever this is possible.

(oh-ch4-difference-2)=
### OH + CH₄

The comparison was repeated with set B and with Cartesian coordinates. Without tunneling the
programs agree in all three sets, also for microcanonical theory (µVT):

| Coordinates | TST | CVT | µVT |
|---|---|---|---|
| Set A | 0.05 | 0.35 | 0.25 |
| Set B | 0.05 | 0.04 | 0.31 |
| Cartesian | 0.05 | 0.11 | 0.39 |

*Largest difference between PyVTST and Polyrate in %, from 200 to 2000 K.*

At many path points a vibration has an imaginary frequency:

| Coordinates | Points with an imaginary frequency, PyVTST | Nearest to the saddle point (bohr) |
|---|---|---|
| Set A | 600 of 1101 | −3.51 and 1.51 |
| Set B | 950 of 1101 | −0.18 and 0.18 |
| Cartesian | 900 of 1101 | −0.02 and 0.39 |

In set A these points are far from the top of the barrier, and at all but 24 of them the
frequency is below 50i cm⁻¹. In the other two sets they are close to the top.

**What differs.** κ(SCT) in Cartesian coordinates, by 6.7 % at 200 K and 2.5 % at
300 K; our limits there are 5 % and 2 %. In set B the programs agree within the limits, with
at most 0.89 % for κ(ZCT) and 3.07 % for κ(SCT).

**Cause.** Both programs give a vibration with an imaginary frequency a zero-point energy of
zero. They differ when the imaginary frequency is small. PyVTST regards a frequency below
50i cm⁻¹ as numerical noise in a soft vibration and counts it as a real frequency of the same
size; Polyrate sets every imaginary frequency to zero. This transition state has several soft
vibrations, the lowest at 46 cm⁻¹, and in Cartesian coordinates 328 of the 1101 path
points have a frequency between 0 and 50i cm⁻¹.

**Evidence.** Neither choice is better founded than the other, and κ is not reliable in these
two sets in either program. The sets do not agree with one another: κ(SCT) varies by a
factor of 21 at 200 K and 5 at 300 K, and only from 1000 K upwards are the three
sets within 20 %. The CVT rate constant depends on the coordinates as well. In Cartesian
coordinates the PyVTST value is 22 % smaller than with set A at 200 K and 50 %
smaller at 2000 K, while sets A and B agree within 1.1 %. Set A has the fewest imaginary
frequencies, and none near the top of the barrier, which is why we use it; we have not
established that it is the best set.

**With the same procedure in both programs.** With every imaginary frequency set to zero in a
test version of PyVTST, κ(SCT) agrees within 2.8 % for set B and 3.4 % for Cartesian
coordinates.

| T (K) | Set A, PyVTST | Set A, Polyrate | Set B, PyVTST | Set B, Polyrate | Cartesian, PyVTST | Cartesian, Polyrate |
|---|---|---|---|---|---|---|
| 200 | 5.666 × 10⁹ | 5.512 × 10⁹ | 6.270 × 10¹⁰ | 6.469 × 10¹⁰ | 1.162 × 10¹¹ | 1.245 × 10¹¹ |
| 250 | 5.314 × 10⁶ | 5.372 × 10⁶ | 3.254 × 10⁷ | 3.321 × 10⁷ | 5.075 × 10⁷ | 5.269 × 10⁷ |
| 300 | 8.202 × 10⁴ | 8.426 × 10⁴ | 3.259 × 10⁵ | 3.316 × 10⁵ | 4.435 × 10⁵ | 4.550 × 10⁵ |
| 400 | 777.3 | 804.4 | 1773 | 1800 | 2011 | 2041 |
| 500 | 69.16 | 71.29 | 114.0 | 115.5 | 115.8 | 117.3 |
| 700 | 7.648 | 7.788 | 9.292 | 9.382 | 8.466 | 8.539 |
| 1000 | 2.523 | 2.541 | 2.703 | 2.717 | 2.338 | 2.350 |
| 1500 | 1.475 | 1.475 | 1.514 | 1.518 | 1.286 | 1.290 |
| 2000 | 1.236 | 1.235 | 1.256 | 1.258 | 1.066 | 1.068 |

*κ(SCT) for the variational rate constant, as released.*

(diff-dual-level)=
## 6. Dual-level energies

When the energies along a path are corrected at a higher level, the maximum of the corrected
energy need not be at the saddle point of the lower level. Both programs then evaluate
conventional TST at the corrected maximum, and their TST and CVT rate constants agree. They
differ when conventional TST is combined with ZCT or SCT. PyVTST refers the transmission
coefficient to the dividing surface at the corrected maximum, where the rate constant is
evaluated; Polyrate refers it to the saddle point of the lower level.

(oh-h2-difference-2)=
### OH + H₂

**What differs.** With CCSD(T) energies, the rate constants from conventional TST with
tunneling. At 200 K the PyVTST value for TST with ZCT is 2100 times larger than the Polyrate
value in the automatic internal coordinates and 520 times larger in Cartesian coordinates. At
2000 K the factor is still about 2. TST without tunneling, CVT, and CVT with tunneling are
not affected.

**Cause.** The corrected energy peaks 0.19 bohr before the Hartree-Fock saddle point,
1.9 kcal/mol above its value there, and both programs move the dividing surface of
conventional TST to this maximum. A transmission coefficient belongs to a particular dividing
surface: it contains a factor for the difference between the vibrationally adiabatic energy
at that surface and at the top of the adiabatic barrier. PyVTST evaluates this factor at the
corrected maximum, where it also evaluates the rate constant. Polyrate evaluates it at
s = 0, the saddle point of the lower level. In the automatic internal coordinates the
adiabatic energy there is 4.1 kcal/mol below the top of the barrier, against 1.1 kcal/mol
at the TST dividing surface, and the transmission coefficient that Polyrate prints for TST
with ZCT is only 0.63 at 200 K and 0.03 at 300 K.

**Evidence.** Each program can be checked against itself. With tunneling included, TST and
CVT describe the same barrier from two dividing surfaces about 0.15 bohr apart, and should
give similar rate constants. In PyVTST, k(TST/ZCT) is within 9 % of k(CVT/ZCT) at every
temperature. In Polyrate it is 1900 times smaller at 200 K.

**With the same procedure in both programs.** With the factor evaluated at s = 0 in a test
version of PyVTST, which also uses the Polyrate bend formula and energy curve, the programs
agree within 0.13 % for TST with ZCT and 0.68 % for TST with SCT.

**A smaller difference.** In Cartesian coordinates the TST rate constants without tunneling
differ by 0.16 % at 200 K, just above our limit of 0.1 %. Both programs join the corrections
by a spline under tension, and the two curves differ by up to 0.007 kcal/mol. With the
Polyrate curve in PyVTST the difference is 0.02 %.

(diff-muvt-grid)=
## 7. The energy grid of µVT

Microcanonical variational theory integrates over the energy, and the two programs use
different energy grids. The effect is at the level of our limit of 0.5 %.

(h-ch4-difference-1)=
### H + CH₄

**What differs.** In Cartesian coordinates the µVT rate constants differ by 0.51 % at 500 K,
just above our limit of 0.5 %. In internal coordinates the largest difference is 0.48 %, also
at 500 K.

**Cause.** Part of the difference comes from the energy grid that Polyrate uses for the
numerical integration over energy.

**Evidence.** The largest difference decreases when the Polyrate grid is refined,
which points to the integration grid and not to the theory. A difference of this size has no
practical weight in either case.

**With the same procedure in both programs.** There is no common setting to apply here. With a Polyrate grid
four times finer, the largest difference in Cartesian coordinates falls from 0.51 % to 0.38 %.
We did not repeat this test in internal coordinates.

## References

R. Meana-Pañeda *et al.*, Polyrate 2023: A computer program for the calculation of
chemical reaction rates for polyatomics. New version announcement, *Comput. Phys.
Commun.* 294, 108933 (2024);
[doi:10.1016/j.cpc.2023.108933](https://doi.org/10.1016/j.cpc.2023.108933).
