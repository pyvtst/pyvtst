# Molecules

`Molecule` reads coordinates in ångström. Add `units="bohr"` to give bohr. pyvtst
stores geometries in bohr and masses in amu (most abundant isotope by default),
and all its internal calculations use atomic units.

```python
from pyvtst import Molecule
from pyvtst.io import from_ase, from_smiles, read_xyz, to_ase, write_xyz

water = read_xyz("water.xyz")
methyl = from_smiles("[CH3]")  # multiplicity 2 inferred
h_atom = read_xyz("h.xyz", mult=2)
write_xyz(water, "water_out.xyz")
atoms = to_ase(water)  # and from_ase(atoms)

h2 = Molecule(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])  # ångström
h2 = Molecule(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], units="bohr")
h2.coords  # bohr
h2.coords_angstrom  # ångström
```

Unit conversion factors live in `pyvtst.units`, derived from the CODATA
values shipped with SciPy:

```python
from pyvtst.units import BOHR_TO_ANGSTROM, HARTREE_TO_KCAL_PER_MOL
```

## Units and `replace`

`Molecule.replace` makes a copy with some fields changed. It works on the
stored values, so `coords` given to `replace` are in bohr, the same unit as
`Molecule.coords`. Add `units="angstrom"` to give ångström:

```python
moved = h2.replace(coords=h2.coords * 1.01)  # bohr
moved = h2.replace(coords=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.75]], units="angstrom")
```

Use `Molecule.replace`, not `dataclasses.replace`.

**Changed in 0.3.0:** earlier versions of `Molecule(...)` read
coordinates in bohr. Add `units="bohr"` to scripts that give bohr, or change
their coordinates to ångström.

## Z-matrices

`from_zmatrix` builds a molecule from a Z-matrix text. Each line gives one
center: an element symbol, and then a distance, an angle and a dihedral angle
to earlier centers. The references are one-based line numbers.

```python
from pyvtst.io import from_zmatrix

water = from_zmatrix("""
O
H 1 0.96
H 1 0.96 2 104.5
""")
```

The lines have these forms:

| Center | Line | Meaning |
|---|---|---|
| 1 | `O` | The center is at the origin |
| 2 | `H 1 r` | Distance `r` to center 1 |
| 3 | `H 1 r 2 θ` | Distance `r` to center 1, angle `θ` with centers 1 and 2 |
| 4 and later | `H 1 r 2 θ 3 φ` | The same, and dihedral angle `φ` with centers 1, 2 and 3 |

Fields are separated by whitespace. Distances use the `units` argument:
ångström by default, or `units="bohr"`. Angles are always in degrees. The
orientation is fixed: center 1 is at the origin, center 2 is on the +z axis and
center 3 is in the xz plane. The sign of a dihedral angle is the sign of the
`torsion` internal coordinate, which is the IUPAC sign. For example, the lines
`C`, `C 1 1.0`, `H 2 1.0 1 90` and `H 1 1.0 2 90 3 90` (in bohr) put the last
atom at (0, −1, 0).

A dummy atom has the symbol `X`. It helps to place other centers, for example
in a linear molecule, where the dihedral angle of three collinear centers has no
plane. The molecule does not keep dummy atoms. Its atom indices and `masses`
count only the real atoms.

```python
acetylene = from_zmatrix("""
C
C 1 1.20
X 2 1.0 1 90
H 2 1.06 3 90 1 180
H 1 1.06 2 180 3 0
""")
acetylene.symbols  # ("C", "C", "H", "H")
```

A value can be a variable name. A variable block after a blank line gives the
values, as `name = value` or `name value`. A `-` before the name changes the
sign. The lines `Variables:` and `Constants:` are optional headers. A variable
that has no value, has two values or has no use is an error.

```python
water = from_zmatrix("""
O
H 1 roh
H 1 roh 2 ahoh

Variables:
roh = 0.96
ahoh = 104.5
""")
```

Each error gives the line number and the text of the line. The reader does not
accept atom labels such as `C1` in place of line numbers, commas as separators,
or the Gaussian forms with two angles or Cartesian lines.

## Charge and multiplicity

`charge` (default 0) and `mult`, the spin multiplicity 2S + 1 (default 1), are
passed to the engine as given. Set `mult=2` for radicals such as H or OH.
`Molecule` raises `ValueError` when the multiplicity does not fit the number
of electrons.

## Electronic levels

Without `electronic_levels`, a molecule has one electronic level: the spin
multiplicity at energy 0. Many atoms and radicals have low-lying levels, for
example from spin-orbit splitting. They change the rate constant, often by a
factor of 2 or more at 300 K.

`electronic_levels` is a list of (degeneracy, energy in cm⁻¹) pairs. Energy 0
is the electronic energy that the engine gives, so a negative energy is a level
below it. pyvtst never adds levels that you did not give.

### Common species

`pyvtst.ELECTRONIC_LEVELS` has ready values for F, Cl, Br, I, O, S, C, Si, B,
Al, OH, SH, NO, CH and ClO:

```python
from pyvtst import ELECTRONIC_LEVELS, Molecule

oh = Molecule(
    ["O", "H"],
    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]],
    mult=2,
    electronic_levels=ELECTRONIC_LEVELS["OH"],
)
oh.electronic_levels  # ((2, -69.605), (2, 69.605))
```

In an [input file](inputfile.md), write `electronic_levels = "OH"`. The name must
agree with the atoms of the molecule.

For OH at 300 K, the electronic partition function is 3.03 and not 2. The lowest
level lies 0.20 kcal/mol below the engine energy, which makes the barrier higher.
The two effects together make k 0.47 times the value without levels.

The partition function is the sum $\sum_i g_i e^{-hc(\varepsilon_i -
\varepsilon_0)/k_BT}$ over the levels, where $\varepsilon_0$ is the lowest
energy. pyvtst adds $\varepsilon_0$ to the zero-point level of the species, so it
enters every barrier, $V_a^G$ and the tunneling energies.

The values of the dict are for engine energies **without** spin-orbit coupling.
They come from these published levels, counted from the lowest level:

| Species | Term | Levels (degeneracy, cm⁻¹) | Source |
|---|---|---|---|
| F | ²P | (4, 0), (2, 404.141) | [NIST ASD 5.12](https://physics.nist.gov/cgi-bin/ASD/energy1.pl?spectrum=F+I&units=0&format=0&output=0&page_size=15&multiplet_ordered=0&conf_out=on&term_out=on&level_out=on&unc_out=1&j_out=on&lande_out=on&perc_out=on&biblio=on&temp=&submit=Retrieve+Data) |
| Cl | ²P | (4, 0), (2, 882.3515) | [NIST ASD 5.12](https://physics.nist.gov/cgi-bin/ASD/energy1.pl?spectrum=Cl+I&units=0&format=0&output=0&page_size=15&multiplet_ordered=0&conf_out=on&term_out=on&level_out=on&unc_out=1&j_out=on&lande_out=on&perc_out=on&biblio=on&temp=&submit=Retrieve+Data) |
| Br | ²P | (4, 0), (2, 3685.24) | [NIST ASD 5.12](https://physics.nist.gov/cgi-bin/ASD/energy1.pl?spectrum=Br+I&units=0&format=0&output=0&page_size=15&multiplet_ordered=0&conf_out=on&term_out=on&level_out=on&unc_out=1&j_out=on&lande_out=on&perc_out=on&biblio=on&temp=&submit=Retrieve+Data) |
| I | ²P | (4, 0), (2, 7602.9762) | [NIST ASD 5.12](https://physics.nist.gov/cgi-bin/ASD/energy1.pl?spectrum=I+I&units=0&format=0&output=0&page_size=15&multiplet_ordered=0&conf_out=on&term_out=on&level_out=on&unc_out=1&j_out=on&lande_out=on&perc_out=on&biblio=on&temp=&submit=Retrieve+Data) |
| O | ³P | (5, 0), (3, 158.265), (1, 226.977) | [NIST ASD 5.12](https://physics.nist.gov/cgi-bin/ASD/energy1.pl?spectrum=O+I&units=0&format=0&output=0&page_size=15&multiplet_ordered=0&conf_out=on&term_out=on&level_out=on&unc_out=1&j_out=on&lande_out=on&perc_out=on&biblio=on&temp=&submit=Retrieve+Data) |
| S | ³P | (5, 0), (3, 396.05648), (1, 573.59573) | [NIST ASD 5.12](https://physics.nist.gov/cgi-bin/ASD/energy1.pl?spectrum=S+I&units=0&format=0&output=0&page_size=15&multiplet_ordered=0&conf_out=on&term_out=on&level_out=on&unc_out=1&j_out=on&lande_out=on&perc_out=on&biblio=on&temp=&submit=Retrieve+Data) |
| C | ³P | (1, 0), (3, 16.4167130), (5, 43.4134567) | [NIST ASD 5.12](https://physics.nist.gov/cgi-bin/ASD/energy1.pl?spectrum=C+I&units=0&format=0&output=0&page_size=15&multiplet_ordered=0&conf_out=on&term_out=on&level_out=on&unc_out=1&j_out=on&lande_out=on&perc_out=on&biblio=on&temp=&submit=Retrieve+Data) |
| Si | ³P | (1, 0), (3, 77.115), (5, 223.157) | [NIST ASD 5.12](https://physics.nist.gov/cgi-bin/ASD/energy1.pl?spectrum=Si+I&units=0&format=0&output=0&page_size=15&multiplet_ordered=0&conf_out=on&term_out=on&level_out=on&unc_out=1&j_out=on&lande_out=on&perc_out=on&biblio=on&temp=&submit=Retrieve+Data) |
| B | ²P | (2, 0), (4, 15.287) | [NIST ASD 5.12](https://physics.nist.gov/cgi-bin/ASD/energy1.pl?spectrum=B+I&units=0&format=0&output=0&page_size=15&multiplet_ordered=0&conf_out=on&term_out=on&level_out=on&unc_out=1&j_out=on&lande_out=on&perc_out=on&biblio=on&temp=&submit=Retrieve+Data) |
| Al | ²P | (2, 0), (4, 112.061) | [NIST ASD 5.12](https://physics.nist.gov/cgi-bin/ASD/energy1.pl?spectrum=Al+I&units=0&format=0&output=0&page_size=15&multiplet_ordered=0&conf_out=on&term_out=on&level_out=on&unc_out=1&j_out=on&lande_out=on&perc_out=on&biblio=on&temp=&submit=Retrieve+Data) |
| OH | ²Π | (2, 0), (2, 139.21) | [NIST WebBook](https://webbook.nist.gov/cgi/cbook.cgi?ID=C3352576&Units=SI&Mask=1000) |
| SH | ²Π | (2, 0), (2, 376.96) | [NIST WebBook](https://webbook.nist.gov/cgi/cbook.cgi?ID=C13940211&Units=SI&Mask=1000) |
| NO | ²Π | (2, 0), (2, 119.82) | [NIST WebBook](https://webbook.nist.gov/cgi/cbook.cgi?ID=C10102439&Units=SI&Mask=1000) |
| CH | ²Π | (2, 0), (2, 27.95) | [NIST WebBook](https://webbook.nist.gov/cgi/cbook.cgi?ID=C3315375&Units=SI&Mask=1000) |
| ClO | ²Π | (2, 0), (2, 318) | [NIST WebBook](https://webbook.nist.gov/cgi/cbook.cgi?ID=C14989301&Units=SI&Mask=1000) |

### Other species

Tables of levels give the lowest level the energy 0. An energy without
spin-orbit coupling does not lie there. To first order, it lies at the
degeneracy-weighted mean of the fine-structure levels of the term.
`center_levels` subtracts that mean. Give it all the levels of one term as the
table lists them. This is the calculation for Cl:

```python
from pyvtst import center_levels

center_levels([(4, 0.0), (2, 882.3515)])  # ((4, -294.1...), (2, 588.2...))
```

For atoms, look in the NIST Atomic Spectra Database. For diatomic radicals, look
for the spin-orbit constant of the ground state in the NIST Chemistry WebBook.
For larger radicals, use published experimental or calculated values.

### Engines with spin-orbit coupling

When the engine energy already contains spin-orbit coupling, do not use the dict
or `center_levels`, because the shift would count two times. Give the levels from
the lowest level, for example `[(4, 0.0), (2, 882.3515)]` for Cl.

### Reactions with more than one surface

Some reactants have more electronic states than one transition-state surface
takes. For example, O(³P) + H₂ can react on two triplet surfaces. The levels of O
count all of its states, so a transition state with one surface makes k too low.
pyvtst has no input that selects an electronic state, so the transition state must
count the surfaces:

- If the surfaces have the same energy at the transition state, add their
  degeneracies. For two triplet surfaces, give the transition state
  `electronic_levels=[(6, 0.0)]`. This makes k two times as large.
- If the second surface is higher by a known energy, give it as a second level,
  for example `[(3, 0.0), (3, 500.0)]` for 500 cm⁻¹. This assumes that both
  surfaces have the same geometry and frequencies.
- Use [channels](channels.md) only when the engine finds a different transition
  state from each guess. Two channels with the same transition state give a
  warning, because the sum counts it two times.

### Limits

- OH is between Hund's cases (a) and (b), so its electronic and rotational
  factors do not separate exactly. CH is further from case (a), so its levels are
  a coarser approximation.
- For Br and I, the shift is large: 3.5 and 7.2 kcal/mol. The first-order mean and
  the spin-orbit lowering of the transition state then matter more. If you know
  that lowering from another calculation, give it as a negative level of the
  transition state.
- In a [dual-level](dual-level.md) calculation, the same levels apply to both
  engines. They are not correct for both when only one of the engines contains
  spin-orbit coupling.
- pyvtst uses the levels of the transition state at every point of the path. The
  path thus ends above the lowered level of the reactants: by 0.84 kcal/mol for
  Cl, even for a long path. ZCT and SCT leave out the tunneling below that energy.
  This matters only at very low temperatures.
- ICVT and µVT use only the lowest level of the transition state for the threshold.

## Isotopes

Masses default to the most abundant isotope of each element. Pass `masses=`
(amu, one per atom) for isotopic substitution, for example D₂:

```python
d2 = Molecule(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], masses=[2.014, 2.014])
```

## Symmetry numbers and optical isomers

`symmetry_number` is the rotational symmetry number σ: 2 for H₂, 3 for NH₃,
12 for CH₄. It enters the rotational partition function. Set it on every
reactant and on the transition state.

One case needs care. In a symmetric exchange such as H + H₂ → H₂ + H, the
twofold rotation of the linear H–H–H transition state exchanges the reactants
and the products. It does not relate two paths from the same reactants. Set
`symmetry_number=1` on this transition state: the rate constant then counts
the attack on each end of H₂. With 2, the rate constant is for one end only.

A symmetry number counts rotations only. It does not count the mirror image
of a chiral species. Set `optical_isomers=2` on a chiral molecule, and leave
the default of 1 on every other molecule. A species is chiral when it has no
mirror plane, no inversion centre and no rotation-reflection axis. A
transition state with no symmetry (point group C₁) is chiral. Its mirror
image is a second saddle point with the same energy, and so a second path.

Every rate constant gets the factor m‡ / Πm_R of the transition state over
the reactants. With the symmetry numbers, the reaction-path degeneracy is

L = (Πσ_R · m‡) / (σ‡ · Πm_R).

`Reaction.path_degeneracy` gives L. The terms are:

| Term | Meaning | Source |
|---|---|---|
| L | The reaction-path degeneracy: the number of equivalent paths from the reactants to the products | calculated by pyvtst |
| σ_R | The rotational symmetry number of one reactant | `symmetry_number` of that reactant |
| Πσ_R | The product of the symmetry numbers of all reactants (one or two values) | calculated by pyvtst |
| σ‡ | The rotational symmetry number of the transition state | `symmetry_number` of the transition state |
| m_R | The number of optical isomers of one reactant: 2 if it is chiral, 1 if not | `optical_isomers` of that reactant |
| Πm_R | The product of the optical isomers of all reactants | calculated by pyvtst |
| m‡ | The number of optical isomers of the transition state: 2 if it is chiral, 1 if not | `optical_isomers` of the transition state |

The symmetry numbers enter the rate constant through the rotational
partition functions. The optical isomers enter as the factor m‡ / Πm_R.

For example, benzene (σ = 12, m = 1) and OH (σ = 1, m = 1) with a C₁
transition state (σ‡ = 1, m‡ = 2) give L = (12 · 1 · 2) / (1 · 1 · 1) = 24.
The same transition state with a mirror plane (σ‡ = 1, m‡ = 1) gives
L = (12 · 1 · 1) / (1 · 1 · 1) = 12. A chiral reactant (m_R = 2) with an
achiral transition state (m‡ = 1) gives the factor m‡ / Πm_R = ½.

Use the symmetry numbers and the optical isomers together. Do not also
enter L by hand, because that counts the same paths two times.

```python
ts = read_xyz("ts.xyz", mult=2, optical_isomers=2)  # a C1 transition state
```

`optical_isomers` is not part of any stored key, so changing it reuses every
stored result.
