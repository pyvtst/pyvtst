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

## Charge and multiplicity

`charge` (default 0) and `mult`, the spin multiplicity 2S + 1 (default 1), are
passed to the engine as given. Set `mult=2` for radicals such as H or OH.
`Molecule` raises `ValueError` when the multiplicity does not fit the number
of electrons.

## Isotopes

Masses default to the most abundant isotope of each element. Pass `masses=`
(amu, one per atom) for isotopic substitution, for example D₂:

```python
d2 = Molecule(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], masses=[2.014, 2.014])
```

## Symmetry numbers and optical isomers

`symmetry_number` is the rotational symmetry number σ: 2 for H₂ and linear
H–H–H, 3 for NH₃, 12 for CH₄. It enters the rotational partition function.
Set it on every reactant and on the transition state.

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
