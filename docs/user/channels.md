# Reactions with several channels

Some reactions have more than one channel from the same reactants. For
example, OH can add to a carbon atom of benzene, or it can take an H atom from
benzene. The rate constant that an experiment measures is the sum of the
channel rate constants. `MultiChannelReaction` calculates each channel and
gives the sum and the branching ratios.

## Channels in Python

Make one `Reaction` for each channel. Use the same reactants, engine and
settings in each channel, and give each channel its own transition state and
products. Add each `Reaction` with `add_channel`:

```python
from pyvtst import MultiChannelReaction, Reaction
from pyvtst.engines import PySCFEngine
from pyvtst.io import read_xyz

engine = PySCFEngine("B3LYP", "def2-SVP")
benzene = read_xyz("benzene.xyz", symmetry_number=12)
oh = read_xyz("oh.xyz", mult=2)

addition = Reaction(
    [benzene, oh],
    read_xyz("ts_add.xyz", mult=2),
    engine,
    products=[read_xyz("adduct.xyz", mult=2)],
    store="c6h6_oh.h5",
)
abstraction = Reaction(
    [benzene, oh],
    read_xyz("ts_abs.xyz", mult=2, optical_isomers=2),  # a C1 transition state
    engine,
    products=[
        read_xyz("phenyl.xyz", mult=2, symmetry_number=2),
        read_xyz("water.xyz", symmetry_number=2),
    ],
    store="c6h6_oh.h5",
)

system = MultiChannelReaction()
system.add_channel("addition", addition)
system.add_channel("abstraction", abstraction)

total = system.rates(
    [250, 300, 400, 600, 1000],
    theory="cvt",
    tunneling="sct",
    overrides={"addition": {"theory": "muvt", "tunneling": None}},
)
print(total.table())
```

A channel name starts with a letter and has only letters, digits, `_` and `-`.
`system["addition"]` gives the `Reaction` of a channel, so you can calculate
or plot its path as for any other reaction.

Use one store for all channels. Then pyvtst optimizes the reactants only one
time.

Give the atoms of each transition state in the order of the shared reactants,
and give the products in the same atom order as the transition state. pyvtst
uses this order to find the reactant side of the path. When the order does
not match, the path gets a warning, and the sign of s is arbitrary.

## Checks

`add_channel` makes no engine calls. It compares each new channel with the
first channel, and it refuses a channel with other reactants, another
frequency scale factor, another engine or level of theory, or another
high-level engine. The order of the reactants can differ. The store, the
optimizer, the transition state and the products can differ.

Before the sum, `rates()` compares the optimized reactants of each channel
with those of the first channel. Each energy must agree within 1e-6 hartree,
and each frequency within 1 cm⁻¹. When two channels use different optimizers
or different starting geometries, the reactants can go to different minima,
and `rates()` stops with an error.

When two channels have the same transition state, `rates()` gives a warning,
because the sum then counts one transition state two times. Two mirror-image
transition states are a valid pair of channels. You can also use one channel
with `optical_isomers=2` on its transition state.

## Options for each channel

`theory`, `tunneling`, `high_level_points` and `ispe_range` apply to every
channel. `overrides` changes them for one channel. It also gives a channel its
own `path`:

```python
p = system["abstraction"].compute_mep(s_min=-1.5, s_max=1.5)
total = system.rates(T, theory="cvt", overrides={"abstraction": {"path": p}})
```

The shared `high_level_points` and `ispe_range` apply only to the channels
whose calculation needs a path. pyvtst checks all options of all channels
before the first engine call, so an error in the last channel stops the run
before any calculation.

## The result

`MultiChannelResult` has:

- `T`: the temperatures in K.
- `k`: the total rate constant, the sum of the channel rate constants.
- `units`: the unit of `k`.
- `channels`: the `RateResult` of each channel, with all its details.
- `branching`: the branching ratio k_i / k of each channel.

`table()` gives one row for each temperature, with each channel's k, the total
k and the branching ratios:

```text
k in cm^3 molecule^-1 s^-1
    T (K)    k_addition  k_abstraction             k  f_addition  f_abstraction
   300.00    x.xxxxe-xx     x.xxxxe-xx    x.xxxxe-xx      0.xxxx         0.xxxx
```

## Arrhenius fits

A sum of channels with different activation energies can have a strongly
curved Arrhenius plot. pyvtst gives two kinds of fit:

- `total.fit_arrhenius("modified")` fits the total k.
- `total.fit_channels("modified")` fits each channel separately. The result
  gives the sum k = Σ Aᵢ (T/T_ref)^nᵢ exp(−Eᵢ/RT) at any temperature, and its
  `max_rel_dev` against the total k.

```python
fits = total.fit_channels()
fits["addition"]  # the ArrheniusFit of one channel
fits(500.0)  # the sum of the channel fits at 500 K
print(fits)
```

## Symmetry numbers and optical isomers

Each channel needs the correct reaction-path degeneracy. pyvtst calculates it
from the symmetry numbers and optical isomers of the molecules; see
[Molecules](molecules.md#symmetry-numbers-and-optical-isomers). For benzene
+ OH:

| Species | Point group | `symmetry_number` | `optical_isomers` |
|---|---|---|---|
| Benzene | D₆h | 12 | 1 |
| OH | C∞v | 1 | 1 |
| Transition state with a mirror plane | Cₛ | 1 | 1 |
| Transition state with no symmetry | C₁ | 1 | 2 |

The reaction-path degeneracy is L = (Πσ_R · m‡) / (σ‡ · Πm_R). Here Πσ_R
is the product of the reactant symmetry numbers, σ‡ is the symmetry number of
the transition state, Πm_R is the product of the reactant optical isomers,
and m‡ is the optical isomers of the transition state. Thus a Cₛ transition
state gives L = (12 · 1 · 1) / (1 · 1 · 1) = 12, and a C₁ transition state
gives L = (12 · 1 · 2) / (1 · 1 · 1) = 24.
Use the point group of your own optimized structure. `Reaction.path_degeneracy`
gives L, and the report of an input file shows it for each channel.

## Input files

Write the channels as `[channels.<name>]` tables in place of `[ts]` and
`[products]`. The reactants, the engine and the other tables stay shared. See
[Input files](inputfile.md).

```toml
[reactants.r1]
file = "benzene.xyz"
symmetry_number = 12

[reactants.r2]
file = "oh.xyz"
mult = 2

[channels.addition.ts]
file = "ts_add.xyz"
mult = 2

[channels.addition.products.p1]
file = "adduct.xyz"
mult = 2

[channels.abstraction.ts]
file = "ts_abs.xyz"
mult = 2
optical_isomers = 2

[channels.abstraction.products.p1]
file = "phenyl.xyz"
mult = 2
symmetry_number = 2

[channels.abstraction.products.p2]
file = "water.xyz"
symmetry_number = 2

[channels.abstraction.mep]
s_min = -1.5
s_max = 1.5

[[rates]]
T = { start = 250, stop = 1000, step = 50 }
theory = "cvt"
tunneling = "sct"
arrhenius = "modified"

[rates.overrides.addition]
theory = "muvt"
tunneling = "none"
```

## Limits of a sum of channels

The sum k = Σ kᵢ is correct for parallel, irreversible channels from the same
reactants, at the high-pressure limit. Do not compare it with an experiment
outside these conditions:

- An adduct can dissociate back to the reactants. For benzene + OH, this
  happens at higher temperatures, and the measured rate constant then comes
  mostly from the abstraction channel.
- An addition channel can have falloff, so its rate constant depends on the
  pressure. That needs a master-equation calculation, which pyvtst does not do.
- pyvtst does not treat a pre-reactive complex. A transition state at or below
  the reactants gives a warning in TST, and ZCT or SCT tunneling stops with an
  error.
- Transition-state conformers that are not mirror images have different
  energies. Add each one as a separate channel.
- A low-lying level, such as the ²Π₁/₂ level of OH, counts only when you give
  [`electronic_levels`](molecules.md#electronic-levels). The reactants of all
  channels must have the same levels.
