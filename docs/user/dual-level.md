# Dual-level rate constants

A dual-level calculation uses a cheap *low level* (LL) for the geometries,
frequencies and reaction path. It uses an expensive *high level* (HL) only for
energies. The rate constant then uses the HL barrier with LL geometries and
frequencies. The correction is called **interpolated single-point energies**
(ISPE).

## Using it

Pass the high-level engine to `Reaction` with `high_level=`. Give the products,
because the correction needs the HL energy at both ends of the path.

```python
from pyvtst import Reaction
from pyvtst.engines import PySCFEngine

rxn = Reaction(
    [h2, h],
    h3_guess,
    PySCFEngine("B3LYP", "def2-SVP"),
    products=[h2, h],
    high_level=PySCFEngine("CCSD(T)", "cc-pVDZ", frozen_core=True),
    store="h3.h5",
)

tst = rxn.rates([300, 500, 1000])  # TST with the HL barrier
cvt = rxn.rates([300, 500, 1000], theory="cvt", tunneling="sct")
print(cvt.dual_level.barrier_ll_kcal, cvt.dual_level.barrier_hl_kcal)
```

All theories and all tunneling methods accept a high level. `result.barrier_kcal`
is the HL barrier. `result.dual_level` holds the LL and HL energies, both
barriers, and the ISPE nodes with `s0` and `L`. It also holds `s_tst` and
`v_max_kcal`, which [Conventional TST on a corrected path](#tst-on-a-corrected-path)
explains.

Two arguments of `rates()` control the correction for a calculation that needs
a path (CVT, ICVT, µVT, ZCT and SCT):

```python
cvt = rxn.rates(
    [300, 500, 1000],
    theory="cvt",
    high_level_points=2,  # 2 HL points on each side of the TS (default: 3)
    ispe_range=0.8,  # L in bohr (default: from the LL barrier)
)
```

`high_level_points` is a count, or a list of s values in bohr such as
`[-0.3, 0.2]`. Each value moves to the nearest path point, so an HL energy
always sits at a geometry that has an LL energy. `dual_level_path()` returns
the corrected path. Plot it or print its table:

```python
path = rxn.dual_level_path(high_level_points=2)
print(path.table())
```

## Theory

ISPE replaces the LL energy at each path point $s$ with

$$
V(s) = V^\mathrm{LL}(s) + \Delta V\bigl(z(s)\bigr),
\qquad \Delta V = E^\mathrm{HL} - E^\mathrm{LL}.
$$

The HL energy is known only at a few geometries: the reactants, the
transition state, the products and the selected path points. These are the
*nodes*. A spline under tension connects the nodes. It uses the mapped
coordinate

$$
z(s) = \frac{2}{\pi}\arctan\frac{s - s_0}{L}.
$$

The map sends $s = -\infty$ to $z = -1$ and $s = +\infty$ to $z = +1$. The
reactants and the products are the nodes at the two ends. Each of them holds
the sum of $\Delta V$ over its species.

### The curve between the nodes

The curve passes through every node, and its first and second derivatives are
continuous. Each interval between two nodes has a tension factor $\sigma$. With
$\sigma = 0$ the curve on the interval is a cubic polynomial, and with a large
$\sigma$ it is close to a straight line. PyVTST uses the smallest $\sigma$ that
keeps the shape of the nodes: where they rise or fall, the curve does the same,
and where they are convex or concave, so is the curve. This prevents most of the
false maxima and minima that a plain cubic spline makes near a steep step. The
method is that of R. J. Renka, SIAM J. Sci. Stat. Comput. 8, 393 (1987), and
ACM Trans. Math. Softw. 19, 81 (1993). There is nothing to set.

Between the nodes the correction is an estimate. Add high-level points near the
maximum of the corrected path until the rate constant no longer changes.

### The values of s0 and L

The rule for $s_0$ and $L$ uses the LL energies of the reactants $V_R$, the
transition state $V_{TS}$ and the products $V_P$.
It also uses the magnitude $\omega$ of the LL imaginary frequency, without the
frequency scale factor, and $\mu = 1$ amu:

$$
s_{A0} = -\sqrt{\frac{V_{TS} - V_R}{\mu\omega^2}},\qquad
s_{B0} = +\sqrt{\frac{V_{TS} - V_P}{\mu\omega^2}},
$$

$$
s_A = -\min(|s_{A0}|, 2 s_{B0}),\qquad
s_B = \min(2|s_{A0}|, s_{B0}),
$$

$$
s_0 = \frac{s_A + s_B}{2},\qquad L = \frac{|s_A| + s_B}{2}.
$$

Use `ispe_range=` to set $L$ yourself. $s_0$ always follows the rule. The rule
needs an LL barrier above the reactants and above the products. If it is not,
`rates()` raises `ValueError`.

### Reactants and products as nodes

PyVTST uses the reactants and the products as the nodes at $z = \mp 1$. The
whole path stays usable, and the correction goes to the right limit at both
ends. For this reason, a dual-level path calculation needs products.

### Size-consistent shifts

If the HL energy is the LL energy plus a constant for each atom, $\Delta V$ is
the same constant at every node, because the number of atoms does not change
in the reaction. The correction then changes no barrier and no rate constant.
The tests check this limit to a relative $10^{-10}$.

(tst-on-a-corrected-path)=
## Conventional TST on a corrected path

The LL transition state is not always the top of the corrected profile. The
correction can move the maximum of $V_\mathrm{MEP}$ to the reactant side or to
the product side. A TST rate constant at the LL saddle point is then much too
large.

For a calculation that needs a path, the conventional TST rate constant `k_tst`
is the generalized TST rate constant at $s_\mathrm{max}$, the maximum of the
corrected $V_\mathrm{MEP}$. When the highest path point is the transition
state, $s_\mathrm{max} = 0$, and `k_tst` is the ordinary conventional TST value.
With `theory="tst"` and ZCT or SCT, the transmission coefficient refers to the
same $s_\mathrm{max}$.

When $s_\mathrm{max}$ is not 0, `rates()` warns and gives its position and
energy. A variational theory is then the better choice: it looks for the
highest free energy, not only the highest potential energy, at each
temperature.

`result.dual_level.s_tst` is $s_\mathrm{max}$ in bohr, and
`result.dual_level.v_max_kcal` is the corrected $V_\mathrm{MEP}$ there, relative
to the reactants. The report file of an input file prints both with the ISPE
nodes:

```text
conventional TST dividing surface: s = ... bohr
maximum of the corrected V_MEP: ... kcal/mol above the reactants
```

A calculation without a path (TST with no, Wigner or Eckart tunneling) has no
corrected profile. It uses the LL saddle point, `s_tst` is 0 and `v_max_kcal`
is `None`.

## What the high level computes

The high-level engine is always asked for energies only. It never computes a
gradient or a Hessian. For each reaction, the cost is one HL single point for:

- each reactant, the transition state and each product, and
- each selected path point (6 for the default, 3 on each side).

Each result goes to the store under the HL level. A repeated calculation costs
nothing. A store that holds an LL-only calculation stays valid, because the LL
keys do not change.

The HL energy needs no gradient. For this reason, methods without analytic
gradients are useful as a high level, for example CCSD(T) in `PySCFEngine`; see
[Engines](engines.md).

## Input files

Add a `[high_level]` table and, for each job, the optional keys
`high_level_points` and `ispe_range`. See [Input files](inputfile.md#high_level).
