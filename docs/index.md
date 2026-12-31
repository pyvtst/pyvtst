---
html_theme.sidebar_secondary.remove: true
---

# Reaction rate constants with Python

```{raw} html
<p class="pyvtst-lead">
  PyVTST computes thermal rate constants for gas-phase chemical reactions with
  conventional and variational transition state theory.
</p>
<p class="pyvtst-buttons">
  <a class="pyvtst-button pyvtst-button-main" href="quickstart.html">Quickstart</a>
  <a class="pyvtst-button" href="user/index.html">User Guide</a>
  <a class="pyvtst-button" href="api.html">API reference</a>
</p>

<div class="pyvtst-features">
  <div class="pyvtst-feature">
    <h3>Variational theory</h3>
    <p>Conventional TST and canonical, improved canonical and microcanonical
    variational TST (CVT, ICVT and µVT) on the minimum-energy path.</p>
  </div>
  <div class="pyvtst-feature">
    <h3>Tunneling</h3>
    <p>Wigner and Eckart corrections, and the multidimensional zero-curvature
    and small-curvature methods (ZCT and SCT).</p>
  </div>
  <div class="pyvtst-feature">
    <h3>Dual level</h3>
    <p>A high-level method, such as CCSD(T), corrects the barrier and the path
    energies with interpolated single-point energies.</p>
  </div>
  <div class="pyvtst-feature">
    <h3>Your quantum chemistry program</h3>
    <p>Energies, gradients and Hessians come from PySCF, Gaussian 16 or
    ORCA 6. Results are cached, so a stopped run continues.</p>
  </div>
  <div class="pyvtst-feature">
    <h3>Python or an input file</h3>
    <p>Use the Python API in a script or a notebook, or run the
    <code>pyvtst</code> command with one TOML input file.</p>
  </div>
  <div class="pyvtst-feature">
    <h3>Validated</h3>
    <p>Compared with Polyrate 2023 for six reactions. See the
    <a href="user/validation/index.html">validation pages</a>.</p>
  </div>
  <div class="pyvtst-feature">
    <h3>From reaction to Arrhenius fit</h3>
    <p>Optimizes the stationary points, traces the path, and fits the rate
    constants. Several channels give branching ratios.</p>
  </div>
  <div class="pyvtst-feature">
    <h3>Small and typed</h3>
    <p>The core needs only NumPy and SciPy. The code is tested and
    type-checked with mypy in strict mode.</p>
  </div>
  <div class="pyvtst-feature">
    <h3>Free and open source</h3>
    <p>Developed on <a href="https://github.com/pyvtst/pyvtst">GitHub</a>
    and distributed under the BSD 3-Clause license.</p>
  </div>
</div>
```

## Install

```bash
pip install "pyvtst[pyscf,geometric,hdf5]"
```

The [installation page](user/install.md) lists all optional extras.

```{toctree}
:hidden:

quickstart
user/index
api
contributing
```
