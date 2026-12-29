# Power spectra

Handling and computing power spectra

The power spectrum is the input of many functions in **sif**, which however 
cannot compute it by itself from a cosmology. The library offers a data
structure to handle power spectra (k, pk and metadata), with useful I/O and
integration into the library's ecosystem, and can
[measure](#measuring-the-power-spectrum) the power spectrum of a density field.

**pysif** also has an exclusive module (`pysif.power`) that
wraps some packages that compute the power spectrum into a single, uniform API
and adds some useful features. The goal of `pysif.power` is not to replace the 
original APIs, but rather to provide a simple way to compute the power spectrum 
in the most common scenarios; therefore, some 'exotic' features are deliberately
not available.

## Data structure and I/O

A power spectrum can be represented with the `sif_power_spectrum_t`
(`pysif.PowerSpectrum`) structure, which contains the arrays for k and pk and
a metadata table with the cosmological parameters, its units and more. This object
can be constructed from two arrays, by loading the power spectrum from a file,
or via the `pysif.power` module.

::::{tab-set}

:::{tab-item} Python
```python
import pysif

# build it from arrays
ps = pysif.power_spectrum_from_numpy(k, pk, z=0.0, units="h")

# load it from a file
ps = pysif.io.read_power_spectrum_ascii("path", format="k pk", units="h", z=0.0)

# save it into a file
pysif.io.write_power_spectrum_hdf5("path", ps)
```
:::

:::{tab-item} C
```c
#include "sif/io/hdf5_io.h"
#include "sif/io/power_spectrum_io.h"
#include "sif/structures/power_spectrum.h"

// build it from arrays: n_k wavenumbers at one redshift
sif_power_spectrum_t* ps = sif_power_spectrum_alloc(n_k, 1, SIF_PK_UNITS_H);
const sif_real z[] = {0};
if (sif_power_spectrum_assign(ps, k, pk, z) != SIF_OK) {
  // handle the error
}
sif_power_spectrum_free(ps);

// load it from a file
ps = sif_power_spectrum_read_ascii("path", "k pk", SIF_PK_UNITS_H, z, 1);

// save it into a file
if (sif_power_spectrum_write_hdf5("path", ps) != SIF_OK) {
  // handle the error
}
sif_power_spectrum_free(ps);
```
:::


:::: 

:::{admonition} pysif.PowerSpectrum
:class: note
The `pysif.PowerSpectrum` object can be used like a tuple that contains (k, pk)
so that 
```python
k, pk = ps

pysif.model.sigma(*ps, radii)
```
are both valid and correctly parsed by LSPs.
:::

## Measuring the power spectrum

`pysif.measure.power_spectrum()` (`sif_power_spectrum_grid()` in C) measures the
power spectrum of a [grid](./fields.md#grids) over a periodic box. The grid can
contain a density or a density contrast.

::::{tab-set}

:::{tab-item} Python
```python
import numpy as np
import pysif

grid = pysif.Grid(n_cells=512, box_length=box_length)
grid.assign(field, "tsc", interlace=True)

# bins one fundamental mode wide, up to Nyquist
ps = pysif.measure.power_spectrum(grid, z=0.0, units="h")

# or custom bins
k_f = 2 * np.pi / box_length
k_edges = np.geomspace(k_f, 200 * k_f, 21)
ps = pysif.measure.power_spectrum(grid, k_edges, z=0.0, units="h")

k, pk = ps
error = pk * np.sqrt(2 / ps.n_modes)  # for a Gaussian field
```
:::

:::{tab-item} C
```c
#include "sif/measure/power_spectrum.h"
#include "sif/structures/grid.h"

sif_grid_t* grid = sif_grid_alloc(512, (sif_real)box_length);
if (!grid || sif_grid_assign(grid, field, SIF_ASSIGNMENT_TSC,
               SIF_GRID_INTERLACE) != SIF_OK) {
  // handle the error
}

// bins one fundamental mode wide, up to Nyquist
sif_power_spectrum_t* ps =
  sif_power_spectrum_grid(grid, NULL, 0, 0.0f, SIF_PK_UNITS_H, 0);
if (!ps) {
  // handle the error
}

sif_power_spectrum_free(ps);
sif_grid_free(grid);
```
:::

::::

The result is a power spectrum object of kind `'measured'`. `k` is the mean
wavenumber of the modes of each bin, and two more arrays describe the
measurement:

- `n_modes`: the modes averaged in each bin, with $\mathbf{k}$ and $-\mathbf{k}$
    both counted.
- `shot_noise`: the Poisson shot noise in each bin, in the units of `pk`. It is
    `None` (`NULL` in C) if the grid does not know it, as when it is built from an
    array without giving `shot_noise`.

The redshift and the units of the box are not known to the grid, and are
required.

:::{admonition} The shot noise is not subtracted
:class: warning
`pk` contains the shot noise. If the particles are a Poisson sampling of the
field, it can be removed with `pk - ps.shot_noise`.
:::

The assignment to the grid leaves two effects on the power spectrum:

- The **window** of the scheme suppresses the power at small scales. It is
    divided out by default, and kept with `deconvolution='none'`
    (`SIF_POWER_SPECTRUM_KEEP_WINDOW` in C), which is the right choice for values
    that were not assigned from particles.
- The **aliasing** adds the power beyond the Nyquist wavenumber to the one below.
    It is not corrected, and the measurement prints a warning with the range of
    $k$ where it matters.

`shot_noise` includes both, so it is not constant close to Nyquist. This is how
much the aliasing raises the power in the last quarter of the wavenumbers below
Nyquist, for a nonlinear matter power spectrum at $z=0$ on cells of 2 Mpc/h:

| Scheme | Plain | Interlaced |
| - | - | - |
| CIC | 12% | 0.1% |
| TSC | 6% | < 0.01% |

A grid with interlacing is therefore recommended to measure the power spectrum,
especially close to Nyquist.

## Computing spectra with **pysif**

The `pysif.power` module wraps other Python packages into a simple and standard
API, directly integrated into the **pysif** ecosystem. The backends (i.e. 
the packages that actually compute the results) are not dependencies of **pysif**
and must be installed separately. The backend is chosen with the `backend` 
parameter, and using a backend that is not installed triggers an `ImportError`.

The parameters of the model are given in a dictionary, `cosmology`. The `model` parameter specifies the assumed cosmological model,
which sets some of them to specific values, and all the parameters required by a
model must be in the dictionary. The two exceptions are `nu_hierarchy` and
`species`, which are not required when `m_nu=0` (the only default parameter). A
parameter fixed by the model can be given with the same value only.

| Parameter | `model='lcdm'` | `model='klcdm'` | `model='w0wacdm'` | `model='kw0wacdm'` |
| - | - | - | - | - |
| `k` | required | required | required | required |
| `z` | required | required | required | required |
| `units` | required | required | required | required |
| `backend` | required | required | required | required |
| `species` | if `m_nu > 0` | if `m_nu > 0` | if `m_nu > 0` | if `m_nu > 0` |
| **`cosmology`** | | | | |
| `h` | required | required | required | required |
| `Omega_b`, `Omega_cdm` or `omega_b`, `omega_cdm` | required | required | required | required |
| `n_s` | required | required | required | required |
| `A_s` or `sigma8` / `sigma12` | required | required | required | required |
| `m_nu` [eV] | default `0` | default `0` | default `0` | default `0` |
| `nu_hierarchy` | if `m_nu > 0` | if `m_nu > 0` | if `m_nu > 0` | if `m_nu > 0` |
| `w0`, `wa` | `-1`{.fixed}, `0`{.fixed} | `-1`{.fixed}, `0`{.fixed} | required | required |
| `Omega_k` or `omega_k` | `0`{.fixed} | required | `0`{.fixed} | required |
| `alpha_s` | `0`{.fixed} | `0`{.fixed} | `0`{.fixed} | `0`{.fixed} |
| `k_pivot` [1/Mpc] | `0.05`{.fixed} | `0.05`{.fixed} | `0.05`{.fixed} | `0.05`{.fixed} |
| `de_model` | `'fluid'`{.fixed} | `'fluid'`{.fixed} | `'ppf'`{.fixed} | `'ppf'`{.fixed} |
| `T_cmb` [K] | `2.7255`{.fixed} | `2.7255`{.fixed} | `2.7255`{.fixed} | `2.7255`{.fixed} |
| `N_eff` | `3.044`{.fixed} | `3.044`{.fixed} | `3.044`{.fixed} | `3.044`{.fixed} |
| `Y_He` | `'bbn'`{.fixed} | `'bbn'`{.fixed} | `'bbn'`{.fixed} | `'bbn'`{.fixed} |

The units of the output (k, pk) couple, and of the input `k`, are set by
`units`: `'h'` (h/Mpc) or `'physical'` (1/Mpc). They do not depend on how the
densities are given. The normalisation of the power spectrum can either be
specified with $A_s$, or $\sigma_{8}$ (8 Mpc/h) or $\sigma_{12}$ (12 Mpc); $A_s$
is used over the others.

After the computation, the units of a power spectrum are carried inside the 
object and can be easily converted using the helper functions
```python
# from physical to h units
ps_h_units = pysif.power.to_h_units(ps_phys_units)

# from h units to physical
ps_phys_units = pysif.power.to_physical(ps_h_units)
```

The cosmology is carried as well, in `params`:
```python
vsf = pysif.model.size_function_evm(*ps_h_units, radii, delta_nl=-0.7,
                                    cosmology=ps_h_units.params)

# a power spectrum computed elsewhere
ps = pysif.power_spectrum_from_numpy(k, pk, z=0.0, units='h', cosmology=cosmology)
```

This is a comparison between the raw `camb` API and the `pysif.power` wrapper
on the same task of computing a power spectrum in physical units

::::{tab-set} 

:::{tab-item} CAMB
```python
import camb
import numpy as np

k = np.logspace(-3, 2, 600)
z=0

pars = camb.CAMBparams()
pars.set_cosmology(
    H0=67,
    ombh2=0.02244,
    omch2=0.1206,
    mnu=0
)
pars.InitPower.set_params(As=2.127e-9, ns=0.96)

pars.set_matter_power(redshifts=[z], kmax=np.max(k) * 1.1)

results = camb.get_results(pars)

pk_interp = results.get_matter_power_interpolator(
    nonlinear=False,
    hubble_units=False,
    k_hunit=False
)

pk = pk_interp.P(z, k)
```
:::

:::{tab-item} `pysif.power`
```python
import pysif
import numpy as np

k = np.logspace(-3, 2, 600)

cosmology = dict(h=0.67, omega_b=0.02244, omega_cdm=0.1206, n_s=0.96,
                 A_s=2.127e-9)
ps = pysif.power.matter_linear(k, 0.0, cosmology, model='lcdm',
                              units='physical', backend='camb')
```
:::

::::

### Extra functionalities

The `pysif.power` module adds a couple of useful functionalities on top of the
original programs.

- Power spectra without massive neutrinos can be directly computed for 
    $-1 < z < 0$. In particular, the $z=0$ spectrum is rescaled with the growth
    factor computed at the requested redshift, obtained by solving the equation
    
    $$
    \frac{d^2 D}{d(\ln a)^2} + \left(2 + \frac{d\ln E}{d\ln a}\right)\frac{dD}{d\ln a}
    = \frac{3}{2}\,\Omega_m(a)\,D,
    \qquad D(1) = 1,\quad D'(1) = f_0
    $$

    $$
    P(k, z) = P(k, 0)\,D^2(z), \qquad E = H/H_0
    $$

    The same rescaling can be applied to any other redshift $z > -1$ with

    ```python
    ps_ic = pysif.power.rescale(ps_z0, 99.0, method='no-radiation')
    ```

    which uses the same growth factor computation. `method` is a required
    parameter and sets the content of $E$:
    - `'no-radiation'`: matter, curvature, dark energy
    - `'radiation'`: matter, curvature, radiation, massless neutrinos, dark energy

    The cosmology is the one in the `params` of the power spectrum object, or
    the one given with `cosmology` if the object has none; the new object also
    records the rescaling through `rescaled_from_z` and 
    `rescaled_method`. Massive neutrinos are not supported

    :::{admonition} Rescaling vs computing at the redshift
    :class: warning
    The results obtained with the rescaling are deliberately different from the
    ones obtained from the spectrum computed at the requested redshift.
    :::


- The computed power spectra are cached on disk, and subsequent computations with
    the same parameters are skipped in favour of the cached files. The cache
    can be disabled for a single run with `cache=False` or persistently from 
    the [settings](./settings.md). The cache is always disabled for emulators.


### Supported backends

This is a list of the currently supported backends:

- [CAMB](https://camb.readthedocs.io/en/latest/) - `backend='camb'`
    
    Supports: 
    - $\Lambda$CDM, w0waCDM, curvature models
    - Massive neutrinos

    Typical time per call (Apple M1, 8 threads): 60 ms for k up to 10 h/Mpc,
    0.3 s up to 100 h/Mpc; about twice that with massive neutrinos. 

    Install with
    ```shell
    pip install camb
    ```
    Credits: [Lewis, 2026](https://arxiv.org/abs/2607.14854)

- [CosmoBolognaLib](https://federicomarulli.gitlab.io/CosmoBolognaLib/) CAMB emulator - `backend='cbl_emulator'`

    Supports:
    - $\Lambda$CDM, w0waCDM, curvature models

    Limitations:
    - $0.0136 < \omega_b < 0.0318$
    - $0.027 < \omega_{cdm} < 0.318$
    - Massless neutrinos only
    - $1.5\times10^{-4}\; \mathrm{1/Mpc} < k < 75\; \mathrm{1/Mpc}$

    Typical time per call: 0.2 ms (600 wavenumbers, one redshift).

    Install with
    ```shell
    git clone https://gitlab.com/federicomarulli/CosmoBolognaLib.git
    cd CosmoBolognaLib
    make
    make python PY=python3
    export PYTHONPATH="$PWD/Python${PYTHONPATH:+:$PYTHONPATH}"
    ```

    Credits: [Marulli et al., 2016](https://arxiv.org/abs/1511.00012), Emmanuel Agati
