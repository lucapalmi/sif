# Size function models

Three models to predict the void size function from the **linear** power
spectrum.

## SvdW and Vdn

The excursion-set model with a constant void barrier and a collapse barrier
$\delta_c$ (void-in-cloud), mapped to Eulerian radii by spherical expansion.
Svdw ([Sheth & van de Weygaert, 2004](https://arxiv.org/abs/astro-ph/0311260)) 
conserves number, Vdn ([Jennings et al., 2013](https://arxiv.org/abs/1304.6087)) volume.

:::::{tab-set}

::::{tab-item} Python
```python
import pysif

# k [h/Mpc], pk [(Mpc/h)^3], radii [Mpc/h]
vsf = pysif.model.size_function_svdw(k, pk, radii, delta_nl=-0.7,
                                     delta_c=1.686)
vsf = pysif.model.size_function_vdn(k, pk, radii, delta_nl=-0.7)
print(vsf.r_centres, vsf.vsf)
```
::::

::::{tab-item} C
```c
#include "sif/model/size_function.h"

sif_size_function_t* vsf = sif_size_function_vdn(k, pk, n_k, radii,
  n_radii, -0.7f, 1.686f, 0.0f, NULL, SIF_DEFAULT);
```
::::

:::::

| Argument | | |
|---|---|---|
| `delta_nl` | | **non-linear** void threshold |
| `delta_c` | | collapse barrier |
| `method` | `"b94"` (default) | linear ↔ non-linear mapping: Bernardeau 1994 fit |
| | `"eds"` | exact, Einstein-de Sitter |
| | `"lcdm"` | exact, flat ΛCDM; needs `omega_m` at the voids' epoch |
| `units` | `"ln_r"` (default) | `dn/dlnR` |
| | `"r"` | `dn/dR` |

## EVM

The excursion-peak model calibrated on simulations, with an effective mapping
to non linear space

:::::{tab-set}

::::{tab-item} Python
```python
vsf = pysif.model.size_function_evm(k, pk, radii, delta_nl=-0.7, h=0.67)
```
::::

::::{tab-item} C
```c
sif_size_function_t* vsf = sif_size_function_evm(k, pk, n_k, radii,
  n_radii, -0.7f, 0.67f, 0.0f, NULL, SIF_DEFAULT);
```
::::

:::::

- `h` is needed for $\sigma_{12}$, $\sigma$ at 12 Mpc, which the barrier
  scales with.
- `method` and `units` as for SvdW and Vdn.
- Domain $\sigma_{12}$ 0.39-1.0 and, at z = 0, $-0.84 < \delta_{\rm NL} < -0.19$;
  outside it sif warns.

## Multiplicity function

The SvdW and Vdn analytical formula assumes uncorrelated steps of the random 
walk (sharp-k filter). Voids are better represented by a top-hat filter, 
whose steps are correlated and have no closed form. `multiplicity=` selects
how the multiplicity function is computed.

| `multiplicity` | | Models |
|---|---|---|
| `"analytic"` | the sharp-k formula | SvdW, Vdn (default) |
| `"montecarlo"` | correlated top-hat walks | all |
| `"emulator"` | the Monte Carlo, emulated | all; EVM default |

### Monte Carlo

Random walks of the top-hat smoothed field, drawn with its covariance between
every pair of radii. `n_paths` is required, `seed` optional; both are ignored
by the other sources. The Monte Carlo computation is the one developed by
[Verza et al., 2024](https://arxiv.org/abs/2401.14451).

:::::{tab-set}

::::{tab-item} Python
```python
vsf = pysif.model.size_function_vdn(k, pk, radii, delta_nl=-0.7,
                                    multiplicity="montecarlo",
                                    n_paths=10**6, seed=1)
```
::::

::::{tab-item} C
```c
const sif_vsf_montecarlo_t mc = {.n_paths = 1000000, .seed = 1};
sif_size_function_t* vsf = sif_size_function_vdn(k, pk, n_k, radii,
  n_radii, -0.7f, 1.686f, 0.0f, &mc, SIF_VSF_MULT_MONTECARLO);
```
::::

:::::

Expect several seconds from $10^6$-$10^7$ walks, depending on your hardware.

### Emulator

A neural network trained on converged Monte Carlo runs: the same answer in
~0.2 ms.

```python
vsf = pysif.model.size_function_vdn(k, pk, radii, delta_nl=-0.7,
                                    multiplicity="emulator")
if not vsf.domain["in_domain"]:
    print("outside the trained domain, expect", vsf.domain["expected_error"])
```

**Accuracy**, against $10^{10}$-path Monte Carlo: 0.04% median, 0.10% rms
(0.13% with void-in-cloud).

Any call outside the trained domain is flagged: `SizeFunction.domain` reports
`in_domain`, `n_bins_outside` and the `expected_error`. It is `None` when the
emulator was not used.

## Repeated evaluations for MCMC

For inference, where the model runs once per step of a chain, build a
`VarianceKernel` once: a linear map from P(k) on fixed nodes to $\sigma(R)$.
Building it takes ~80 ms; each spectrum then costs ~0.1 ms instead of a full
integration.

:::::{tab-set}

::::{tab-item} Python
```python
kernel = pysif.model.VarianceKernel()

for theta in chain:
    pk = linear_pk(theta, kernel.k)    # P(k) on the kernel's nodes, from any source
    vsf = pysif.model.size_function_evm(pk=pk, kernel=kernel, radii=radii,
                                        delta_nl=-0.7, h=0.67)
```
::::

::::{tab-item} C
```c
sif_variance_kernel_t* kernel = sif_variance_kernel_alloc(k, n_k, 0.5f,
  400.0f, 0.02f, SIF_DELTA_FILTER_TOP_HAT);

/* per step */
sif_walk_t* walk = sif_walk_pk(kernel, pk);  /* pk at kernel->k */
sif_size_function_t* vsf = sif_size_function_evm_walk(walk, radii, n_radii,
  -0.7f, 0.67f, 0.0f, NULL, SIF_DEFAULT);
sif_walk_free(walk);
```
::::

:::::

Every model takes `kernel=` with `pk=`, or the `Walk` itself, `walk=kernel(pk)`;
in C, `sif_size_function_*_walk()`.
