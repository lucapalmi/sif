# pysif.wpow -- API notes (scratch, not committed)

A Python-only module that wraps external Boltzmann codes to produce a power
spectrum for sif. sif itself stays P(k)-agnostic: everything else keeps taking
`(k, pk)` arrays.

## Principles

- **A wrapper, and named as one:** `pysif.wpow`.
- **Functional:** the user never builds or calls methods on an object. Every
  power spectrum comes out of a `wpow` function and goes back into one.
- **No hard dependencies:** backends are imported inside the function that
  needs them. Missing backend -> `ImportError`, e.g.
  `camb backend: camb not installed. Install it with pip install camb.`
  Optional extras in pyproject (`pip install pysif[camb]`); the wheel and a
  plain `pip install pysif` are unchanged.
- **One syntax for every backend:** one function per *kind* of spectrum, with
  a `backend=` argument; sif's parameter names, translated per backend.

## Functions

Two functions per kind of spectrum, like `exodus` / `exodus_raw`:

```python
ps = pysif.wpow.matter_linear(k, z=0.0, model="lcdm", backend="camb",
                              h=..., Omega_b=..., Omega_cdm=..., n_s=...,
                              A_s=...)
ps = pysif.wpow.matter_linear_raw(k, z=0.0, backend="camb", <every parameter>)
# later: matter_nonlinear / matter_nonlinear_raw, ...

ps_h   = pysif.wpow.to_h_units(ps)   # k / h, P * h^3   (exact: h is stored)
ps_phy = pysif.wpow.to_physical(ps)  # k * h, P / h^3
```

- `k`: the user's array, returned exactly as given (no resampling).
- `z`: a number -> P shaped (n_k,); an array -> P shaped (n_z, n_k).
  One backend run for all redshifts.

## The PowerSpectrum object

Carries its own metadata, for I/O. Unpacks as `k, pk = ps`, so it goes
straight into the existing sif functions.

Fields (draft): `k`, `pk`, `z`, `units` ("h" | "physical"), `kind`
("matter_linear", ...), `species`, `params` (as given), `backend`,
`backend_version`, `sif_version`.

## Parameters

**No defaults** for anything that defines the cosmology: `h`, the two
densities, `n_s` and the normalisation are always required. The only default
is `m_nu = 0`; once `m_nu > 0`, the neutrino parameters (mass split, `species`)
become required too.

### Models and the raw function

- `model=` is an argument, not part of the function name (kinds x models
  functions would grow twice over).
- **`_raw`: no defaults at all.** Everything the backend receives is required:
  - `h`, densities, `n_s`, `A_s` or the system's sigma;
  - `Omega_k` / `omega_k` (same naming rule as the other densities), `w0`,
    `wa`;
  - `T_cmb`, `N_eff`;
  - `m_nu`; if > 0, the mass split ("degenerate" | "normal" | "inverted") and
    `species`;
  - `alpha_s` (running), `k_pivot`;
  - `Y_He`: a number or `"bbn"` (derived by CAMB from BBN);
  - the dark-energy perturbation model ("fluid" | "ppf").
  CMB-only parameters (`tau`, ...) are not taken: no effect on matter P(k).
- **Models fix values, they do not default them** (what the name means):
  - `"lcdm"`: flat, `w0 = -1`, `wa = 0`, `N_eff = 3.044`, `T_cmb = 2.7255`,
    `Y_He` from BBN, no running. Free: `h`, densities, `n_s`, normalisation,
    `m_nu` (default 0, + neutrino parameters when > 0). `k_pivot`: CAMB's
    0.05 /Mpc.
  - `"w0wacdm"`: as `"lcdm"`, with `w0` and `wa` required; PPF dark-energy
    perturbations (w may cross -1).
- All values, fixed ones included, go into the object's metadata: the cache
  and the saved files always see the full set, and an `"lcdm"` spectrum equals
  a `_raw` spectrum with the same numbers.

### Units follow the density names

Two systems; the user gives one, and the units of the input `k` and of the
output follow from it:

| system   | densities                        | k in  | P in        | sigma  |
|----------|----------------------------------|-------|-------------|--------|
| comoving | `Omega_b`, `Omega_cdm` (fraction)| h/Mpc | (Mpc/h)^3   | `sigma8` (8 Mpc/h) |
| physical | `omega_b`, `omega_cdm` (= Omega h^2) | 1/Mpc | Mpc^3    | `sigma12` (12 Mpc) |

- One name per quantity (as in CLASS): no `omega_c` alias.
- `h` is always required, in both systems.
- **Mixing systems is an error** (`Omega_cdm` with `omega_b`): no guess about
  the output units.
- The docstring must say loudly that `k` is read in the units of the chosen
  system.

### Normalisation

- `A_s` works in both systems and has priority.
- The sigma matches the system: `sigma8` with comoving densities, `sigma12`
  with physical ones. The other one is an error (as for mixed densities).
- `A_s` together with the system's sigma: warning, `A_s` is used.

### Neutrinos

- Massless by default (unlike CAMB's default 0.06 eV).
- `m_nu` (sum of masses, default 0), `N_eff` (default 3.044).
- With `m_nu > 0`: `species=` "cb" (CDM + baryons, default) or "m" (total
  matter).

## I/O (in pysif.io, not wpow)

The power spectrum object is part of the main library (C and Python); `wpow`
only computes. Same conventions as the other io functions:

```python
pysif.io.write_power_spectrum_hdf5(path, ps)
ps = pysif.io.read_power_spectrum_hdf5(path)
pysif.io.write_power_spectrum_ascii(path, ps)
ps = pysif.io.read_power_spectrum_ascii(path, format=None)
```

- One reader for every kind: the kind is in the object and in the file.
- **HDF5:** group `/power_spectrum`, metadata as attributes; can share a file
  with `/catalogue` (a P(k) saved next to its catalogue).
- **ASCII, sif header:** metadata in the header, `format=None` reads it back.
- **ASCII, foreign file** (raw CAMB/CLASS table): `format="* k pk"` as for
  catalogues and fields.
  - `units=` ("h" | "physical") required when there is no sif header: error if
    missing.
  - Several redshifts: repeated `pk` tokens (`"k pk pk pk"`), with `z=` given
    by the user.
- Later (not a priority): `pysif.power_spectrum_from_numpy(k, pk, ...)`, like
  `field_from_numpy` / `catalogue_from_numpy`; the foreign-ASCII reader is
  already most of it.

### C side

`sif_power_spectrum_t`: `n_k`, `n_z`, `k`, `pk`, `z`, `units`, `kind`,
`species`, `backend`, `backend_version`, and the cosmological parameters as a
generic list of name/value pairs (C stores and writes them, never interprets
them). No backends in C; the struct is the metadata carrier and the io unit.

## Cache (on disk, no in-memory cache)

- **Key:** SHA-256 of
  - the parameters after defaults are filled (omitted `m_nu` == `m_nu=0`);
  - units system, kind, species;
  - backend and backend version (a CAMB update invalidates);
  - accuracy settings;
  - z and k as raw bytes;
  - a wrapper version, bumped whenever the translation to a backend changes
    (so a wrapper bug fix does not keep serving the old results).
  The hash is the filename.
- **Format:** binary, for speed.
- **Writes:** to a temporary name, then renamed (job arrays writing the same
  key at once never leave half a file). A failed read is a miss.
- **Hits:** `touch` the file.
- **Eviction:** files untouched for more than `cache_max_age_days` (setting,
  default 30) are removed at the **first cache use** in a process, at most
  once a day (a stamp file), so every other run costs one stat.
- **Settings:** `pk_cache_directory` (default `$SIF_HOME/pk_cache`; the
  existing `cache_directory` is the grid cache's and stays as is),
  `pk_cache_enabled` (default on), `cache_max_age_days`. Per call:
  `cache=False`.
- **Backends declare whether they are cached:** emulators are not (faster to
  recompute than to read).

## sif_clean()

A general cleaning function in C (with Python binding), not only for the P(k)
cache:

- the P(k) cache, by age;
- leftovers in `scratch_directory` from crashed `save_memory` runs (nothing
  cleans those today);
- the grid cache only on request (documented as never evicted), e.g.
  `sif_clean(max_age, include_grids)`.

Called automatically by the P(k) cache (as above), and by hand with its own
age threshold.

## Backend details

- **CAMB:** always set CAMB's internal `kmax` to at least `max(k)` plus a
  margin, so no value returned is CAMB's silent extrapolation.

## Open

- Further backends (after CAMB): CLASS (`classy`), Eisenstein-Hu in NumPy (no dependency;
  lets the tests run everywhere).
