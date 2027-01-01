# Changelog

Current version: v0.7 release 0

## Unreleased

### Added

- `sif_power_spectrum_grid()` / `measure.power_spectrum()`
- `PowerSpectrum`: `n_modes`, `shot_noise`
- `Grid.shot_noise`, `shot_noise` of `grid_from_numpy()`
- `sif_size_function_set_t` / `pysif.SizeFunctionSet`
- `SizeFunction`: `units`, `source`, `join`, `n_boxes`, `volume`, `method`,
  `regions_per_side`, `n_regions`, `region_counts`, `covariance`,
  `covariance_error`
- `sif_size_function_inverse_covariance()`,
  `sif_size_function_set_inverse_covariance()` /
  `inverse_covariance()` of `SizeFunction` and `SizeFunctionSet`
- Size function set I/O: `write_`/`read_size_function_set_hdf5()` and `_fits()`
- Size functions as text: `write_`/`read_size_function_ascii()`,
  `write_`/`read_size_function_set_ascii()`
- `sif_size_function_survey_poisson()`, `sif_size_function_survey_covariance()`,
  `sif_size_function_set_survey_covariance()` /
  `measure.size_function_survey_poisson()`, `size_function_survey_covariance()`
- `SizeFunction.effective_volume`
- `sif_size_function_meta_*()` / `SizeFunction.metadata`, `set_metadata()`
- `Catalogue.radii_errors`, `r_error` of `catalogue_from_numpy()`
- `radii_errors` of `finders.exodus()`, `exodus_raw()`, `exodus_survey()` and
  `exodus_survey_raw()`, and of `finder` in sif-exodus configurations
- `sif_radii_errors()`, `sif_radii_errors_survey()` / `measure.radii_errors()`,
  `radii_errors_survey()`,
  `sif_catalogue_reserve_radii_errors()`
- `on_nodes` of `survey_effective_volume()`
- The emulator's domain report in size function files
- `sif_size_function_bins()` / `measure.size_function_bins()`
- `sif_size_function_poisson()` / `measure.size_function_poisson()`
- `sif_size_function_covariance()`, `sif_size_function_set_covariance()` /
  `measure.size_function_covariance()`
- `sif_version()` / `pysif.__version__`
- `sif_has_hdf5()`, `sif_has_fits()` / `pysif.HAS_HDF5`, `HAS_FITS`
- `sif_emulator_version()` / `model.EMULATOR_VERSION`; `emulator_version` in the
  emulator's domain report and in size function files

### Changed

- `SizeFunction.vsf` is now `values`, `err` is `poisson_error` (breaking)
- Models have no `counts` or `poisson_error`, instead of zeros (breaking)
- Excursion-set emulator v4 (0.03% median, 0.10% rms): rising and U-shaped
  barriers
- `SizeFunction` arrays are read-only
- `sif_survey_effective_volume()` / `measure.survey_effective_volume()`:
  `n_centres` instead of `subcell` (breaking)
- New layout of size function files; those of v0.7 are still read (breaking)
- `sif_size_function_bbks()` / `model.size_function_bbks()`,
  `sif_bbks_number_density_cumulative()` /
  `model.bbks_number_density_cumulative()`,
  `sif_bbks_number_density_differential()` /
  `model.bbks_number_density_differential()`: take the power spectrum,
  Gaussian window only (breaking)
- `sif/model/delta_moments.h` is now `sif/model/sigma.h` (breaking)

### Removed

- `SizeFunction.options`, `r_min` and `r_max` (breaking)
- `sif_size_function_survey()` / `measure.size_function_survey()` (breaking)
- `sif_size_function_catalogue()` / `measure.size_function_catalogue()`
  (breaking)
- `sif_size_function_combine()` / `measure.size_function_combine()` (breaking)
- `sif_delta_moments_t` / `measure.DeltaMoments` (breaking)
- `sif_delta_moments_grid()` / `measure.delta_moments_grid()` (breaking)
- `sif_delta_moments_pk()` / `model.delta_moments_pk()` (breaking)
- `sif_bbks_gamma()`, `sif_bbks_r_star()` (breaking)
- `sif_bbks_g()` / `model.bbks_g()` (breaking)

## v0.7.0 -- 24/12/2026

### Added

- `sif_power_spectrum_t` / `pysif.PowerSpectrum`; `pysif.power_spectrum_from_numpy()`
- `sif_power_spectrum_assign()`
- `pysif.grid_from_numpy()`, `pysif.Grid.to_numpy()`
- `pysif.Grid`: `values`, `content`, `n_cells`, `total_cells`, `box_length`, `cell_length`
- Power spectrum I/O: `write_`/`read_power_spectrum_hdf5()` and `_ascii()`
- `pysif.power`: CAMB and CosmoBolognaLib power spectra
- `pysif.power.rescale()`
- `model.expansion_rate()`, `hubble_rate()`, `Omega_m()`, `growth_factor()`,
  `growth_rate()`; `sif_cosmology_*()` in C
- `linearisation='exact'`: `'lcdm'`, extended to curved and w0wa cosmologies
- `sif_clean()` / `pysif.clean()`
- `sif_catalogue_select()` / `pysif.Catalogue.select()`
- Settings `log_level` and `threads` (`SIF_THREADS`)
- "Did you mean" suggestions for misspelt settings
- `sif_settings_reload()` / `pysif.reload_settings()`
- Build option `SIF_CONDA` (`SIF_CONDA=1 pip install .`)
- cfitsio 3 support

### Changed

- Nothing needs initialising: everything starts on first use
- The settings file is created on first use, not at `sif_system_finalise()`
- `sif_setting_set()` is for this process; `sif_setting_save()` writes the file
- `pysif.set_setting()` saves only with `persist=True`; takes bools and numbers
- pysif `log_level` is set through `logging.getLogger("pysif")`
- `sif_system_finalise()` leaves FFTW up
- `threads` no longer changes OpenMP's own thread count
- Retired settings and `threads` lines are commented out of the settings file
- `spherical_map_nonlinear()`, `spherical_map_linear()` and `bbks_g()` take arrays
- Shorter P(k)-table, grid and emulator warnings
- FITS catalogues: the `VOIDS` HDU is now `CATALOGUE` (breaking)
- HDF5 and FITS writers add to files sif did not create
- FITS writers fall back to text without cfitsio
- HDF5 and FITS writers fall back to text when sif did not write the group or HDU
- `sif-exodus`: no `run` section; `threads` and `log_level` in `settings`,
  `checkpoint` and `save_memory` in `finder`, `log_file` at the top level (breaking)
- `sif-exodus` refuses tracers outside the box (breaking)
- `sif-exodus`: `tune_fft = false` is `settings.fft_tuning_max_gib = 0` (breaking)
- Writers replace a file only once the new one is complete
- pysif refuses integers out of range, complex and date arrays (breaking)
- Cosmologies are one dict, `cosmology=`, in pysif: `comoving_distance()`,
  `convert_sky_coordinates()`, `to_sky()`, `to_cartesian()` (breaking)
- Densities are `Omega_*` or, as Omega h^2, `omega_*`, in pysif and `sif-exodus` (breaking)
- `Omega_k` in place of `omega_de` (breaking)
- `PowerSpectrum.params` is a cosmology, with the same names (`Omega_b`, `A_s`, ...)
- `power_spectrum_from_numpy()` and `read_power_spectrum_ascii()` take `cosmology=`
- `power.rescale()`, `to_h_units()` and `to_physical()` take `cosmology=`
- `sif_cosmology_t`: `Omega_m`, `Omega_k`, `Omega_r`, `w0`, `wa`, `h` (breaking)
- Spherical maps and size functions take a cosmology and a redshift in place of
  `omega_m` and `h` (breaking)
- pysif `method` is `linearisation` in spherical maps and size functions (breaking)
- `sif-exodus` catalogues: `frac_omega_m`, `frac_omega_k`, `frac_omega_r` (breaking)

### Removed

- `sif_system_init()` / `pysif.system_init()`, `sif_config_t`, `SIF_CONFIG_*`
- `sif_setting_override()` (now `sif_setting_set()`)
- `sif_log_level_get()` / `sif_log_level_set()` (now the `log_level` setting)
- `sif_init()` / `sif_finalise()` / `pysif.init()` / `pysif.finalise()`
- The grid cache (`grid_cache_enabled`, `cache_directory`)
- The `.xgrid` format: `sif_grid_write()`, `sif_grid_read()`, `sif_grid_read_into()`,
  `pysif.io.write_grid()`, `read_grid()` (breaking)
- `sif_field_wrap_periodic()`, `pysif.Field.wrap()`, `read_field(wrap=)` (breaking)

### Fixed

- Abort when planning FFTs from several threads at once
- Settings written while other threads read them
- `sif-exodus` ignored `settings.log_level` and `SIF_LOG_LEVEL`
- `sif-inspect --check` missed an ASCII header that doesn't match the first row
- NumPy scalars and 0-d arrays as metadata, attributes, FITS keywords, parameters and settings
- Reals in FITS headers lost digits
- Non-ASCII and overlong text in FITS headers was lost
- Long metadata strings in HDF5 and ASCII catalogues
- `write_field()` read past the end of columns shorter than `x`

## v0.6.1 -- 10/12/2026

### Added

- `sif_sigma_pk()` / `model.sigma()`
- `sif_radius_from_peak_height()` / `model.radius_from_peak_height()`

### Changed

- Exodus warns when its largest radius is not empty
- Exodus logs reorganised; fewer DEBUG and TRACE messages
- Small-radius finder warning no longer suggests keeping the assignment window

## v0.6.0 -- 10/12/2026

### Added

- `sif_finder_fft_cells()` / `finders.fft_cells()`
- Survey exodus: every box setting
- pysif `exodus_survey_raw()`: `refine_centres` and `overlap_rule`
- `sif_survey_effective_volume()` / `measure.survey_effective_volume()`
- `sif_size_function_survey()` / `measure.size_function_survey()`
- `sif-inspect FILE` and `--check`
- `sif_file_info_read()`, `sif_file_check()`; pysif `io.describe()`, `check()`, `inspect()`
- Exodus variant `"lagrangian-excursion-set"` (`overlap_radius="lagrangian"`)
- Exodus `refine_centres` modes `"newton"` and `"hill"`
- Exodus `overlap_rule`: `"refuse"`, `"displace"`, `"max-volume"`
- Exodus `ordering`: `"fast"` and `"radius"`
- Spherical-evolution `method="lcdm"`
- pysif logs through `logging`, under `pysif.<tag>`
- pysif `Catalogue.cx`, `cy`, `cz`
- `sif-exodus`: `run.log_file` / `--log-file`
- Log sinks: `sif_log_sink_set()`, `_stream`, `_file`; `sif_log_level_set()`
- `sif_ep_first_crossing_joint_counts()` / `ep_first_crossing_joint_counts()`
- Versioned documentation site
- Size functions: `multiplicity="analytic"|"montecarlo"|"emulator"`
- Size functions: `kernel=` / `walk=`; `sif_size_function_svdw_walk()`, `_vdn_walk()`
- `SizeFunction.domain`

### Changed

- Survey exodus transforms only rows with observed cells
- `grid_cells_from_size()` and sif-exodus round grids up to FFT-friendly sizes
- Exodus measures crossings past a rung's search; 0.5 checkpoints not resumable (breaking)
- Exodus `refine_centres` takes a mode; `SIF_FINDER_REFINE_*` (breaking)
- Exodus minima and order from the top-hat field (breaking)
- Size functions take `delta_nl` instead of `delta_v` (breaking)
- Spherical evolution `method="exact"` is now `"eds"`; C calls take `omega_m` (breaking)
- Excursion-set emulator v3 (0.04% median, 0.10% rms)
- EVM barrier and mapping constants refitted
- `sif-exodus --check` takes configurations only (breaking)
- `sif_fits_check()`, `sif_hdf5_check()`, `sif_gadget_check()`, `sif_field_check_xfield()`,
  `sif_finder_exodus_checkpoint_check()` replaced by `sif_file_check()` (breaking)
- `pysif.init()` and `system_init()` no longer take `log_level` (breaking)
- `sif_bitmask_clear_all()`, `sif_timer_start()`, `sif_timer_stop()` return a status (breaking)
- Log tags are `area.domain`; repeated warnings given once; no interleaved lines
- pysif exceptions carry the library's reason and are not also logged
- C size functions take a `sif_vsf_montecarlo_t*`
- `sif_size_function_evm_kernel()`, pysif `size_function_evm_kernel()` and
  `_evm_walk()` removed for `kernel=` / `walk=` (breaking)

### Fixed

- Void-in-cloud emulator above the single-barrier multiplicity
- Catalogue size function on log bins too narrow to separate
- Grid cache I/O failure left an error behind a successful call
- Exodus checkpoints with more displaced `prior` voids than added refused as damaged
- pysif on Python 3.10: `OSError` subclasses did not catch pysif's errors

## v0.5.0 -- 5/11/2026

### Added

- `SIF_<KEY>` environment variables and `sif_setting_override()`
- `SIF_HOME`
- Exodus `save_memory` (`run.save_memory`); `scratch_directory` setting
- sif-exodus `settings = { key = value }`
- `sif_config_t.settings`; `sif_setting_check()`
- pysif type stubs
- Variance kernel: `sif_variance_kernel_alloc()`, `sif_walk_pk()`, `model.VarianceKernel`
- EVM size function: `sif_size_function_evm()`, `size_function_evm()`, `_kernel`, `_walk`
- Exodus refined centres: `SIF_FINDER_REFINE_CENTRES`, `refine_centres=True`

### Changed

- Emulator takes a walk, a barrier and radii (breaking)
- Unknown setting keys and malformed values refused; `sif_setting_get()` no longer stores its fallback
- Settings file lists every setting
- `DeltaMoments`, `DeltaDistribution` moved to `pysif.measure` (breaking)
- `pysif.io` takes `os.PathLike` paths
- Exodus up to 2.4x faster

### Fixed

- `get_setting()` without a fallback wrote an empty entry to the file
- `inspect.signature()` on every pysif function; `size_function_combine()` `bin` documented

## v0.4.1 -- 26/10/2026

### Added

- Exodus variants `"excursion-set"` and `"excursion-peak"`
- `sif_finder_exodus_raw()`, `exodus_raw()`, `finder.exodus_params`; `sif_finder_exodus_preset()`
- `sif_grid_assign()`: NGP, CIC, TSC, PCS, interlacing
- `deconvolution="aliasing"`

### Changed

- FFTs bit-identical across thread counts, 10-35% faster
- `sif_finder_exodus()` and `_survey()` take a variant; `_ex` functions are now `_raw`
- `exodus()` takes a variant and run controls; finder settings moved to `exodus_raw()`;
  `keep_checkpoint=`
- `sif-exodus`: `finder.variant` or `finder.exodus_params` required
- Exodus checkpoints version 2

### Fixed

- `sif_chain_mesh_alloc_consume()` mixed rows for ASCII fields with comment or blank lines
- `sif_survey_volume()` biased low for varying random density
- Overlap fraction exceeded with a fraction above 0
- Version 1 checkpoints failed their own checksum
- `sif-exodus --check` reported a 0.4 checkpoint's assignment as unknown
- `sif_ep_multiplicity_function_emu()` with `collapse`: false out-of-domain, void-in-cloud off by up to 2.7%

## v0.4.0 -- 18/10/2026

### Added

- Exodus checkpoints; `SIF_FINDER_NO_CHECKPOINT`
- Exodus extends a prior catalogue; `sif_finder_exodus_checkpoint_read()`
- `sif-exodus`: `run.checkpoint`, `--checkpoint` / `--no-checkpoint`, `prior`
- pysif `checkpoint=`, `prior=`, `finders.read_checkpoint()`
- `sif_catalogue_to_cartesian()` / `Catalogue.to_cartesian()`
- Warning for more threads than processors
- Void-in-cloud in the excursion-set Monte Carlo and emulator (`collapse=`, `cov=`)
- `SIF_SANITIZE` CMake option

### Changed

- `sif_ep_first_crossing_counts()`, `sif_ep_multiplicity_function()` take the collapse barrier
- Emulator retrained to 250 Mpc/h; takes `collapse` and `cov`
- Emulator returns densities at the radii; `SIF_EP_EMU_BIN_CENTRES` for bin averages
- Emulator domain: early grids accepted, rising barriers refused

### Fixed

- pip-installed `sif-exodus` on one core with `OMP_PROC_BIND`
- Grids, moments and catalogues changed with the thread count

## v0.3.0 -- 13/10/2026

### Added

- `sif_survey_volume()` / `measure.survey_volume()`
- `sif_finder_grid_cells_from_size()` / `finders.grid_cells_from_size()`
- `sif-exodus`: `input.observer`, `input.footprint_volume`

### Changed

- `sif_finder_suggest_mesh_cells()` takes the occupied volume
- `survey_box(data, randoms, radii, search_factor=1.5)`
- `exodus_survey()` takes the `offset` and returns voids in the caller's frame
- `sif-exodus`: footprint volume from `sif_survey_volume()`
- `sif-exodus`: grid coarser than the smallest radius refused
- `Catalogue.radii`, `footprint`, `footprint_shell` read-only

### Removed

- `sif_finder_suggest_mesh_cells_survey()` / `suggest_mesh_cells_survey()`
- `sif-exodus`: `finder.radii_units`

### Fixed

- Periodic nearest-neighbour search skipped cells across a box face

## v0.2.2 -- 9/10/2026

### Added

- `sif-exodus --check FILE`, with `--deep`, `--format`, `--columns`, `--delimiter`, `--skip-header`
- `sif_field_check_ascii()`, `sif_field_check_xfield()`, `sif_fits_check()`,
  `sif_hdf5_check()`, `sif_gadget_check()`
- `sif_gadget_is_snapshot()`
- `SIF_ERR_UNINITIALISED`

### Changed

- `sif_init()` / `sif_finalise()` renamed `sif_system_init()` / `sif_system_finalise()`
- `sif_setting_set()` returns a status; `pysif.set_setting()` raises
- Without `sif_system_init()`, OpenMP's own thread count
- Error messages for Field, Grid, ChainMesh and Catalogue
- `sif_field_refresh_bounds()`, `sif_field_sort_morton()` refuse non-finite positions
- `sif_field_wrap_periodic()` takes `n_nonfinite`; `Field.wrap()` returns `'nonfinite'`
- `sif_chain_mesh_alloc()`, `sif_grid_alloc()` report through `sif_error_status()`
- CIC and chain mesh accept coordinates within a few ULPs of the box faces
- Field status functions are `SIF_NODISCARD`

### Deprecated

- `sif_init()`, `sif_finalise()`, `pysif.init()`, `pysif.finalise()`

### Removed

- Shewchuk's geometric predicates
- The octree (`sif_octree_*`, `pysif.Octree`)

### Fixed

- Survey footprint below 1 inside the survey
- Python exceptions naming the wrong cause
- `sif_chain_mesh_alloc()` returned NULL without a message
- Catalogue metadata growth failure reported as a bad key
- `sif_chain_mesh_alloc_consume()` documentation on refused fields

## v0.2.1 -- 30/09/2026

### Added

- `sif_error_message()`, `sif_error_errno()`, `sif_error_status()`, `sif_error_clear()`

### Changed

- I/O errors name the file and the place in it
- Finder errors name the argument at fault
- Strict ASCII particle reader
- ASCII read into a sized field fails on too few rows
- Python I/O exceptions: `FileNotFoundError` and friends, `ValueError` for bad formats
- `sif_finder_exodus_survey_box()` takes the data before the randoms
- Finders refuse invalid radii, thresholds and overlap fractions
- Python finders raise `ValueError` / `MemoryError` with the reason

### Fixed

- Survey box sized on the randoms alone
- A failed finder run returned partial voids and left the grid smoothed

## v0.2.0 -- 30/09/2026

### Breaking changes

- British spelling: `catalogue`, `centre`, `finalise`, `sif_field_quantise`,
  `SIF_VECTORISATION_REPORT`
- 0.1 HDF5 files not readable
- I/O argument order

### Added

- `sif-exodus`
- GADGET reader
- FITS input and output (`SIF_FITS_SUPPORT`)
- Sky coordinates (`to_sky()`)
- Named columns and metadata in every catalogue format
- ASCII and binary particle parsers
- `SIF_RECORD_RPATH`
- Docs: running exodus, void profiles, *Concepts*

### Changed

- `pysif` is a package

### Fixed

- Build against HDF5 1.10

## v0.1.0 -- 25/09/2026

- First release
