# Installation

## From PyPI

```shell
pip install pysif
```

The wheels include HDF5 and FITS support. `pip install pysif[camb]` also
installs CAMB, for `pysif.wpow`; its `cbl_emulator` backend needs
CosmoBolognaLib, installed from its repository.

## From source

```shell
git clone https://github.com/lucapalmi/sif.git
cd sif
```

### Dependencies

| Needed | Optional |
|---|---|
| a C compiler with OpenMP, `cmake`, `fftw3` | `hdf5` (serial), `cfitsio` |

```shell
# macOS
brew install cmake fftw hdf5 cfitsio libomp

# Ubuntu / Debian
sudo apt install build-essential cmake libfftw3-dev libhdf5-dev libcfitsio-dev
```

On macOS, Apple's clang needs `libomp`; LLVM clang or GCC have OpenMP built in.
On a cluster, load the compiler and library modules first.

### C library and programs

```shell
cmake -B build
cmake --build build
cmake --install build
```

With Apple's clang, add `-DOpenMP_ROOT=$(brew --prefix libomp)` to the first
line.

| Option | Values | Default | |
|---|---|---|---|
| `SIF_HDF5_SUPPORT` | `AUTO` `ON` `OFF` | `AUTO` | HDF5 I/O; `AUTO` uses a serial HDF5 if CMake finds one |
| `SIF_FITS_SUPPORT` | `AUTO` `ON` `OFF` | `AUTO` | FITS I/O via cfitsio, found by pkg-config or `-DCFITSIO_ROOT=...` |
| `SIF_FFTW_THREADING` | `omp` `threads` | `omp` | FFTW's threads; use `threads` with LLVM clang on macOS if FFTs crash or go wrong |
| `SIF_NATIVE_ARCH` | `ON` `OFF` | `ON` | `-march=native` in Release builds; `OFF` if the binary runs on other CPUs |
| `SIF_BUILD_PROGRAMS` | `ON` `OFF` | `ON` | `sif-exodus` and `sif-inspect`, in `build/bin/` and the prefix's `bin/` |
| `SIF_SANITIZE` | e.g. `thread`, `address,undefined` | off | development only |

:::{admonition} Clusters
:class: tip
If the login and compute nodes have different CPUs, build with
`-DSIF_NATIVE_ARCH=OFF`.
:::

ThreadSanitizer needs Clang with LLVM's OpenMP, and, for the tests,
`OMP_TOOL_LIBRARIES` set to LLVM's `libarcher` and
`TSAN_OPTIONS=ignore_noninstrumented_modules=1`.

### Python package

```shell
pip install .
pip install . -C cmake.define.OpenMP_ROOT=$(brew --prefix libomp)  # any CMake option
```

The build records where it found FFTW, HDF5 and OpenMP, so the modules only
need to be loaded while `pip install` runs; rebuild if they are upgraded or
removed. 
