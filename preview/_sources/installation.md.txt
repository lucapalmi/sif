# Installation

## From PyPI

```shell
pip install pysif
```

The wheels include HDF5 and FITS support.

## From source

```shell
git clone https://github.com/lucapalmi/sif.git
cd sif
```

### Dependencies

To compile the library, you'll need a C compiler with OpenMP, `cmake`, `fftw3`.
To enable hfd5 and FITS support, install `hdf5` (serial) and `cfitsio` 

On macOS, Apple's clang needs `libomp`; LLVM clang or GCC have OpenMP built in.

```shell
# macOS
brew install cmake fftw hdf5 cfitsio libomp

# Ubuntu / Debian
sudo apt install build-essential cmake libfftw3-dev libhdf5-dev libcfitsio-dev
```

### C library and programs

```shell
cmake -B build
cmake --build build
cmake --install build
```

With Apple's clang, add `-DOpenMP_ROOT=$(brew --prefix libomp)` to the first
line. Here is a table with the most important `cmake` options

| Option | Values | Default | |
|---|---|---|---|
| `SIF_HDF5_SUPPORT` | `AUTO` `ON` `OFF` | `AUTO` | HDF5 I/O; `AUTO` uses a serial HDF5 if CMake finds one |
| `SIF_FITS_SUPPORT` | `AUTO` `ON` `OFF` | `AUTO` | FITS I/O via cfitsio, found by pkg-config or `-DCFITSIO_ROOT=...` |
| `SIF_FFTW_THREADING` | `omp` `threads` | `omp` | FFTW's threads; use `threads` with LLVM clang on macOS if FFTs crash or go wrong |
| `SIF_NATIVE_ARCH` | `ON` `OFF` | `ON` | `-march=native` in Release builds; `OFF` if the binary runs on other CPUs |
| `SIF_CONDA` | `ON` `OFF` | `OFF` | libraries from the active conda environment only |
| `SIF_BUILD_PROGRAMS` | `ON` `OFF` | `ON` | `sif-exodus` and `sif-inspect`, in `build/bin/` and the prefix's `bin/` |
| `SIF_SANITIZE` | e.g. `thread`, `address,undefined` | off | development only |

:::{admonition} Clusters
:class: tip
If the login and compute nodes have different CPUs, build with
`-DSIF_NATIVE_ARCH=OFF`.
:::

:::{admonition} Testing
:class: note
ThreadSanitizer needs Clang with LLVM's OpenMP, and, for the tests,
`OMP_TOOL_LIBRARIES` set to LLVM's `libarcher` and
`TSAN_OPTIONS=ignore_noninstrumented_modules=1`.
:::

### Python package

The Python package can be installed with pip

```shell
pip install .
pip install . -C cmake.define.OpenMP_ROOT=$(brew --prefix libomp)  # any CMake option
```

`pysif.__version__` is the installed version; `pysif.HAS_HDF5` and
`pysif.HAS_FITS` say whether it was built with HDF5 and FITS.

#### In a conda environment

NumPy, SciPy and other libraries from conda share the environment's OpenMP;
To build against the environment's libraries only (to avoid runtime conflicts),
activate it and set `SIF_CONDA`

```shell
conda install -c conda-forge fftw hdf5 cfitsio llvm-openmp  # macOS
conda install -c conda-forge fftw hdf5 cfitsio c-compiler   # Linux
SIF_CONDA=1 pip install .
```

`python/environment.yml` creates an environment with all of them. Rebuild if
conda upgrades one of these libraries. For the C library and programs, use
`cmake -B build -DSIF_CONDA=ON`.

:::{admonition} Clusters
:class: tip
The build records where it found FFTW, HDF5 and OpenMP, so the modules only
need to be loaded when `pip install .` runs; rebuild if they are upgraded or
removed.
:::
