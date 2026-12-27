# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

# The types of pysif.io; see __init__.pyi.

"""Reading and writing fields, catalogues and their products."""

from collections.abc import Sequence
from os import PathLike
from typing import Any, Literal, TypedDict

import numpy as np
from numpy.typing import ArrayLike

from . import Catalogue, Field, PowerSpectrum, SizeFunction, SizeFunctionSet
from .measure import Profiles

_Path = str | bytes | PathLike[str] | PathLike[bytes]
_GadgetFormat = Literal["auto", "hdf5", 1, 2]
_Value = int | float | str

_FileFormat = Literal["ascii", "fits", "hdf5", "gadget", "xfield",
                      "checkpoint"]

class _FileStats(TypedDict):
    n: int
    n_nonfinite: int
    min: float | None
    max: float | None

class _FileColumn(TypedDict, total=False):
    name: str
    type: str
    width: int
    unit: str | None
    stats: _FileStats

class _FileTable(TypedDict):
    name: str
    n_rows: int
    columns: list[_FileColumn]
    meta: dict[str, _Value]

class _FileArray(TypedDict, total=False):
    name: str
    type: str
    shape: tuple[int, ...]
    meta: dict[str, _Value]
    stats: _FileStats

class _FileInfo(TypedDict):
    path: str
    format: str
    detail: str
    n_files: int
    size_bytes: int
    meta: dict[str, _Value]
    tables: list[_FileTable]
    arrays: list[_FileArray]

class _FileProblem(TypedDict):
    severity: Literal["error", "warning"]
    message: str

class _FileCheck(TypedDict):
    info: _FileInfo | None
    content: str
    n_errors: int
    n_warnings: int
    problems: list[_FileProblem]
    ok: bool

class _FieldHeader(TypedDict):
    n_particles: int
    box_length: float
    has_weights: bool
    has_velocities: bool
    version: int

def write_field(filepath: _Path, box_length: float, x: ArrayLike,
                y: ArrayLike, z: ArrayLike, vx: ArrayLike | None = None,
                vy: ArrayLike | None = None, vz: ArrayLike | None = None,
                weights: ArrayLike | None = None) -> None:
    """Writes particle arrays to an .xfield file.

    Args:
        filepath: Output file, overwritten if it exists.
        box_length: Box side length.
        x: x positions.
        y: y positions.
        z: z positions.
        vx: x velocities; None for none.
        vy: y velocities.
        vz: z velocities.
        weights: Weights; None for none.
    """

def read_field(filepath: _Path) -> Field:
    """Reads an .xfield file.

    Args:
        filepath: Input file.

    Returns:
        Field: The field.
    """

def read_field_header(filepath: _Path) -> _FieldHeader:
    """Reads the header of an .xfield file.

    Args:
        filepath: Input file.

    Returns:
        dict: The header fields.
    """

def read_field_ascii(filepath: _Path, format: str = "x y z",
                     delimiter: str = " ", skip_lines: int = 0) -> Field:
    """Reads a field from an ASCII table.

    Args:
        filepath: Input file.
        format: Column format, e.g. 'x y z * w': x y z (positions), ra dec z
            (sky coordinates), vx vy vz (velocities), w (weight), * (skipped).
        delimiter: Column separator; ' ' for whitespace.
        skip_lines: Number of lines to skip before the data.

    Returns:
        Field: The field.
    """

def read_field_binary(filepath: _Path, format: str = "x y z", *,
                      layout: Literal["rows", "blocks"] = "rows",
                      precision: Literal["float32", "float64"] = "float32",
                      byteorder: Literal["native", "little", "big"] = "native",
                      header_bytes: int = 0, n_particles: int = 0,
                      field: Field | None = None) -> Field:
    """Reads a field from a raw binary file.

    Args:
        filepath: Input file.
        format: Column format, e.g. 'x y z * w': x y z (positions), ra dec z
            (sky coordinates), vx vy vz (velocities), w (weight), ``*``
            (skipped), ``*N`` (N bytes skipped).
        layout: 'rows' (one record per particle) or 'blocks' (one column
            after another).
        precision: 'float32' or 'float64'.
        byteorder: 'native', 'little' or 'big'.
        header_bytes: Number of bytes to skip before the data.
        n_particles: Number of particles; 0 to take it from the file.
        field: Field to read into, keeping its other columns; None for a
            new one.

    Returns:
        Field: The field.
    """

def read_hdf5(paths: _Path | Sequence[_Path], *, x: str | None = None,
              y: str | None = None, z: str | None = None,
              ra: str | None = None, dec: str | None = None,
              vx: str | None = None, vy: str | None = None,
              vz: str | None = None, w: str | None = None,
              length_scale: float = 1.0, fraction: float = 1.0,
              seed: int = 0) -> Field:
    """Reads datasets of HDF5 files, one file after another, into a Field.

    Args:
        paths: Input file, or a list of them.
        x: Dataset path of the x positions.
        y: Dataset path of the y positions.
        z: Dataset path of the z positions, or of the redshifts with ra and dec.
        ra: Dataset path of the right ascensions, in degrees, in place of x.
        dec: Dataset path of the declinations, in degrees, in place of y.
        vx: Dataset path of the x velocities; all three or none.
        vy: Dataset path of the y velocities.
        vz: Dataset path of the z velocities.
        w: Dataset path of the weights; None for none.
            'Group/Dataset[i]' selects column i of a 2D dataset.
        length_scale: Factor applied to Cartesian positions.
        fraction: Fraction of the rows to keep, in (0, 1].
        seed: Seed of the subsample.

    Returns:
        Field: The field.
    """

def read_gadget(path: _Path, *, ptype: int = 1,
                velocities: Literal["raw", "peculiar"] | None = None,
                masses: bool = False,
                length: Literal["auto", "kpc", "mpc"] = "auto",
                fraction: float = 1.0, seed: int = 0,
                format: _GadgetFormat = "auto") -> tuple[Field, float]:
    """Reads one particle type of a GADGET snapshot.

    Args:
        path: Snapshot file, or base name of a multi-file snapshot.
        ptype: Particle type, 0 to 5.
        velocities: None to skip, 'raw' as stored, or 'peculiar'.
        masses: Read masses into the weights.
        length: Length unit of the snapshot: 'auto' (HDF5 only), 'kpc' or
            'mpc' (per h).
        fraction: Fraction of the particles to keep, in (0, 1].
        seed: Seed of the subsample.
        format: 'auto', 1, 2 or 'hdf5'.

    Returns:
        tuple: (Field, box_length), in Mpc/h.
    """

def gadget_header(path: _Path, format: _GadgetFormat = "auto") -> dict[str, Any]:
    """Reads the header of a GADGET snapshot file.

    Args:
        path: Snapshot file, or base name of a multi-file snapshot.
        format: 'auto', 1, 2 or 'hdf5'.

    Returns:
        dict: The header fields.
    """

def inspect_gadget(path: _Path, format: _GadgetFormat = "auto") -> None:
    """Prints the header of a GADGET snapshot file.

    Args:
        path: Snapshot file, or base name of a multi-file snapshot.
        format: 'auto', 1, 2 or 'hdf5'.
    """

def read_fits(paths: _Path | Sequence[_Path], *, x: str | None = None,
              y: str | None = None, z: str | None = None,
              ra: str | None = None, dec: str | None = None,
              vx: str | None = None, vy: str | None = None,
              vz: str | None = None, w: str | None = None,
              where: str | None = None, hdu: int | str | None = None,
              fraction: float = 1.0, seed: int = 0) -> Field:
    """Reads FITS tables, one file after another, into a Field.

    Args:
        paths: Input file, or a list of them.
        x: Column or cfitsio expression of the x positions.
        y: Column or cfitsio expression of the y positions.
        z: Column or cfitsio expression of the z positions, or of the
            redshifts with ra and dec.
        ra: Column or cfitsio expression of the right ascensions, in
            degrees, in place of x.
        dec: Column or cfitsio expression of the declinations, in degrees,
            in place of y.
        vx: Column or cfitsio expression of the x velocities; all three or none.
        vy: Column or cfitsio expression of the y velocities.
        vz: Column or cfitsio expression of the z velocities.
        w: Column or cfitsio expression of the weights; None for none.
        where: Row filter, a cfitsio expression; None to keep every row.
        hdu: Table, by EXTNAME or extension number; None for the first
            table.
        fraction: Fraction of the rows to keep, in (0, 1].
        seed: Seed of the subsample.

    Returns:
        Field: The field.
    """

def inspect_fits(path: _Path) -> None:
    """Prints the HDUs and table columns of a FITS file.

    Args:
        path: Input file.
    """

def write_catalogue_fits(filepath: _Path, catalogue: Catalogue) -> None:
    """Writes a catalogue to the CATALOGUE table of a FITS file.

    Without FITS support, or if the file holds one sif did not write,
    writes a text file next to filepath.

    Args:
        filepath: Output file, created if missing.
        catalogue: Catalogue.
    """

def read_catalogue_fits(filepath: _Path) -> Catalogue:
    """Reads a catalogue from the CATALOGUE table of a FITS file.

    Args:
        filepath: Input file.

    Returns:
        Catalogue: The catalogue.
    """

def write_profiles_fits(filepath: _Path, profiles: Profiles) -> None:
    """Writes profiles to a FITS file.

    Without FITS support, or if the file holds one sif did not write,
    writes a text file next to filepath.

    Args:
        filepath: Output file, created if missing.
        profiles: Profiles.
    """

def read_profiles_fits(filepath: _Path) -> Profiles:
    """Reads profiles from a FITS file.

    Args:
        filepath: Input file.

    Returns:
        Profiles: The profiles present in the file.
    """

def write_size_function_fits(filepath: _Path,
                             size_function: SizeFunction) -> None:
    """Writes a size function to a FITS file.

    Without FITS support, or if the file holds one sif did not write,
    writes a text file next to filepath.

    Args:
        filepath: Output file, created if missing.
        size_function: SizeFunction.
    """

def read_size_function_fits(filepath: _Path) -> SizeFunction:
    """Reads a size function from a FITS file.

    Args:
        filepath: Input file.

    Returns:
        SizeFunction: The size function.
    """

def write_size_function_set_fits(filepath: _Path,
                                 size_function_set: SizeFunctionSet) -> None:
    """Writes a set of size functions to a FITS file.

    Without FITS support, or if the file holds one sif did not write,
    writes a text file next to filepath.

    Args:
        filepath: Output file, created if missing.
        size_function_set: SizeFunctionSet.
    """

def read_size_function_set_fits(filepath: _Path) -> SizeFunctionSet:
    """Reads a set of size functions from a FITS file.

    Args:
        filepath: Input file.

    Returns:
        SizeFunctionSet: The set.
    """

def fits_key(path: _Path, key: str,
             hdu: int | str | None = None) -> _Value | bool | None:
    """Value of a FITS header keyword.

    Args:
        path: Input file.
        key: Keyword name.
        hdu: HDU, by EXTNAME or extension number; None for the primary
            header.

    Returns:
        int, float, str or bool: The value, or None if missing.
    """

def set_fits_key(path: _Path, key: str, value: _Value | np.generic,
                 hdu: int | str | None = None) -> None:
    """Writes a FITS header keyword, replacing any of the same name.

    Args:
        path: File, which must exist.
        key: Keyword name.
        value: int, float, bool (written as 1 or 0) or str, or the NumPy
            scalar of one.
        hdu: HDU, by EXTNAME or extension number; None for the primary
            header.
    """

def write_catalogue_ascii(filepath: _Path, catalogue: Catalogue) -> None:
    """Writes a catalogue to a text file.

    Args:
        filepath: Output file, overwritten if it exists.
        catalogue: Catalogue.
    """

def read_catalogue_ascii(filepath: _Path, format: str | None = None) -> Catalogue:
    """Reads a catalogue from a text file.

    Args:
        filepath: Input file.
        format: Column format, e.g. '* x y z * r'; None to read the file's
            own header.

    Returns:
        Catalogue: The catalogue.
    """

def write_size_function_ascii(filepath: _Path,
                              size_function: SizeFunction) -> None:
    """Writes a size function to a text file, metadata in the header.

    Args:
        filepath: Output file, overwritten if it exists.
        size_function: SizeFunction.
    """

def read_size_function_ascii(filepath: _Path) -> SizeFunction:
    """Reads a size function from a text file.

    Args:
        filepath: Input file.

    Returns:
        SizeFunction: The size function.
    """

def write_size_function_set_ascii(filepath: _Path,
                                  size_function_set: SizeFunctionSet) -> None:
    """Writes a set of size functions to a text file, metadata in the header.

    Args:
        filepath: Output file, overwritten if it exists.
        size_function_set: SizeFunctionSet.
    """

def read_size_function_set_ascii(filepath: _Path) -> SizeFunctionSet:
    """Reads a set of size functions from a text file.

    Args:
        filepath: Input file.

    Returns:
        SizeFunctionSet: The set.
    """

def write_profiles_ascii(filepath: _Path, profiles: Profiles,
                         catalogue: Catalogue) -> None:
    """Writes profiles to a text file.

    Args:
        filepath: Output file, overwritten if it exists.
        profiles: Profiles.
        catalogue: Catalogue the profiles were measured on.
    """

def read_profiles_ascii(filepath: _Path) -> tuple[Profiles, Catalogue]:
    """Reads profiles from a text file.

    Args:
        filepath: Input file.

    Returns:
        tuple: (Profiles, Catalogue).
    """

def write_power_spectrum_ascii(filepath: _Path,
                               power_spectrum: PowerSpectrum) -> None:
    """Writes a power spectrum to a text file, metadata in the header.

    Args:
        filepath: Output file, overwritten if it exists.
        power_spectrum: PowerSpectrum.
    """

def read_power_spectrum_ascii(filepath: _Path, format: str | None = None, *,
                              units: Literal["h", "physical"] | None = None,
                              z: float | ArrayLike | None = None,
                              cosmology: dict[str, Any] | None = None
                              ) -> PowerSpectrum:
    """Reads a power spectrum from a text file.

    Args:
        filepath: Input file.
        format: Column format, e.g. '* k pk pk': one k, one pk per
            redshift, '*' for a column not read; None to read a file sif
            wrote, from its header.
        units: 'h' or 'physical'; required with format.
        z: Redshift of each pk column, a number or an array; required
            with format.
        cosmology: Dict of the parameters it was computed with; ignored if
            the file has them.

    Returns:
        PowerSpectrum: The power spectrum.
    """

def write_catalogue_hdf5(filepath: _Path, catalogue: Catalogue) -> None:
    """Writes a catalogue to /catalogue of an HDF5 file.

    Without HDF5 support, or if the file holds one sif did not write,
    writes a text file next to filepath.

    Args:
        filepath: Output file, created if missing.
        catalogue: Catalogue.
    """

def read_catalogue_hdf5(filepath: _Path) -> Catalogue:
    """Reads a catalogue from /catalogue of an HDF5 file.

    Args:
        filepath: Input file.

    Returns:
        Catalogue: The catalogue.
    """

def write_profiles_hdf5(filepath: _Path, profiles: Profiles) -> None:
    """Writes profiles to an HDF5 file.

    Without HDF5 support, or if the file holds one sif did not write,
    writes a text file next to filepath.

    Args:
        filepath: Output file, created if missing.
        profiles: Profiles.
    """

def read_profiles_hdf5(filepath: _Path) -> Profiles:
    """Reads profiles from an HDF5 file.

    Args:
        filepath: Input file.

    Returns:
        Profiles: The profiles present in the file.
    """

def write_size_function_hdf5(filepath: _Path,
                             size_function: SizeFunction) -> None:
    """Writes a size function to /size_function of an HDF5 file.

    Without HDF5 support, or if the file holds one sif did not write,
    writes a text file next to filepath.

    Args:
        filepath: Output file, created if missing.
        size_function: SizeFunction.
    """

def read_size_function_hdf5(filepath: _Path) -> SizeFunction:
    """Reads a size function from /size_function of an HDF5 file.

    Args:
        filepath: Input file.

    Returns:
        SizeFunction: The size function.
    """

def write_size_function_set_hdf5(filepath: _Path,
                                 size_function_set: SizeFunctionSet) -> None:
    """Writes a set of size functions to /size_function_set of an HDF5 file.

    Without HDF5 support, or if the file holds one sif did not write,
    writes a text file next to filepath.

    Args:
        filepath: Output file, created if missing.
        size_function_set: SizeFunctionSet.
    """

def read_size_function_set_hdf5(filepath: _Path) -> SizeFunctionSet:
    """Reads a set of size functions from /size_function_set of an HDF5 file.

    Args:
        filepath: Input file.

    Returns:
        SizeFunctionSet: The set.
    """

def write_power_spectrum_hdf5(filepath: _Path,
                              power_spectrum: PowerSpectrum) -> None:
    """Writes a power spectrum to /power_spectrum of an HDF5 file.

    Without HDF5 support, or if the file holds one sif did not write,
    writes a text file next to filepath.

    Args:
        filepath: Output file, created if missing.
        power_spectrum: PowerSpectrum.
    """

def read_power_spectrum_hdf5(filepath: _Path) -> PowerSpectrum:
    """Reads a power spectrum from /power_spectrum of an HDF5 file.

    Args:
        filepath: Input file.

    Returns:
        PowerSpectrum: The power spectrum.
    """

def set_hdf5_attr(filepath: _Path, key: str, value: _Value | np.generic,
                  group: str | None = None) -> None:
    """Sets an attribute of an HDF5 file or of one of its groups.

    Args:
        filepath: File; created if missing when group is None.
        key: Attribute name.
        value: int, float, bool (written as 1 or 0) or str, or the NumPy
            scalar of one.
        group: Group, e.g. 'catalogue'; None for the root.
    """

def get_hdf5_attr(filepath: _Path, key: str, group: str | None = None) -> _Value:
    """Reads an attribute of an HDF5 file or of one of its groups.

    Args:
        filepath: Input file.
        key: Attribute name.
        group: Group, e.g. 'catalogue'; None for the root.

    Returns:
        int, float or str: The value.
    """

def get_hdf5_attrs(filepath: _Path,
                   group: str | None = None) -> dict[str, _Value | None]:
    """Reads all attributes of an HDF5 file or of one of its groups.

    Args:
        filepath: Input file.
        group: Group, e.g. 'catalogue'; None for the root.

    Returns:
        dict: Name to value; None for values of other types.
    """

def describe(path: _Path, format: _FileFormat | None = None) -> _FileInfo:
    """Describes a file, reading only its headers.

    Args:
        path: File, or base name of a multi-file snapshot.
        format: 'ascii', 'fits', 'hdf5', 'gadget', 'xfield' or
            'checkpoint'; None to detect it.

    Returns:
        dict: The description: format, metadata, tables and arrays.
    """

def check(path: _Path, format: _FileFormat | None = None) -> _FileCheck:
    """Checks a file, reading all of it.

    Args:
        path: File, or base name of a multi-file snapshot.
        format: As for describe().

    Returns:
        dict: The description, value ranges, and the problems found.
    """

def inspect(path: _Path, format: _FileFormat | None = None, *,
            check: bool = False) -> None:
    """Prints describe() or check() of a file.

    Args:
        path: File, or base name of a multi-file snapshot.
        format: As for describe().
        check: Print check() instead of describe().
    """

