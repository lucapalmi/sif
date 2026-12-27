/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#define Py_MODULE_HEAD_UNIFIED
#include "io/py_io.h"

static PyMethodDef io_methods[] = {
  {"write_field", (PyCFunction)pysif_write_field, METH_VARARGS | METH_KEYWORDS,
    "write_field(filepath, box_length, x, y, z, vx=None, vy=None, vz=None, "
    "weights=None)\n"
    "--\n\n"
    "Writes particle arrays to an .xfield file.\n\n"
    "Args:\n"
    "    filepath: Output file, overwritten if it exists.\n"
    "    box_length: Box side length.\n"
    "    x: x positions.\n"
    "    y: y positions.\n"
    "    z: z positions.\n"
    "    vx: x velocities; None for none.\n"
    "    vy: y velocities.\n"
    "    vz: z velocities.\n"
    "    weights: Weights; None for none."},

  {"read_field", (PyCFunction)pysif_read_field, METH_VARARGS | METH_KEYWORDS,
    "read_field(filepath)\n"
    "--\n\n"
    "Reads an .xfield file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n\n"
    "Returns:\n"
    "    Field: The field."},

  {"read_field_header", (PyCFunction)pysif_read_field_header,
    METH_VARARGS | METH_KEYWORDS,
    "read_field_header(filepath)\n"
    "--\n\n"
    "Reads the header of an .xfield file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n\n"
    "Returns:\n"
    "    dict: The header fields."},

  {"read_field_ascii", (PyCFunction)pysif_read_field_ascii,
    METH_VARARGS | METH_KEYWORDS,
    "read_field_ascii(filepath, format='x y z', delimiter=' ', skip_lines=0)\n"
    "--\n\n"
    "Reads a field from an ASCII table.\n\n"
    "Args:\n"
    "    filepath: Input file.\n"
    "    format: Column format, e.g. 'x y z * w': x y z (positions), ra dec z\n"
    "        (sky coordinates), vx vy vz (velocities), w (weight), * "
    "(skipped).\n"
    "    delimiter: Column separator; ' ' for whitespace.\n"
    "    skip_lines: Number of lines to skip before the data.\n\n"
    "Returns:\n"
    "    Field: The field."},

  {"read_field_binary", (PyCFunction)pysif_read_field_binary,
    METH_VARARGS | METH_KEYWORDS,
    "read_field_binary(filepath, format='x y z', *, layout='rows', "
    "precision='float32', byteorder='native', header_bytes=0, n_particles=0, "
    "field=None)\n"
    "--\n\n"
    "Reads a field from a raw binary file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n"
    "    format: Column format, e.g. 'x y z * w': x y z (positions), ra dec z\n"
    "        (sky coordinates), vx vy vz (velocities), w (weight), ``*``\n"
    "        (skipped), ``*N`` (N bytes skipped).\n"
    "    layout: 'rows' (one record per particle) or 'blocks' (one column\n"
    "        after another).\n"
    "    precision: 'float32' or 'float64'.\n"
    "    byteorder: 'native', 'little' or 'big'.\n"
    "    header_bytes: Number of bytes to skip before the data.\n"
    "    n_particles: Number of particles; 0 to take it from the file.\n"
    "    field: Field to read into, keeping its other columns; None for a\n"
    "        new one.\n\n"
    "Returns:\n"
    "    Field: The field."},

  {"read_hdf5", (PyCFunction)pysif_read_hdf5, METH_VARARGS | METH_KEYWORDS,
    "read_hdf5(paths, *, x=None, y=None, z=None, ra=None, dec=None, "
    "vx=None, vy=None, vz=None, w=None, length_scale=1.0, fraction=1.0, "
    "seed=0)\n"
    "--\n\n"
    "Reads datasets of HDF5 files, one file after another, into a Field.\n\n"
    "Args:\n"
    "    paths: Input file, or a list of them.\n"
    "    x: Dataset path of the x positions.\n"
    "    y: Dataset path of the y positions.\n"
    "    z: Dataset path of the z positions, or of the redshifts with ra and "
    "dec.\n"
    "    ra: Dataset path of the right ascensions, in degrees, in place of x.\n"
    "    dec: Dataset path of the declinations, in degrees, in place of y.\n"
    "    vx: Dataset path of the x velocities; all three or none.\n"
    "    vy: Dataset path of the y velocities.\n"
    "    vz: Dataset path of the z velocities.\n"
    "    w: Dataset path of the weights; None for none.\n"
    "        'Group/Dataset[i]' selects column i of a 2D dataset.\n"
    "    length_scale: Factor applied to Cartesian positions.\n"
    "    fraction: Fraction of the rows to keep, in (0, 1].\n"
    "    seed: Seed of the subsample.\n\n"
    "Returns:\n"
    "    Field: The field."},

  {"read_gadget", (PyCFunction)pysif_read_gadget, METH_VARARGS | METH_KEYWORDS,
    "read_gadget(path, *, ptype=1, velocities=None, masses=False, "
    "length='auto', fraction=1.0, seed=0, format='auto')\n"
    "--\n\n"
    "Reads one particle type of a GADGET snapshot.\n\n"
    "Args:\n"
    "    path: Snapshot file, or base name of a multi-file snapshot.\n"
    "    ptype: Particle type, 0 to 5.\n"
    "    velocities: None to skip, 'raw' as stored, or 'peculiar'.\n"
    "    masses: Read masses into the weights.\n"
    "    length: Length unit of the snapshot: 'auto' (HDF5 only), 'kpc' or\n"
    "        'mpc' (per h).\n"
    "    fraction: Fraction of the particles to keep, in (0, 1].\n"
    "    seed: Seed of the subsample.\n"
    "    format: 'auto', 1, 2 or 'hdf5'.\n\n"
    "Returns:\n"
    "    tuple: (Field, box_length), in Mpc/h."},

  {"gadget_header", (PyCFunction)pysif_gadget_header,
    METH_VARARGS | METH_KEYWORDS,
    "gadget_header(path, format='auto')\n"
    "--\n\n"
    "Reads the header of a GADGET snapshot file.\n\n"
    "Args:\n"
    "    path: Snapshot file, or base name of a multi-file snapshot.\n"
    "    format: 'auto', 1, 2 or 'hdf5'.\n\n"
    "Returns:\n"
    "    dict: The header fields."},

  {"inspect_gadget", (PyCFunction)pysif_inspect_gadget,
    METH_VARARGS | METH_KEYWORDS,
    "inspect_gadget(path, format='auto')\n"
    "--\n\n"
    "Prints the header of a GADGET snapshot file.\n\n"
    "Args:\n"
    "    path: Snapshot file, or base name of a multi-file snapshot.\n"
    "    format: 'auto', 1, 2 or 'hdf5'."},

  {"read_fits", (PyCFunction)pysif_read_fits, METH_VARARGS | METH_KEYWORDS,
    "read_fits(paths, *, x=None, y=None, z=None, ra=None, dec=None, "
    "vx=None, vy=None, vz=None, w=None, where=None, hdu=None, fraction=1.0, "
    "seed=0)\n"
    "--\n\n"
    "Reads FITS tables, one file after another, into a Field.\n\n"
    "Args:\n"
    "    paths: Input file, or a list of them.\n"
    "    x: Column or cfitsio expression of the x positions.\n"
    "    y: Column or cfitsio expression of the y positions.\n"
    "    z: Column or cfitsio expression of the z positions, or of the\n"
    "        redshifts with ra and dec.\n"
    "    ra: Column or cfitsio expression of the right ascensions, in\n"
    "        degrees, in place of x.\n"
    "    dec: Column or cfitsio expression of the declinations, in degrees,\n"
    "        in place of y.\n"
    "    vx: Column or cfitsio expression of the x velocities; all three or "
    "none.\n"
    "    vy: Column or cfitsio expression of the y velocities.\n"
    "    vz: Column or cfitsio expression of the z velocities.\n"
    "    w: Column or cfitsio expression of the weights; None for none.\n"
    "    where: Row filter, a cfitsio expression; None to keep every row.\n"
    "    hdu: Table, by EXTNAME or extension number; None for the first\n"
    "        table.\n"
    "    fraction: Fraction of the rows to keep, in (0, 1].\n"
    "    seed: Seed of the subsample.\n\n"
    "Returns:\n"
    "    Field: The field."},

  {"inspect_fits", (PyCFunction)pysif_inspect_fits,
    METH_VARARGS | METH_KEYWORDS,
    "inspect_fits(path)\n"
    "--\n\n"
    "Prints the HDUs and table columns of a FITS file.\n\n"
    "Args:\n"
    "    path: Input file."},

  {"write_catalogue_fits", (PyCFunction)pysif_write_catalogue_fits,
    METH_VARARGS | METH_KEYWORDS,
    "write_catalogue_fits(filepath, catalogue)\n"
    "--\n\n"
    "Writes a catalogue to the CATALOGUE table of a FITS file.\n\n"
    "Without FITS support, or if the file holds one sif did not write,\n"
    "writes a text file next to filepath.\n\n"
    "Args:\n"
    "    filepath: Output file, created if missing.\n"
    "    catalogue: Catalogue."},

  {"read_catalogue_fits", (PyCFunction)pysif_read_catalogue_fits,
    METH_VARARGS | METH_KEYWORDS,
    "read_catalogue_fits(filepath)\n"
    "--\n\n"
    "Reads a catalogue from the CATALOGUE table of a FITS file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n\n"
    "Returns:\n"
    "    Catalogue: The catalogue."},

  {"write_profiles_fits", (PyCFunction)pysif_write_profiles_fits,
    METH_VARARGS | METH_KEYWORDS,
    "write_profiles_fits(filepath, profiles)\n"
    "--\n\n"
    "Writes profiles to a FITS file.\n\n"
    "Without FITS support, or if the file holds one sif did not write,\n"
    "writes a text file next to filepath.\n\n"
    "Args:\n"
    "    filepath: Output file, created if missing.\n"
    "    profiles: Profiles."},

  {"read_profiles_fits", (PyCFunction)pysif_read_profiles_fits,
    METH_VARARGS | METH_KEYWORDS,
    "read_profiles_fits(filepath)\n"
    "--\n\n"
    "Reads profiles from a FITS file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n\n"
    "Returns:\n"
    "    Profiles: The profiles present in the file."},

  {"write_size_function_fits", (PyCFunction)pysif_write_size_function_fits,
    METH_VARARGS | METH_KEYWORDS,
    "write_size_function_fits(filepath, size_function)\n"
    "--\n\n"
    "Writes a size function to a FITS file.\n\n"
    "Without FITS support, or if the file holds one sif did not write,\n"
    "writes a text file next to filepath.\n\n"
    "Args:\n"
    "    filepath: Output file, created if missing.\n"
    "    size_function: SizeFunction."},

  {"read_size_function_fits", (PyCFunction)pysif_read_size_function_fits,
    METH_VARARGS | METH_KEYWORDS,
    "read_size_function_fits(filepath)\n"
    "--\n\n"
    "Reads a size function from a FITS file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n\n"
    "Returns:\n"
    "    SizeFunction: The size function."},

  {"write_size_function_set_fits",
    (PyCFunction)pysif_write_size_function_set_fits,
    METH_VARARGS | METH_KEYWORDS,
    "write_size_function_set_fits(filepath, size_function_set)\n"
    "--\n\n"
    "Writes a set of size functions to a FITS file.\n\n"
    "Without FITS support, or if the file holds one sif did not write,\n"
    "writes a text file next to filepath.\n\n"
    "Args:\n"
    "    filepath: Output file, created if missing.\n"
    "    size_function_set: SizeFunctionSet."},

  {"read_size_function_set_fits",
    (PyCFunction)pysif_read_size_function_set_fits,
    METH_VARARGS | METH_KEYWORDS,
    "read_size_function_set_fits(filepath)\n"
    "--\n\n"
    "Reads a set of size functions from a FITS file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n\n"
    "Returns:\n"
    "    SizeFunctionSet: The set."},

  {"fits_key", (PyCFunction)pysif_fits_key, METH_VARARGS | METH_KEYWORDS,
    "fits_key(path, key, hdu=None)\n"
    "--\n\n"
    "Value of a FITS header keyword.\n\n"
    "Args:\n"
    "    path: Input file.\n"
    "    key: Keyword name.\n"
    "    hdu: HDU, by EXTNAME or extension number; None for the primary\n"
    "        header.\n\n"
    "Returns:\n"
    "    int, float, str or bool: The value, or None if missing."},

  {"set_fits_key", (PyCFunction)pysif_set_fits_key,
    METH_VARARGS | METH_KEYWORDS,
    "set_fits_key(path, key, value, hdu=None)\n"
    "--\n\n"
    "Writes a FITS header keyword, replacing any of the same name.\n\n"
    "Args:\n"
    "    path: File, which must exist.\n"
    "    key: Keyword name.\n"
    "    value: int, float, bool (written as 1 or 0) or str, or the NumPy\n"
    "        scalar of one.\n"
    "    hdu: HDU, by EXTNAME or extension number; None for the primary\n"
    "        header."},

  {"write_catalogue_ascii", (PyCFunction)pysif_write_catalogue_ascii,
    METH_VARARGS | METH_KEYWORDS,
    "write_catalogue_ascii(filepath, catalogue)\n"
    "--\n\n"
    "Writes a catalogue to a text file.\n\n"
    "Args:\n"
    "    filepath: Output file, overwritten if it exists.\n"
    "    catalogue: Catalogue."},

  {"read_catalogue_ascii", (PyCFunction)pysif_read_catalogue_ascii,
    METH_VARARGS | METH_KEYWORDS,
    "read_catalogue_ascii(filepath, format=None)\n"
    "--\n\n"
    "Reads a catalogue from a text file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n"
    "    format: Column format, e.g. '* x y z * r'; None to read the file's\n"
    "        own header.\n\n"
    "Returns:\n"
    "    Catalogue: The catalogue."},

  {"write_power_spectrum_ascii", (PyCFunction)pysif_write_power_spectrum_ascii,
    METH_VARARGS | METH_KEYWORDS,
    "write_power_spectrum_ascii(filepath, power_spectrum)\n"
    "--\n\n"
    "Writes a power spectrum to a text file, metadata in the header.\n\n"
    "Args:\n"
    "    filepath: Output file, overwritten if it exists.\n"
    "    power_spectrum: PowerSpectrum."},

  {"read_power_spectrum_ascii", (PyCFunction)pysif_read_power_spectrum_ascii,
    METH_VARARGS | METH_KEYWORDS,
    "read_power_spectrum_ascii(filepath, format=None, *, units=None, z=None, "
    "cosmology=None)\n"
    "--\n\n"
    "Reads a power spectrum from a text file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n"
    "    format: Column format, e.g. '* k pk pk': one k, one pk per\n"
    "        redshift, '*' for a column not read; None to read a file sif\n"
    "        wrote, from its header.\n"
    "    units: 'h' or 'physical'; required with format.\n"
    "    z: Redshift of each pk column, a number or an array; required\n"
    "        with format.\n"
    "    cosmology: Dict of the parameters it was computed with; ignored if\n"
    "        the file has them.\n\n"
    "Returns:\n"
    "    PowerSpectrum: The power spectrum."},

  {"write_size_function_ascii",
    (PyCFunction)pysif_write_size_function_ascii,
    METH_VARARGS | METH_KEYWORDS,
    "write_size_function_ascii(filepath, size_function)\n"
    "--\n\n"
    "Writes a size function to a text file, metadata in the header.\n\n"
    "Args:\n"
    "    filepath: Output file, overwritten if it exists.\n"
    "    size_function: SizeFunction."},

  {"read_size_function_ascii",
    (PyCFunction)pysif_read_size_function_ascii,
    METH_VARARGS | METH_KEYWORDS,
    "read_size_function_ascii(filepath)\n"
    "--\n\n"
    "Reads a size function from a text file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n\n"
    "Returns:\n"
    "    SizeFunction: The size function."},

  {"write_size_function_set_ascii",
    (PyCFunction)pysif_write_size_function_set_ascii,
    METH_VARARGS | METH_KEYWORDS,
    "write_size_function_set_ascii(filepath, size_function_set)\n"
    "--\n\n"
    "Writes a set of size functions to a text file, metadata in the header.\n\n"
    "Args:\n"
    "    filepath: Output file, overwritten if it exists.\n"
    "    size_function_set: SizeFunctionSet."},

  {"read_size_function_set_ascii",
    (PyCFunction)pysif_read_size_function_set_ascii,
    METH_VARARGS | METH_KEYWORDS,
    "read_size_function_set_ascii(filepath)\n"
    "--\n\n"
    "Reads a set of size functions from a text file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n\n"
    "Returns:\n"
    "    SizeFunctionSet: The set."},

  {"write_profiles_ascii", (PyCFunction)pysif_write_profiles_ascii,
    METH_VARARGS | METH_KEYWORDS,
    "write_profiles_ascii(filepath, profiles, catalogue)\n"
    "--\n\n"
    "Writes profiles to a text file.\n\n"
    "Args:\n"
    "    filepath: Output file, overwritten if it exists.\n"
    "    profiles: Profiles.\n"
    "    catalogue: Catalogue the profiles were measured on."},

  {"read_profiles_ascii", (PyCFunction)pysif_read_profiles_ascii,
    METH_VARARGS | METH_KEYWORDS,
    "read_profiles_ascii(filepath)\n"
    "--\n\n"
    "Reads profiles from a text file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n\n"
    "Returns:\n"
    "    tuple: (Profiles, Catalogue)."},

  {"write_catalogue_hdf5", (PyCFunction)pysif_write_catalogue_hdf5,
    METH_VARARGS | METH_KEYWORDS,
    "write_catalogue_hdf5(filepath, catalogue)\n"
    "--\n\n"
    "Writes a catalogue to /catalogue of an HDF5 file.\n\n"
    "Without HDF5 support, or if the file holds one sif did not write,\n"
    "writes a text file next to filepath.\n\n"
    "Args:\n"
    "    filepath: Output file, created if missing.\n"
    "    catalogue: Catalogue."},

  {"read_catalogue_hdf5", (PyCFunction)pysif_read_catalogue_hdf5,
    METH_VARARGS | METH_KEYWORDS,
    "read_catalogue_hdf5(filepath)\n"
    "--\n\n"
    "Reads a catalogue from /catalogue of an HDF5 file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n\n"
    "Returns:\n"
    "    Catalogue: The catalogue."},

  {"write_profiles_hdf5", (PyCFunction)pysif_write_profiles_hdf5,
    METH_VARARGS | METH_KEYWORDS,
    "write_profiles_hdf5(filepath, profiles)\n"
    "--\n\n"
    "Writes profiles to an HDF5 file.\n\n"
    "Without HDF5 support, or if the file holds one sif did not write,\n"
    "writes a text file next to filepath.\n\n"
    "Args:\n"
    "    filepath: Output file, created if missing.\n"
    "    profiles: Profiles."},

  {"read_profiles_hdf5", (PyCFunction)pysif_read_profiles_hdf5,
    METH_VARARGS | METH_KEYWORDS,
    "read_profiles_hdf5(filepath)\n"
    "--\n\n"
    "Reads profiles from an HDF5 file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n\n"
    "Returns:\n"
    "    Profiles: The profiles present in the file."},

  {"write_size_function_hdf5", (PyCFunction)pysif_write_size_function_hdf5,
    METH_VARARGS | METH_KEYWORDS,
    "write_size_function_hdf5(filepath, size_function)\n"
    "--\n\n"
    "Writes a size function to /size_function of an HDF5 file.\n\n"
    "Without HDF5 support, or if the file holds one sif did not write,\n"
    "writes a text file next to filepath.\n\n"
    "Args:\n"
    "    filepath: Output file, created if missing.\n"
    "    size_function: SizeFunction."},

  {"read_size_function_hdf5", (PyCFunction)pysif_read_size_function_hdf5,
    METH_VARARGS | METH_KEYWORDS,
    "read_size_function_hdf5(filepath)\n"
    "--\n\n"
    "Reads a size function from /size_function of an HDF5 file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n\n"
    "Returns:\n"
    "    SizeFunction: The size function."},

  {"write_size_function_set_hdf5",
    (PyCFunction)pysif_write_size_function_set_hdf5,
    METH_VARARGS | METH_KEYWORDS,
    "write_size_function_set_hdf5(filepath, size_function_set)\n"
    "--\n\n"
    "Writes a set of size functions to /size_function_set of an HDF5 file.\n\n"
    "Without HDF5 support, or if the file holds one sif did not write,\n"
    "writes a text file next to filepath.\n\n"
    "Args:\n"
    "    filepath: Output file, created if missing.\n"
    "    size_function_set: SizeFunctionSet."},

  {"read_size_function_set_hdf5",
    (PyCFunction)pysif_read_size_function_set_hdf5,
    METH_VARARGS | METH_KEYWORDS,
    "read_size_function_set_hdf5(filepath)\n"
    "--\n\n"
    "Reads a set of size functions from /size_function_set of an HDF5 file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n\n"
    "Returns:\n"
    "    SizeFunctionSet: The set."},

  {"write_power_spectrum_hdf5", (PyCFunction)pysif_write_power_spectrum_hdf5,
    METH_VARARGS | METH_KEYWORDS,
    "write_power_spectrum_hdf5(filepath, power_spectrum)\n"
    "--\n\n"
    "Writes a power spectrum to /power_spectrum of an HDF5 file.\n\n"
    "Without HDF5 support, or if the file holds one sif did not write,\n"
    "writes a text file next to filepath.\n\n"
    "Args:\n"
    "    filepath: Output file, created if missing.\n"
    "    power_spectrum: PowerSpectrum."},

  {"read_power_spectrum_hdf5", (PyCFunction)pysif_read_power_spectrum_hdf5,
    METH_VARARGS | METH_KEYWORDS,
    "read_power_spectrum_hdf5(filepath)\n"
    "--\n\n"
    "Reads a power spectrum from /power_spectrum of an HDF5 file.\n\n"
    "Args:\n"
    "    filepath: Input file.\n\n"
    "Returns:\n"
    "    PowerSpectrum: The power spectrum."},

  {"set_hdf5_attr", (PyCFunction)pysif_set_hdf5_attr,
    METH_VARARGS | METH_KEYWORDS,
    "set_hdf5_attr(filepath, key, value, group=None)\n"
    "--\n\n"
    "Sets an attribute of an HDF5 file or of one of its groups.\n\n"
    "Args:\n"
    "    filepath: File; created if missing when group is None.\n"
    "    key: Attribute name.\n"
    "    value: int, float, bool (written as 1 or 0) or str, or the NumPy\n"
    "        scalar of one.\n"
    "    group: Group, e.g. 'catalogue'; None for the root."},

  {"get_hdf5_attr", (PyCFunction)pysif_get_hdf5_attr,
    METH_VARARGS | METH_KEYWORDS,
    "get_hdf5_attr(filepath, key, group=None)\n"
    "--\n\n"
    "Reads an attribute of an HDF5 file or of one of its groups.\n\n"
    "Args:\n"
    "    filepath: Input file.\n"
    "    key: Attribute name.\n"
    "    group: Group, e.g. 'catalogue'; None for the root.\n\n"
    "Returns:\n"
    "    int, float or str: The value."},

  {"get_hdf5_attrs", (PyCFunction)pysif_get_hdf5_attrs,
    METH_VARARGS | METH_KEYWORDS,
    "get_hdf5_attrs(filepath, group=None)\n"
    "--\n\n"
    "Reads all attributes of an HDF5 file or of one of its groups.\n\n"
    "Args:\n"
    "    filepath: Input file.\n"
    "    group: Group, e.g. 'catalogue'; None for the root.\n\n"
    "Returns:\n"
    "    dict: Name to value; None for values of other types."},

  {"describe", (PyCFunction)pysif_describe, METH_VARARGS | METH_KEYWORDS,
    "describe(path, format=None)\n"
    "--\n\n"
    "Describes a file, reading only its headers.\n\n"
    "Args:\n"
    "    path: File, or base name of a multi-file snapshot.\n"
    "    format: 'ascii', 'fits', 'hdf5', 'gadget', 'xfield' or\n"
    "        'checkpoint'; None to detect it.\n\n"
    "Returns:\n"
    "    dict: The description: format, metadata, tables and arrays."},

  {"check", (PyCFunction)pysif_check, METH_VARARGS | METH_KEYWORDS,
    "check(path, format=None)\n"
    "--\n\n"
    "Checks a file, reading all of it.\n\n"
    "Args:\n"
    "    path: File, or base name of a multi-file snapshot.\n"
    "    format: As for describe().\n\n"
    "Returns:\n"
    "    dict: The description, value ranges, and the problems found."},

  {"inspect", (PyCFunction)pysif_inspect, METH_VARARGS | METH_KEYWORDS,
    "inspect(path, format=None, *, check=False)\n"
    "--\n\n"
    "Prints describe() or check() of a file.\n\n"
    "Args:\n"
    "    path: File, or base name of a multi-file snapshot.\n"
    "    format: As for describe().\n"
    "    check: Print check() instead of describe()."},

  {NULL, NULL, 0, NULL}};

static struct PyModuleDef io_module = {PyModuleDef_HEAD_INIT,
  .m_name = "pysif.io",
  .m_doc =
    "Reading and writing fields, catalogues and their products.",
  .m_size = -1, .m_methods = io_methods};

/* Submodule exporter called from the parent module initialisation routing */
PyObject* py_sif_init_io(void) { return PyModule_Create(&io_module); }
