# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""NumPy values wherever pysif takes a Python one: metadata in every format,
attributes, header keywords, parameters, settings, arguments and arrays.

What one stands for is kept exactly or refused, naming it; and a save that
fails leaves the file that was there, and the catalogue, as they were.
"""

import numpy as np
import pysif
import pytest
from conftest import requires_fits, requires_hdf5

FORMATS = [
    pytest.param("ascii", id="ascii"),
    pytest.param("hdf5", id="hdf5", marks=requires_hdf5),
    pytest.param("fits", id="fits", marks=requires_fits),
]

# (given, what it reads back as)
VALUES = [
    (np.float16(0.1), float(np.float16(0.1))),
    (np.float32(0.1), float(np.float32(0.1))),
    (np.float64(1 / 3), 1 / 3),
    (np.longdouble(0.25), 0.25),
    (np.float32(1), 1.0),
    (np.finfo(np.float64).max, float(np.finfo(np.float64).max)),
    (np.nextafter(1.0, 2.0), float(np.nextafter(1.0, 2.0))),
    (np.int8(-3), -3),
    (np.int16(-300), -300),
    (np.int32(-70000), -70000),
    (np.int64(np.iinfo(np.int64).min), -2**63),
    (np.uint8(200), 200),
    (np.uint16(60000), 60000),
    (np.uint32(2**32 - 1), 2**32 - 1),
    (np.uint64(2**63 - 1), 2**63 - 1),
    (np.bool_(True), 1),
    (np.bool_(False), 0),
    (np.str_("BOSS DR12"), "BOSS DR12"),
    (np.bytes_(b"abc"), "abc"),
    (np.array(0.1, dtype=np.float32), float(np.float32(0.1))),
    (np.array(7, dtype=">i4"), 7),
    (np.array(0.5, dtype=">f8"), 0.5),
    (np.array(True), 1),
    (np.array("text"), "text"),
]
IDS = [f"{type(v).__name__}-{getattr(v, 'dtype', '')}-{i}"
       for i, (v, _) in enumerate(VALUES)]

REFUSED = [
    (np.array([1.0]), TypeError),
    (np.array([1, 2]), TypeError),
    (np.complex64(1 + 2j), TypeError),
    (np.array(1j), TypeError),
    (np.datetime64("2026-01-01"), TypeError),
    (np.timedelta64(5, "s"), TypeError),
    ([1], TypeError),
    (object(), TypeError),
    (np.uint64(2**63), OverflowError),
    (2**70, OverflowError),
    ("a\0b", ValueError),
    (b"\xff", ValueError),
]


def catalogue(n=5):
    x = np.arange(1, n + 1, dtype=np.float64)
    return pysif.catalogue_from_numpy(x, x, x, x)


def write(fmt, path, cat):
    getattr(pysif.io, f"write_catalogue_{fmt}")(str(path), cat)


def read(fmt, path):
    return getattr(pysif.io, f"read_catalogue_{fmt}")(str(path))


def same(got, want):
    return type(got) is type(want) and got == want


# --- metadata ---

@pytest.mark.parametrize("fmt", FORMATS)
def test_metadata_round_trip(tmp_path, fmt):
    cat = catalogue()
    for i, (value, want) in enumerate(VALUES):
        cat.set_metadata(f"key_{i}", value)
        assert same(cat.metadata[f"key_{i}"], want), value
    write(fmt, tmp_path / "cat", cat)
    back = read(fmt, tmp_path / "cat").metadata
    for i, (value, want) in enumerate(VALUES):
        assert same(back[f"key_{i}"], want), (value, back[f"key_{i}"])


@pytest.mark.parametrize("value, error", REFUSED)
def test_metadata_refusals_name_the_key(value, error):
    cat = catalogue()
    cat.set_metadata("threshold", 1)
    with pytest.raises(error, match="threshold"):
        cat.set_metadata("threshold", value)
    assert cat.metadata["threshold"] == 1


def test_longdouble_is_never_rounded_silently():
    third = np.longdouble(1) / 3
    cat = catalogue()
    if third == np.float64(third):  # longdouble is float64 here
        cat.set_metadata("third", third)
        assert cat.metadata["third"] == 1 / 3
    else:
        with pytest.raises(ValueError, match="third.*float64"):
            cat.set_metadata("third", third)


@pytest.mark.parametrize("fmt", FORMATS)
def test_long_text(tmp_path, fmt):
    text = "".join(chr(97 + i % 26) for i in range(20000))
    cat = catalogue()
    cat.set_metadata("command", text)
    write(fmt, tmp_path / "cat", cat)
    assert read(fmt, tmp_path / "cat").metadata["command"] == text


# --- failed saves ---

@requires_fits
def test_failed_save_keeps_the_old_file(tmp_path):
    path = tmp_path / "cat.fits"
    write("fits", path, catalogue(3))
    before = path.read_bytes()

    cat = catalogue(5)
    cat.set_metadata("survey", "é")  # FITS headers are ASCII
    with pytest.raises(ValueError, match="survey"):
        write("fits", path, cat)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["cat.fits"]

    # The catalogue is still good: here in a format that can hold it.
    write("ascii", tmp_path / "cat.txt", cat)
    back = read("ascii", tmp_path / "cat.txt")
    assert back.n_voids == 5 and back.metadata["survey"] == "é"


@pytest.mark.parametrize("fmt", FORMATS)
def test_overwriting_leaves_nothing_behind(tmp_path, fmt):
    path = tmp_path / "cat"
    write(fmt, path, catalogue(3))
    write(fmt, path, catalogue(5))
    assert read(fmt, path).n_voids == 5
    assert [p.name for p in tmp_path.iterdir()] == ["cat"]


# --- attributes and header keywords ---

@requires_hdf5
@pytest.mark.parametrize("value, want", VALUES, ids=IDS)
def test_hdf5_attr(tmp_path, value, want):
    path = str(tmp_path / "a.h5")
    pysif.io.set_hdf5_attr(path, "key", value)
    assert same(pysif.io.get_hdf5_attr(path, "key"), want)


@requires_hdf5
@pytest.mark.parametrize("value, error", REFUSED + [(None, TypeError)])
def test_hdf5_attr_refusals(tmp_path, value, error):
    path = str(tmp_path / "a.h5")
    pysif.io.set_hdf5_attr(path, "threshold", 1)
    with pytest.raises(error, match="threshold"):
        pysif.io.set_hdf5_attr(path, "threshold", value)
    assert pysif.io.get_hdf5_attr(path, "threshold") == 1


@requires_fits
def test_fits_key(tmp_path):
    path = str(tmp_path / "a.fits")
    write("fits", path, catalogue())
    for value, want in VALUES:
        pysif.io.set_fits_key(path, "KEY", value)
        assert same(pysif.io.fits_key(path, "KEY"), want), value
    pysif.io.set_fits_key(path, "KEY", 1)
    for value, error in REFUSED + [(None, TypeError), ("é", ValueError)]:
        with pytest.raises(error, match="KEY"):
            pysif.io.set_fits_key(path, "KEY", value)
        assert pysif.io.fits_key(path, "KEY") == 1


# --- parameters and settings ---

def test_power_spectrum_cosmology():
    k = np.geomspace(0.01, 1, 8)

    def spectrum(name, value):
        return pysif.power_spectrum_from_numpy(k, k, z=0, units="h",
                                               cosmology={name: value})
    for value, want in VALUES:
        if np.asarray(value).dtype == bool:
            continue
        name = "Y_He" if isinstance(want, str) else "n_s"
        assert same(spectrum(name, value).params[name], want), value
    for value, error in REFUSED + [(np.bool_(True), TypeError)]:
        with pytest.raises(error, match="n_s"):
            spectrum("n_s", value)


def test_settings():
    key = "fft_tuning_max_gib"
    old = pysif.get_setting(key)
    try:
        for value in (np.float32(0.5), np.int16(2), np.uint64(3), np.array(4)):
            pysif.set_setting(key, value)
            assert float(pysif.get_setting(key)) == float(value)
        with pytest.raises(TypeError):
            pysif.set_setting(key, np.array([1.0]))
    finally:
        pysif.set_setting(key, old)


# --- arguments ---

def test_integer_arguments():
    assert pysif.Grid(np.int64(8), np.float32(10)).n_cells == 8
    for bad in (-1, 2**32, np.int64(-1), np.uint64(2**40)):
        with pytest.raises(OverflowError):
            pysif.Grid(bad, 10.0)
    with pytest.raises(TypeError):
        pysif.Grid(8.0, 10.0)


def test_select_takes_any_integer_type():
    cat = catalogue()
    for dtype in "bhilqBHILQ":
        got = cat.select(np.array([3, 1], dtype=dtype))
        np.testing.assert_array_equal(got.radii, [4, 2])
    with pytest.raises(IndexError):
        cat.select(np.array([2**64 - 1], dtype=np.uint64))


# --- arrays ---

def variants(a):
    """The same numbers, laid out otherwise."""
    wide = np.zeros((a.size, 3), dtype=a.dtype)
    wide[:, 1] = a
    record = np.zeros(a.size, dtype=[("pad", "i1"), ("a", "<f8")])  # unaligned
    record["a"] = a
    readonly = a.copy()
    readonly.flags.writeable = False
    return {
        "big-endian": a.astype(">f8"), "little-endian": a.astype("<f4"),
        "strided": wide[:, 1], "reversed": a[::-1].copy()[::-1],
        "unaligned": record["a"], "read-only": readonly, "list": a.tolist(),
        "int": a.astype(np.int16), "float16": a.astype(np.float16),
        "longdouble": a.astype(np.longdouble),
    }


def test_array_layouts(tmp_path):
    a = np.arange(1, 9, dtype=np.float64)
    path = str(tmp_path / "f.xfield")
    for name, v in variants(a).items():
        cat = pysif.catalogue_from_numpy(v, v, v, v)
        np.testing.assert_array_equal(cat.radii, a, err_msg=name)
        pysif.io.write_field(path, 10.0, v, v, v, weights=v)
        field = pysif.io.read_field(path)
        np.testing.assert_array_equal(field.x, a, err_msg=name)
        np.testing.assert_array_equal(field.weights, a, err_msg=name)


@pytest.mark.parametrize("bad", [
    np.ones(4, dtype=complex), np.ones(4, dtype="M8[s]"), np.ones(4, dtype="m8[s]"),
    np.zeros(4, dtype=[("a", "f4")]), np.array(["a"] * 4)])
def test_arrays_without_real_values(tmp_path, bad):
    ok = np.ones(4)
    with pytest.raises(TypeError, match="footprint"):
        pysif.catalogue_from_numpy(ok, ok, ok, ok, footprint=bad,
                                   footprint_shell=ok)
    with pytest.raises(TypeError, match="weights"):
        pysif.io.write_field(str(tmp_path / "f"), 10.0, ok, ok, ok, weights=bad)


def test_write_field_checks_its_columns(tmp_path):
    path = tmp_path / "f.xfield"
    a, short = np.ones(1000), np.ones(3)
    for kwargs in ({"y": short}, {"z": short}, {"weights": short},
                   {"vx": a, "vy": a, "vz": short}, {"vx": a}):
        columns = {"x": a, "y": a, "z": a, **kwargs}
        with pytest.raises(ValueError):
            pysif.io.write_field(str(path), 10.0, **columns)
    assert not path.exists()


def test_collapse_barrier_takes_any_scalar():
    radii = np.linspace(5, 20, 6)
    variance = np.linspace(2, 0.5, 6)
    cov = np.array([variance[i] for i in range(6) for j in range(i + 1)])
    barrier = np.full(6, 0.5)

    def run(c):
        return pysif.model.ep_first_crossing_counts(
            radii, cov, barrier, 2000, collapse=c, seed=np.uint64(3))
    want = run(1.5)
    for c in (np.float32(1.5), np.float64(1.5), np.array(1.5), np.full(6, 1.5)):
        np.testing.assert_array_equal(run(c), want)


def test_power_numbers():
    from pysif import power
    for value in (np.float32(0.5), np.int64(1), np.array(0.5), np.float16(0.5)):
        assert power._number("f", "h", value) == float(value)
    for value in (True, np.bool_(True), np.complex64(1), np.array([1.0]), "1"):
        with pytest.raises(TypeError, match="h"):
            power._number("f", "h", value)
