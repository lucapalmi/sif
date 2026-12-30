# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""pysif.SizeFunction and pysif.SizeFunctionSet: what each source fills in,
and the views of a covariance."""

import gc
from pathlib import Path

import numpy as np
import pytest

import pysif
from conftest import requires_fits, requires_hdf5

DATA = Path(__file__).resolve().parent.parent / "data" / "size_function"

EDGES = [np.array([5, 7, 9, 11], dtype=np.float32),
         np.array([6, 8, 10], dtype=np.float32)]
N_TOTAL = 5


@pytest.fixture
def full():
    """A covariance of all five bins."""
    a = np.random.default_rng(1).normal(size=(N_TOTAL, 20))
    return a @ a.T


@pytest.fixture
def region_counts():
    return np.random.default_rng(2).integers(0, 50, size=(8, N_TOTAL),
                                             dtype=np.uint64)


@pytest.fixture
def path(tmp_path, full, region_counts):
    """A set of size functions of 3 and 2 bins, as sif lays it out in HDF5."""
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "set.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("size_function_set")
        for obj in (f, g):
            obj.attrs["sif_format"] = "sif"
            obj.attrs["sif_format_version"] = np.uint32(1)
        g.attrs.update(units="ln_r", source="box", join="inverted_phases",
                       method="jackknife", volume=2e9)
        for key, value in (("n_vsfs", 2), ("n_boxes", 2),
                           ("regions_per_side", 2), ("n_regions", 8)):
            g.attrs[key] = np.uint32(value)
        g["n_bins"] = np.array([3, 2], dtype=np.uint32)
        g["r_edges"] = np.concatenate(EDGES)
        g["r_centres"] = np.concatenate(
            [np.sqrt(e[1:] * e[:-1]) for e in EDGES])
        g["values"] = np.arange(1, 6, dtype=np.float32)
        g["poisson_error"] = np.arange(1, 6, dtype=np.float32) / 10
        g["counts"] = region_counts.sum(axis=0)
        g["region_counts"] = region_counts
        g["covariance"] = full
    return path


def check_set(vsfs, full, region_counts):
    assert len(vsfs) == 2
    np.testing.assert_array_equal(vsfs.covariance, full)
    blocks = [slice(0, 3), slice(3, 5)]
    for vsf, edges, block in zip(vsfs, EDGES, blocks):
        np.testing.assert_array_equal(vsf.r_edges, edges)
        np.testing.assert_array_equal(vsf.covariance, full[block, block])
        np.testing.assert_allclose(vsf.covariance_error,
                                   np.sqrt(np.diag(full)[block]), rtol=1e-6)
        np.testing.assert_array_equal(vsf.region_counts,
                                      region_counts[:, block])
        np.testing.assert_array_equal(vsf.counts, vsf.region_counts.sum(axis=0))
        assert (vsf.units, vsf.source, vsf.join, vsf.method) == (
            "ln_r", "box", "inverted_phases", "jackknife")
        assert (vsf.n_boxes, vsf.regions_per_side, vsf.n_regions) == (2, 2, 8)
        assert vsf.volume == 2e9
    for i in range(2):
        for j in range(2):
            np.testing.assert_array_equal(vsfs.cross_covariance(i, j),
                                          full[blocks[i], blocks[j]])


@requires_hdf5
def test_set(path, full, region_counts):
    vsfs = pysif.io.read_size_function_set_hdf5(path)
    check_set(vsfs, full, region_counts)

    np.testing.assert_array_equal(vsfs[-1].values, vsfs[1].values)
    np.testing.assert_array_equal(vsfs.cross_covariance(row=-1, column=0),
                                  vsfs.cross_covariance(1, 0))
    for index in (2, -3):
        with pytest.raises(IndexError):
            vsfs[index]
        with pytest.raises(IndexError, match="column"):
            vsfs.cross_covariance(0, index)


@requires_hdf5
def test_set_files(path, tmp_path, full, region_counts):
    vsfs = pysif.io.read_size_function_set_hdf5(path)
    out = tmp_path / "out.h5"
    pysif.io.write_size_function_set_hdf5(out, vsfs)
    check_set(pysif.io.read_size_function_set_hdf5(out), full, region_counts)

    # One of a set is a size function like any other.
    pysif.io.write_size_function_hdf5(out, vsfs[1])
    np.testing.assert_array_equal(
        pysif.io.read_size_function_hdf5(out).covariance, vsfs[1].covariance)


@requires_hdf5
@requires_fits
def test_set_fits(path, tmp_path, full, region_counts):
    vsfs = pysif.io.read_size_function_set_hdf5(path)
    out = tmp_path / "out.fits"
    pysif.io.write_size_function_set_fits(out, vsfs)
    check_set(pysif.io.read_size_function_set_fits(out), full, region_counts)


@requires_hdf5
def test_views_outlive_the_set(path, full):
    covariance = pysif.io.read_size_function_set_hdf5(path)[1].covariance
    gc.collect()
    np.testing.assert_array_equal(covariance, full[3:, 3:])
    with pytest.raises(ValueError):
        covariance[0, 0] = 1.0


@requires_hdf5
@pytest.mark.parametrize("break_it, message", [
    (lambda g: g.attrs.__setitem__("join", "sideways"), "unknown value"),
    (lambda g: g.__delitem__("covariance"), "covariance: missing"),
    (lambda g: g["n_bins"].write_direct(np.array([3, 3], np.uint32)), "shape"),
])
def test_malformed_set(path, break_it, message):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "r+") as f:
        break_it(f["size_function_set"])
    with pytest.raises((OSError, ValueError), match=message):
        pysif.io.read_size_function_set_hdf5(path)


def test_bins():
    bins = pysif.measure.size_function_bins
    edges = bins(5, 50, 20)
    assert (edges[0], edges[-1], len(edges)) == (5, 50, 21)
    np.testing.assert_allclose(edges, np.geomspace(5, 50, 21), rtol=1e-6)
    np.testing.assert_allclose(bins(0, 10, n_bins=4, scale="linear"),
                               [0, 2.5, 5, 7.5, 10])
    # Up to the bin that holds stop.
    np.testing.assert_allclose(bins(5, 12, bin_size=2, scale="linear"),
                               [5, 7, 9, 11, 13])
    np.testing.assert_allclose(bins(5, 11, bin_size=2, scale="linear"),
                               [5, 7, 9, 11])
    np.testing.assert_allclose(np.diff(np.log(bins(5, 50, bin_size=0.1))), 0.1,
                               rtol=1e-4)


@pytest.mark.parametrize("kwargs, error, message", [
    ({}, TypeError, "neither given"),
    (dict(n_bins=5, bin_size=0.1), TypeError, "both given"),
    (dict(n_bins=0), ValueError, "n_bins"),
    (dict(bin_size=0), ValueError, "bin_size"),
    (dict(bin_size=-1), ValueError, "bin_size"),
    (dict(n_bins=5, scale="log"), ValueError, "scale"),
    (dict(n_bins=5, stop=5), ValueError, "stop"),
    (dict(n_bins=5, start=0), ValueError, "start"),
])
def test_bins_refusals(kwargs, error, message):
    with pytest.raises(error, match=message):
        pysif.measure.size_function_bins(**{"start": 5, "stop": 50, **kwargs})


BOX = 100.0
R_EDGES = np.array([5, 8, 12, 20], dtype=np.float32)


def catalogue(seed, n=800):
    rng = np.random.default_rng(seed)
    x, y, z = rng.random((3, n)) * BOX
    return pysif.catalogue_from_numpy(x, y, z, rng.uniform(4, 22, n))


@pytest.mark.parametrize("units", ["ln_r", "r"])
def test_poisson(units):
    cat = catalogue(1)
    vsf = pysif.measure.size_function_poisson(cat, BOX, R_EDGES, units=units)
    counts, _ = np.histogram(cat.radii, R_EDGES)
    width = np.diff(np.log(R_EDGES) if units == "ln_r" else R_EDGES)
    np.testing.assert_array_equal(vsf.counts, counts)
    np.testing.assert_allclose(vsf.values, counts / (BOX**3 * width), rtol=1e-6)
    np.testing.assert_allclose(vsf.poisson_error,
                               np.sqrt(counts) / (BOX**3 * width), rtol=1e-6)
    assert (vsf.source, vsf.units, vsf.join) == ("box", units, None)
    assert (vsf.n_boxes, vsf.volume) == (1, 1e6)
    for name in ("method", "regions_per_side", "n_regions", "region_counts",
                 "covariance", "covariance_error", "domain"):
        assert getattr(vsf, name) is None, name


def counts_per_region(cat, edges, side):
    region = np.ravel_multi_index(
        (np.stack([cat.cx, cat.cy, cat.cz]) * side / BOX).astype(int),
        (side,) * 3)
    return np.stack([np.histogram(cat.radii[region == k], edges)[0]
                     for k in range(side**3)])


@pytest.mark.parametrize("join", [None, "independent", "inverted_phases"])
def test_covariance(join):
    """The four shapes of input, against NumPy's covariance of the counts."""
    covariance = pysif.measure.size_function_covariance
    side = 3
    thresholds = [[catalogue(1), catalogue(2)], [catalogue(1, 500), catalogue(2, 500)]]
    edges = [R_EDGES, np.array([6, 10, 18], dtype=np.float32)]
    if join is None:
        thresholds = [boxes[0] for boxes in thresholds]
    kw = dict(units="ln_r", join=join)

    vsfs = covariance(thresholds, BOX, edges, side, **kw)
    assert isinstance(vsfs, pysif.SizeFunctionSet)
    rows = []
    for boxes, e in zip(thresholds, edges):
        c = [counts_per_region(box, e, side)
             for box in (boxes if join else [boxes])]
        rows.append(np.concatenate(c) if join == "independent" else sum(c))
    counts = np.hstack(rows).astype(float)
    n = len(counts)
    volume = BOX**3 * (2 if join else 1)
    norm = volume * np.concatenate([np.diff(np.log(e)) for e in edges])
    np.testing.assert_allclose(
        vsfs.covariance, n * np.cov(counts.T) / np.outer(norm, norm), rtol=1e-5)
    np.testing.assert_array_equal(vsfs[1].region_counts, rows[1])
    assert (vsfs[0].n_regions, vsfs[0].volume) == (n, volume)

    one = covariance(thresholds[0], BOX, R_EDGES, side, **kw)
    assert isinstance(one, pysif.SizeFunction)
    np.testing.assert_array_equal(one.covariance, vsfs[0].covariance)

    # One array of edges serves every size function; a list of one is a set.
    shared = covariance(thresholds, BOX, R_EDGES.tolist(), side, **kw)
    np.testing.assert_array_equal(shared[1].r_edges, R_EDGES)
    assert len(covariance(thresholds[:1], BOX, R_EDGES, side, **kw)) == 1


def test_inverse_covariance():
    cats = [catalogue(1), catalogue(2, 500)]
    vsfs = pysif.measure.size_function_covariance(cats, BOX, R_EDGES, 3,
                                                  units="ln_r")
    n_regions = 27
    n = len(vsfs.covariance)
    mask = np.arange(n) % 2 == 0
    for obj in (vsfs, vsfs[0]):
        cov = obj.covariance
        m = len(cov)
        for bins in (None, [2, 0], (0, 1), np.array([-1, 0]), slice(None, None, 2),
                     mask[:m]):
            rows = np.arange(m)[list(bins) if isinstance(bins, tuple)
                                else slice(None) if bins is None else bins]
            expected = np.linalg.inv(cov[np.ix_(rows, rows)])
            scale = np.sqrt(np.outer(np.diag(expected), np.diag(expected)))
            p = len(rows)
            for hartlap, factor in ((False, 1),
                                    (True, (n_regions - p - 2) / (n_regions - 1))):
                got = obj.inverse_covariance(bins, hartlap)
                np.testing.assert_allclose(got / scale, factor * expected / scale,
                                           atol=1e-9)
                np.testing.assert_array_equal(got, got.T)

    vsf = vsfs[0]
    few = pysif.measure.size_function_covariance(
        cats[0], BOX, np.linspace(5, 20, 7), 2, units="r")
    poisson = pysif.measure.size_function_poisson(cats[0], BOX, R_EDGES,
                                                  units="r")
    cases = [
        (TypeError, "bins", lambda: vsf.inverse_covariance(hartlap=True)),
        (TypeError, "hartlap", lambda: vsf.inverse_covariance(None)),
        (ValueError, "1D", lambda: vsf.inverse_covariance(1, True)),
        (ValueError, "0 bins", lambda: vsf.inverse_covariance([], True)),
        (ValueError, "repeated", lambda: vsf.inverse_covariance([0, 0], True)),
        (IndexError, "bounds", lambda: vsf.inverse_covariance([99], True)),
        (IndexError, "boolean", lambda: vsf.inverse_covariance([True], True)),
        (ValueError, "8 regions for 6 bins",
         lambda: few.inverse_covariance(None, True)),
        (ValueError, "no covariance",
         lambda: poisson.inverse_covariance(None, True)),
        (ValueError, "NULL",
         lambda: pysif.SizeFunction().inverse_covariance(None, True)),
        (ValueError, "NULL",
         lambda: pysif.SizeFunctionSet().inverse_covariance(None, True)),
    ]
    for error, message, call in cases:
        with pytest.raises(error, match=message):
            call()


def test_poisson_joined():
    boxes = [catalogue(1), catalogue(2)]
    vsf = pysif.measure.size_function_poisson(boxes, BOX, R_EDGES, units="r",
                                              join="inverted_phases")
    np.testing.assert_array_equal(
        vsf.counts, sum(np.histogram(b.radii, R_EDGES)[0] for b in boxes))
    assert (vsf.n_boxes, vsf.volume, vsf.join) == (2, 2e6, "inverted_phases")


def test_refusals():
    poisson = pysif.measure.size_function_poisson
    covariance = pysif.measure.size_function_covariance
    a, b = catalogue(1), catalogue(2)
    kw = dict(units="ln_r")
    cases = [
        (TypeError, "units", lambda: poisson(a, BOX, R_EDGES)),
        (ValueError, "units", lambda: poisson(a, BOX, R_EDGES, units="ln")),
        (ValueError, "join", lambda: poisson([a, b], BOX, R_EDGES, join="both", **kw)),
        (ValueError, "several", lambda: poisson([a, b], BOX, R_EDGES, **kw)),
        (ValueError, "one Catalogue",
         lambda: poisson(a, BOX, R_EDGES, join="independent", **kw)),
        (ValueError, "join", lambda: covariance([[a, b]], BOX, R_EDGES, 2, **kw)),
        (ValueError, r"catalogues\[1\]: 1 boxes",
         lambda: covariance([[a, b], [a]], BOX, R_EDGES, 2, join="independent", **kw)),
        (TypeError, r"catalogues\[1\]: int",
         lambda: covariance([a, 1], BOX, R_EDGES, 2, **kw)),
        (TypeError, r"catalogues\[0\]\[1\]: str",
         lambda: covariance([[a, "b"]], BOX, R_EDGES, 2, join="independent", **kw)),
        (TypeError, "catalogues: str", lambda: poisson("a", BOX, R_EDGES, **kw)),
        (ValueError, "empty", lambda: covariance([], BOX, R_EDGES, 2, **kw)),
        (ValueError, "3 arrays for 2",
         lambda: covariance([a, b], BOX, [R_EDGES] * 3, 2, **kw)),
        (ValueError, "edges", lambda: poisson(a, BOX, [5.0], **kw)),
        (ValueError, "edges", lambda: poisson(a, BOX, [], **kw)),
        (TypeError, "r_edges", lambda: poisson(a, BOX, None, **kw)),
        (ValueError, "increasing", lambda: poisson(a, BOX, [5, 4], **kw)),
        (ValueError, "box_length", lambda: covariance(a, 50.0, R_EDGES, 2, **kw)),
        (ValueError, "regions_per_side", lambda: covariance(a, BOX, R_EDGES, 1, **kw)),
    ]
    for error, message, call in cases:
        with pytest.raises(error, match=message):
            call()


def test_model():
    k = np.geomspace(1e-3, 10, 200)
    vsf = pysif.model.size_function_svdw(k, 2e4 * k / (1 + (k / 0.02)**2.5),
                                         [5.0, 10.0, 20.0], units="r")
    assert (vsf.source, vsf.units) == ("model", "r")
    for name in ("counts", "poisson_error", "covariance", "volume", "n_boxes"):
        assert getattr(vsf, name) is None, name


@pytest.mark.parametrize("read, extension", [
    pytest.param("read_size_function_hdf5", "h5", marks=requires_hdf5),
    pytest.param("read_size_function_fits", "fits", marks=requires_fits)])
def test_files_of_v07(read, extension):
    read = getattr(pysif.io, read)
    measured = read(DATA / f"v0.7_measured.{extension}")
    np.testing.assert_array_equal(measured.counts, [4, 2, 2, 2])
    assert (measured.source, measured.volume) == (None, None)
    model = read(DATA / f"v0.7_model.{extension}")
    assert (model.source, model.units, model.counts) == ("model", "r", None)


def test_metadata():
    edges = np.geomspace(5, 20, 5)
    vsf = pysif.measure.size_function_poisson(catalogue(1), 500, edges,
                                              units="ln_r")
    assert vsf.metadata == {}
    vsf.set_metadata("Threshold", -0.7)
    vsf.set_metadata("run", "a")
    vsf.set_metadata("n_tracers", 2**40)
    vsf.set_metadata("run", None)
    assert vsf.metadata == {"threshold": -0.7, "n_tracers": 2**40}
    for key in ("units", "volume", "naxis1", "2nd", ""):
        with pytest.raises(ValueError):
            vsf.set_metadata(key, 1)
    with pytest.raises(TypeError):
        vsf.set_metadata("x", [1])

    empty = pysif.SizeFunction()
    assert empty.metadata is None
    with pytest.raises(ValueError):
        empty.set_metadata("x", 1)


@pytest.mark.parametrize("fmt", [
    "ascii",
    pytest.param("hdf5", marks=requires_hdf5),
    pytest.param("fits", marks=requires_fits)])
def test_metadata_files(tmp_path, fmt):
    write = getattr(pysif.io, f"write_size_function_{fmt}")
    read = getattr(pysif.io, f"read_size_function_{fmt}")
    write_set = getattr(pysif.io, f"write_size_function_set_{fmt}")
    read_set = getattr(pysif.io, f"read_size_function_set_{fmt}")
    edges = np.geomspace(5, 20, 5)
    vsfs = pysif.measure.size_function_covariance(
        [catalogue(1), catalogue(2)], 500, edges, regions_per_side=3,
        units="ln_r")
    path = tmp_path / "vsf"

    vsfs[0].set_metadata("threshold", -0.5)
    vsfs[1].set_metadata("threshold", -0.7)
    vsfs[1].set_metadata("label", "b")
    write_set(path, vsfs)
    assert [f.metadata for f in read_set(path)] == [
        {"threshold": -0.5}, {"threshold": -0.7, "label": "b"}]

    write(path, vsfs[1])
    assert read(path).metadata == {"threshold": -0.7, "label": "b"}

    # a key the number of the size function makes too long for the file
    vsfs[0].set_metadata("a" * 64, 1)
    with pytest.raises(ValueError, match="at most 64"):
        write_set(path, vsfs)


FIELDS = ("units", "source", "join", "n_boxes", "volume", "r_edges",
          "r_centres", "values", "counts", "poisson_error", "effective_volume",
          "method", "regions_per_side", "n_regions", "region_counts",
          "covariance", "domain", "metadata")


def assert_same(a, b):
    for name in FIELDS:
        x, y = getattr(a, name), getattr(b, name)
        if isinstance(x, np.ndarray):
            np.testing.assert_array_equal(x, y, err_msg=name)
        else:
            assert x == y, name


def test_text(tmp_path):
    """Text files read back as they were, and as a table by loadtxt."""
    edges = np.geomspace(5, 20, 5)
    kw = dict(regions_per_side=3, units="ln_r")
    path = tmp_path / "vsf.txt"
    vsf = pysif.measure.size_function_covariance(catalogue(1), 500, edges, **kw)
    vsf.set_metadata("threshold", -0.7)
    pysif.io.write_size_function_ascii(path, vsf)
    assert_same(vsf, pysif.io.read_size_function_ascii(path))

    t = np.loadtxt(path)
    n = vsf.n_bins
    assert t.shape == (n, 6 + n + 27)
    np.testing.assert_array_equal(t[:, 2].astype(pysif.real), vsf.r_centres)
    np.testing.assert_array_equal(t[:, 3].astype(pysif.real), vsf.values)
    np.testing.assert_array_equal(t[:, 6:6 + n], vsf.covariance)
    np.testing.assert_array_equal(t[:, 6 + n:].T, vsf.region_counts)

    vsfs = pysif.measure.size_function_covariance(
        [catalogue(1), catalogue(2)], 500, [edges, edges[:3]], **kw)
    pysif.io.write_size_function_set_ascii(path, vsfs)
    back = pysif.io.read_size_function_set_ascii(path)
    assert len(back) == 2
    for a, b in zip(vsfs, back):
        assert_same(a, b)
    np.testing.assert_array_equal(back.covariance, vsfs.covariance)
    t = np.loadtxt(path)
    np.testing.assert_array_equal(t[:, 0], [1, 1, 1, 1, 2, 2])
    np.testing.assert_array_equal(t[:, 7:13], vsfs.covariance)

    with pytest.raises(OSError, match="a set of size functions"):
        pysif.io.read_size_function_ascii(path)
    with pytest.raises(FileNotFoundError):
        pysif.io.read_size_function_ascii(tmp_path / "none.txt")

    table = pysif.io.describe(path)["tables"][0]
    widths = {c["name"]: c["width"] for c in table["columns"]}
    assert widths["value"] == 1
    assert widths["covariance"] == 6 and widths["region_counts"] == 27
    assert not pysif.io.check(path)["problems"]
