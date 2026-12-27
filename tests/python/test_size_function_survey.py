# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""pysif.measure.size_function_survey_poisson() and _covariance(), on a cube of
voids of known density whose footprints are measured here, in NumPy."""

from functools import lru_cache

import numpy as np
import pysif
import pytest

M = pysif.measure

BOX, N_GRID = 200.0, 64
CELL = BOX / N_GRID
# A cube of exactly 32 grid nodes: its randoms reach nodes 16-47.
LO, SIDE = 16 * CELL - CELL / 2, 32 * CELL
OFFSET = np.array([1000.0, -300.0, 55.0])
EDGES = np.geomspace(5, 20, 5)
F = 0.8


def footprint(c, r):
    """The finder's: the share of a lattice in the sphere that is on observed
    nodes."""
    out = np.empty(len(r))
    for i, (x, ri) in enumerate(zip(c, r)):
        h = max(ri / 8, CELL / 2)
        a = (np.arange(int(2 * ri / h) + 2) + 0.5) * h
        a = np.concatenate([-a[::-1], a])
        d = np.stack(np.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3)
        d = d[(d**2).sum(1) <= ri**2]
        node = np.floor((x + d) / CELL + 0.5)
        out[i] = np.mean(np.all((node >= 16) & (node <= 47), axis=1))
    return out


@lru_cache
def voids(seed, n=4000, on_nodes=False):
    """Voids uniform in the cube and in ln R, in a frame of their own."""
    rng = np.random.default_rng(seed)
    r = np.exp(rng.uniform(np.log(5), np.log(20), n))
    c = (rng.integers(16, 48, (n, 3)) * CELL if on_nodes
         else LO + SIDE * rng.random((n, 3)))
    f = footprint(c, r)
    return pysif.catalogue_from_numpy(*(c - OFFSET).T, r, footprint=f,
                                      footprint_shell=f)


def randoms(seed, n=300_000, lo=LO, side=SIDE):
    x = lo + side * np.random.default_rng(seed).random((3, n))
    return pysif.ChainMesh(16, BOX, pysif.field_from_numpy(*x.astype(pysif.real)))


@pytest.fixture(scope="module")
def survey():
    """random_mesh, grid and offset."""
    return randoms(7), pysif.Grid(n_cells=N_GRID, box_length=BOX), OFFSET


@pytest.fixture(scope="module")
def cat():
    return voids(1)


# The far corner of the sky from a cube 100 across: patches some 5 deg wide.
OBSERVER = -OFFSET + [100.0, 100.0, -900.0]


@pytest.mark.parametrize("on_nodes", [False, True])
def test_recovers_the_density(survey, on_nodes):
    """Though near the faces most of the large voids are not kept, and though
    how many are is another share if they sit on the nodes."""
    n = 4000
    cat = voids(3, n, on_nodes)
    vsf = M.size_function_survey_poisson(cat, *survey, EDGES, F, units="ln_r")
    truth = n / SIDE**3 / np.log(4)
    assert np.all(np.abs(vsf.values - truth) < 3.5 * vsf.poisson_error)
    kept = cat.footprint >= np.float32(F)
    np.testing.assert_array_equal(
        vsf.counts, np.histogram(cat.radii[kept], vsf.r_edges)[0])
    assert (vsf.source, vsf.units, vsf.n_boxes, vsf.volume, vsf.join) == (
        "survey", "ln_r", 1, None, None)


@pytest.mark.parametrize("on_nodes", [False, True])
def test_weights_are_the_effective_volume(survey, on_nodes):
    """One over survey_effective_volume() at the radius of every void. Up to 4
    cells the finder's lattice is fixed, the volume a staircase, and the weights
    exact; from there on they are interpolated."""
    mesh, grid, _ = survey
    cat = voids(3, on_nodes=on_nodes)
    edges = np.array([5.0, 8.0, 12.0, 20.0])
    vsf = M.size_function_survey_poisson(cat, *survey, edges, F, units="r")

    r = cat.radii[cat.footprint >= np.float32(F)].astype(float)
    step = np.floor(((r / (CELL / 2))**2 - 0.75) / 2).astype(int)
    stairs = np.sqrt(2 * np.arange(32) + 1.75) * CELL / 2
    scaled = np.geomspace(4 * CELL, 20, 40)
    v = M.survey_effective_volume(mesh, grid, np.append(stairs, scaled), F,
                                  on_nodes=on_nodes)
    v = np.where(r < 4 * CELL, v[np.minimum(step, 31)],
                 np.interp(r, scaled, v[32:]))
    for power, measured in (1, vsf.values), (2, vsf.poisson_error**2):
        by_hand = np.histogram(r, edges, weights=v**-power)[0]
        by_hand /= np.diff(edges)**power
        np.testing.assert_allclose(measured[:2], by_hand[:2], rtol=1e-5)
        np.testing.assert_allclose(measured[2], by_hand[2], rtol=2e-2)

    # The mean of the volume over the bin.
    x = np.linspace(5, 8, 3001)
    stairs_at = np.floor(((x / (CELL / 2))**2 - 0.75) / 2).astype(int)
    v_mean = M.survey_effective_volume(mesh, grid, stairs, F,
                                       on_nodes=on_nodes)[stairs_at].mean()
    np.testing.assert_allclose(vsf.effective_volume[0], v_mean, rtol=1e-2)


def test_jackknife_of_equal_patches(survey, cat):
    """With every void kept V_eff is the volume at any radius and the patches
    have equal shares of it, so the covariance is that of the counts."""
    n = 40
    vsf = M.size_function_survey_covariance(
        cat, *survey, EDGES, 0.0, n, units="r", observer=OBSERVER,
        n_centres=50_000)
    norm = SIDE**3 * np.diff(EDGES)
    np.testing.assert_allclose(vsf.values, vsf.counts / norm, rtol=1e-5)
    np.testing.assert_allclose(vsf.effective_volume, SIDE**3, rtol=1e-5)
    counts = vsf.region_counts
    np.testing.assert_array_equal(counts.sum(axis=0), vsf.counts)
    assert counts.sum(axis=1).min() > 0.5 * 4000 / n
    expected = n * np.cov(counts.T.astype(float)) / np.outer(norm, norm)
    error = np.sqrt(np.diag(expected))
    np.testing.assert_allclose(vsf.covariance / np.outer(error, error),
                               expected / np.outer(error, error), atol=0.03)
    assert (vsf.method, vsf.n_regions, vsf.regions_per_side) == (
        "jackknife", n, None)


def test_set(survey, cat):
    """Several size functions are each what they are alone."""
    other = voids(2, 2000)
    edges = [EDGES, np.array([6.0, 9.0, 15.0])]
    kw = dict(units="ln_r", observer=OBSERVER, n_centres=50_000)
    vsfs = M.size_function_survey_covariance([cat, other], *survey, edges, F, 30,
                                             **kw)
    assert isinstance(vsfs, pysif.SizeFunctionSet) and len(vsfs) == 2
    poisson = M.size_function_survey_poisson(cat, *survey, EDGES, F,
                                             units="ln_r", n_centres=50_000)
    np.testing.assert_allclose(vsfs[0].values, poisson.values, rtol=1e-6)
    for vsf in (poisson, *vsfs):
        assert vsf.metadata == {"min_footprint": pytest.approx(F, rel=1e-12)}
    np.testing.assert_array_equal(vsfs[1].counts, vsfs[1].region_counts.sum(0))
    assert np.linalg.eigvalsh(vsfs.covariance).min() > 0

    # The same voids twice are fully correlated.
    twice = M.size_function_survey_covariance([cat, cat], *survey, EDGES, F, 30,
                                              **kw)
    np.testing.assert_array_equal(twice.cross_covariance(0, 1),
                                  twice[0].covariance)
    np.testing.assert_allclose(twice[0].covariance, vsfs[0].covariance,
                               rtol=1e-9)


def test_joined_footprints(survey, cat):
    """Two footprints are one of twice the volume, each with its patches."""
    mesh, grid, offset = survey
    other = voids(2, 4000)
    lists = [cat, other], [mesh, mesh], [grid, grid], [offset, offset]
    kw = dict(units="ln_r", join="independent")
    both = M.size_function_survey_poisson(*lists, EDGES, F, **kw)
    one, two = (M.size_function_survey_poisson(c, *survey, EDGES, F,
                                               units="ln_r")
                for c in (cat, other))
    np.testing.assert_allclose(both.values, (one.values + two.values) / 2,
                               rtol=1e-5)
    np.testing.assert_allclose(both.effective_volume, 2 * one.effective_volume,
                               rtol=1e-5)
    assert (both.join, both.n_boxes) == ("independent", 2)

    cov = M.size_function_survey_covariance(*lists, EDGES, F, 20,
                                            observer=OBSERVER,
                                            n_centres=20_000, **kw)
    np.testing.assert_array_equal(cov.region_counts[:10].sum(0), one.counts)
    np.testing.assert_array_equal(cov.region_counts[10:].sum(0), two.counts)
    nested = M.size_function_survey_covariance(
        [lists[0]], *lists[1:], EDGES, F, 20, observer=OBSERVER,
        n_centres=20_000, **kw)
    np.testing.assert_array_equal(nested[0].covariance, cov.covariance)


def test_empty_and_far_bins(survey, cat):
    """Bins past what the footprint can hold are 0, and so is their volume."""
    vsf = M.size_function_survey_poisson(cat, *survey, [5.0, 20.0, 80.0, 160.0],
                                         F, units="ln_r")
    np.testing.assert_array_equal(vsf.values[1:], 0)
    assert vsf.effective_volume[2] == 0


def test_refusals(survey, cat):
    mesh, grid, offset = survey
    poisson, covariance = (M.size_function_survey_poisson,
                           M.size_function_survey_covariance)
    kw = dict(units="ln_r")
    fp = "not those of this random_mesh"
    plain = pysif.catalogue_from_numpy(*np.full((3, 1), 100.0), [10.0])
    unknown = pysif.catalogue_from_numpy(*np.full((3, 1), 100.0), [10.0],
                                         footprint=[-1.0],
                                         footprint_shell=[-1.0])
    sparse = randoms(1, 400)  # as many as a data catalogue may have
    shifted = offset + [CELL, 0, 0]
    coarse = pysif.Grid(n_cells=20, box_length=BOX)
    cases = [
        (ValueError, fp, lambda: poisson(cat, sparse, grid, offset, EDGES, F, **kw)),
        (ValueError, fp, lambda: poisson(cat, mesh, coarse, offset, EDGES, F, **kw)),
        (ValueError, fp, lambda: poisson(cat, mesh, grid, shifted, EDGES, F, **kw)),
        (ValueError, fp, lambda: poisson(cat, mesh, grid, None, EDGES, F, **kw)),
        (ValueError, "no footprints", lambda: poisson(plain, *survey, EDGES, F, **kw)),
        (ValueError, "not measured", lambda: poisson(unknown, *survey, EDGES, F, **kw)),
        (ValueError, "min_footprint", lambda: poisson(cat, *survey, EDGES, 1.5, **kw)),
        (ValueError, "n_centres",
         lambda: poisson(cat, *survey, EDGES, F, n_centres=0, **kw)),
        (ValueError, "increasing", lambda: poisson(cat, *survey, [5, 4], F, **kw)),
        (TypeError, "units", lambda: poisson(cat, *survey, EDGES, F)),
        (ValueError, "several", lambda: poisson([cat, cat], *survey, EDGES, F, **kw)),
        (TypeError, "ChainMesh", lambda: poisson(cat, grid, grid, offset, EDGES, F, **kw)),
        (TypeError, "grid: ", lambda: poisson(cat, mesh, mesh, offset, EDGES, F, **kw)),
        (ValueError, "offset", lambda: poisson(cat, mesh, grid, [1, 2], EDGES, F, **kw)),
        (TypeError, "random_mesh",
         lambda: poisson([cat, cat], *survey, EDGES, F, join="independent", **kw)),
        (ValueError, "grid: 1 ",
         lambda: poisson([cat, cat], [mesh] * 2, [grid], [offset] * 2, EDGES, F,
                         join="independent", **kw)),
        (ValueError, "inverted",
         lambda: poisson([cat, cat], [mesh] * 2, [grid] * 2, [offset] * 2, EDGES, F,
                         join="inverted_phases", **kw)),
        (ValueError, "n_regions", lambda: covariance(cat, *survey, EDGES, F, 1, **kw)),
        (ValueError, "n_centres",
         lambda: covariance(cat, *survey, EDGES, F, 50, n_centres=4000, **kw)),
        (ValueError, "observer",
         lambda: covariance(cat, *survey, EDGES, F, 50, observer=[np.nan] * 3, **kw)),
    ]
    for error, message, call in cases:
        with pytest.raises(error, match=message):
            call()
