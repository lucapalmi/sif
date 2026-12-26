# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""Catalogue.radii_errors: from exodus, from pysif.measure.radii_errors(),
against NumPy and against the scatter of voids whose profile is known."""

import numpy as np
import pysif
import pytest

BOX = 200.0
THRESHOLD = -0.6


def mesh_of(p, w=None, n=20):
    p = np.asarray(p, dtype=pysif.real) % pysif.real(BOX)
    field = pysif.field_from_numpy(*p.T, weights=w)
    return pysif.ChainMesh(n, BOX, field), field


def exodus(p, w=None, threshold=THRESHOLD, **kwargs):
    mesh, field = mesh_of(p, w)
    grid = pysif.Grid(n_cells=64, box_length=BOX)
    grid.assign_cic(field)
    grid.to_density_contrast()
    kwargs.setdefault("checkpoint", False)
    return pysif.finders.exodus_raw(grid, mesh, np.geomspace(25, 8, 8),
                                    threshold, **kwargs), mesh


@pytest.fixture(scope="module")
def tracers():
    """Clumps, with room between them."""
    rng = np.random.default_rng(5)
    centres = rng.random((900, 3)) * BOX
    p = np.concatenate([
        np.repeat(centres, 40, axis=0) + rng.normal(0, 6, (36000, 3)),
        rng.random((8000, 3)) * BOX])
    return p.astype(pysif.real) % pysif.real(BOX)


@pytest.fixture(scope="module")
def weights():
    return np.random.default_rng(6).uniform(0.1, 2, 44000).astype(pysif.real)


@pytest.fixture(scope="module")
def cat(tracers):
    return exodus(tracers)


def by_hand(p, w, c, r):
    """Half the range of radii where the weight inside is within its noise of
    the threshold: from the outermost that is below it by that much, or the
    centre, to the outermost not above it by more, or 2 R."""
    d = np.linalg.norm((p - c + BOX / 2) % BOX - BOX / 2, axis=1)
    order = np.argsort(d)
    d, w = d[order], w[order]
    inside = np.cumsum(w) - w
    r = r * (1 - 1e-5)
    j = np.searchsorted(d, r)
    k = (1 + THRESHOLD) * 4 / 3 * np.pi * w.sum() / BOX**3
    q = (w[:j]**2).sum() / w[:j].sum()

    def allowed(x, sign):
        return k * x**3 + sign * np.sqrt(q * k * x**3)

    low = np.nonzero(inside[:j] < allowed(d[:j], -1))[0]
    inner = d[low[-1]] if len(low) else 0.0
    far = 2 * r
    if w[d < far].sum() <= allowed(far, 1):
        return (far - inner) / 2
    ok = (d >= r) & (d < far) & (inside <= allowed(d, 1))
    return (d[ok][-1] - inner) / 2


@pytest.mark.parametrize("weighted", [False, True])
def test_against_numpy(tracers, weights, weighted):
    w = weights if weighted else np.ones(len(tracers))
    cat, _ = exodus(tracers, weights if weighted else None)
    assert cat.n_voids > 50
    expected = [by_hand(tracers.astype(float), w.astype(float),
                        c.astype(float), float(r))
                for c, r in zip(cat.centres, cat.radii)]
    np.testing.assert_allclose(cat.radii_errors, expected, rtol=1e-4)
    # Both kinds of range are there, and voids across the box's faces.
    assert (cat.radii_errors > cat.radii / 2).any()
    assert (cat.radii_errors < cat.radii / 5).any()
    assert (cat.centres.min(axis=1) < cat.radii).any()


def test_is_the_scatter():
    """Voids of the same profile, the tracers inside growing as R^4.5, each
    drawn anew: the radii scatter by the error, 1 / (1.5 sqrt(N))."""
    rng = np.random.default_rng(9)
    side, n_side, radius, n_inside, slope = 50.0, 4, 10.0, 300, 4.5
    centres = (np.stack(np.meshgrid(*[np.arange(n_side)] * 3), -1)
               .reshape(-1, 3) + 0.5) * side
    out = 2.4 * radius
    p = []
    for c in centres:
        n = rng.poisson(n_inside * (out / radius)**slope)
        u = rng.normal(size=(n, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        p.append(c + u * out * rng.random((n, 1))**(1 / slope))
    p = np.concatenate(p).astype(pysif.real)
    mean = len(p) / BOX**3
    k = n_inside / radius**3
    threshold = k / (4 / 3 * np.pi * mean) - 1

    # The finder's radius: the outermost tracer with no more than the
    # threshold's number inside.
    radii = []
    for c in centres:
        d = np.sort(np.linalg.norm(p - c, axis=1))
        d = d[d < out]
        radii.append(d[np.arange(len(d)) <= k * d**3][-1])
    cat = pysif.catalogue_from_numpy(*centres.T, radii)
    assert cat.radii_errors is None
    pysif.measure.radii_errors(cat, mesh_of(p)[0], threshold)

    expected = radius / (1.5 * np.sqrt(n_inside))
    assert np.mean(cat.radii_errors) == pytest.approx(expected, rel=0.15)
    # 64 voids give the scatter to 9%.
    assert np.std(radii) == pytest.approx(expected, rel=0.3)


def test_exodus_option(cat, tracers):
    found, mesh = cat
    assert (found.radii_errors > 0).all()
    assert not found.radii_errors.flags.writeable
    plain, _ = exodus(tracers, radii_errors=False)
    assert plain.radii_errors is None
    np.testing.assert_array_equal(plain.radii, found.radii)
    pysif.measure.radii_errors(plain, mesh, THRESHOLD)
    np.testing.assert_array_equal(plain.radii_errors, found.radii_errors)


def test_variant_option(tracers, tmp_path):
    mesh, field = mesh_of(tracers)
    for wanted in (True, False):
        grid = pysif.Grid(n_cells=64, box_length=BOX)
        grid.assign_cic(field)
        grid.to_density_contrast()
        cat = pysif.finders.exodus(grid, mesh, [20.0, 15.0], THRESHOLD,
                                   checkpoint=tmp_path / "c.ckpt",
                                   radii_errors=wanted)
        assert (cat.radii_errors is not None) == wanted


def test_prior_of_another_threshold(tracers):
    """A void that does not enclose this run's threshold has no error, and does
    not stop the others."""
    prior = pysif.catalogue_from_numpy([100.0], [100.0], [100.0], [45.0])
    cat, _ = exodus(tracers, prior=prior)
    assert cat.radii[0] == 45
    assert cat.radii_errors[0] == -1
    assert (cat.radii_errors[1:] > 0).all()


def test_columns(cat, tmp_path):
    """Copied, and in and out of NumPy and the files."""
    found, _ = cat
    some = found.select([3, 1, 1])
    np.testing.assert_array_equal(some.radii_errors,
                                  found.radii_errors[[3, 1, 1]])
    array = found.to_numpy()
    assert array.dtype.names == ("cx", "cy", "cz", "r", "r_error")
    again = pysif.catalogue_from_numpy(
        *(array[k] for k in ("cx", "cy", "cz", "r")), r_error=array["r_error"])
    np.testing.assert_array_equal(again.radii_errors, found.radii_errors)

    path = tmp_path / "voids.txt"
    pysif.io.write_catalogue_ascii(str(path), found)
    assert "#cx cy cz r r_error\n" in path.read_text()
    back = pysif.io.read_catalogue_ascii(str(path))
    np.testing.assert_array_equal(back.radii_errors, found.radii_errors)

    with pytest.raises(ValueError, match="r_error"):
        pysif.catalogue_from_numpy([1], [1], [1], [1], r_error=[1, 2])


def test_refusals(cat):
    found, mesh = cat
    errors = pysif.measure.radii_errors
    copy = found.select(np.arange(found.n_voids))
    with pytest.raises(ValueError, match="do not enclose"):
        errors(copy, mesh, -0.9)
    with pytest.raises(ValueError, match="threshold"):
        errors(copy, mesh, 0.5)
    sky = pysif.catalogue_from_numpy(ra=[1.0], dec=[1.0], z=[0.1], r=[10.0])
    with pytest.raises(ValueError, match="sky"):
        errors(sky, mesh, THRESHOLD)
    for c, r in ((np.nan, 10.0), (50.0, 0.0), (50.0, np.inf)):
        bad = pysif.catalogue_from_numpy([c], [50.0], [50.0], [r])
        with pytest.raises(ValueError, match="finite centre"):
            errors(bad, mesh, THRESHOLD)
    empty = found.select(np.zeros(0, dtype=int))
    errors(empty, mesh, THRESHOLD)
