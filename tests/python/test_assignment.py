# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""Grid.assign(), its record on the grid, and deconvolution= on the finders
and pysif.measure: that each reaches the C side and comes back as it says.
The deposits and the corrections themselves are tested in C
(tests/test_field_grid.c, tests/test_fft.c)."""

import numpy as np
import pysif
import pysif.measure
import pytest

BOX, N_GRID, N = 200.0, 32, 40_000
RADII = np.array([30, 25, 20, 16], dtype=pysif.real)


@pytest.fixture(scope="module")
def field():
    rng = np.random.default_rng(5)
    pts = rng.random((3, 2 * N)) * BOX
    keep = (pts[0] - 100)**2 + (pts[1] - 100)**2 + (pts[2] - 100)**2 >= 35**2
    return pysif.field_from_numpy(*pts[:, keep][:, :N].astype(pysif.real))


@pytest.fixture(scope="module")
def mesh(field):
    cells = pysif.finders.suggest_mesh_cells(N, BOX, max_radius=float(RADII[0]))
    return pysif.ChainMesh(cells, BOX, field)


def contrast(field, **kw):
    g = pysif.Grid(n_cells=N_GRID, box_length=BOX)
    g.assign(field, **kw)
    g.to_density_contrast()
    return g


def test_fresh_grid_records_nothing():
    g = pysif.Grid(n_cells=8, box_length=BOX)
    assert g.assignment is None and g.interlaced is False


@pytest.mark.parametrize("scheme", ["ngp", "cic", "tsc", "pcs"])
@pytest.mark.parametrize("interlace", [False, True])
def test_assign_records_the_scheme(field, scheme, interlace):
    g = pysif.Grid(n_cells=N_GRID, box_length=BOX)
    g.assign(field, scheme, interlace=interlace)
    assert g.assignment == scheme and g.interlaced is interlace


def test_assign_defaults_to_cic(field):
    a, b = pysif.Grid(16, BOX), pysif.Grid(16, BOX)
    a.assign(field)
    b.assign_cic(field)
    assert a.assignment == b.assignment == "cic"
    a.to_density_contrast()
    b.to_density_contrast()
    cat_a = pysif.finders.spherical(a, RADII, -0.7)
    cat_b = pysif.finders.spherical(b, RADII, -0.7)
    assert np.array_equal(cat_a.radii, cat_b.radii)


def test_assign_refusals(field):
    g = pysif.Grid(n_cells=N_GRID, box_length=BOX)
    with pytest.raises(ValueError, match="'ngp', 'cic', 'tsc' or 'pcs'"):
        g.assign(field, "sph")
    with pytest.raises(TypeError):
        g.assign(field, "tsc", True)  # interlace is keyword-only
    with pytest.raises(ValueError, match="at least 4"):
        pysif.Grid(n_cells=3, box_length=BOX).assign(field, "tsc")


@pytest.mark.parametrize("deconvolution", ["full", "aliasing", "none"])
def test_finders_take_deconvolution(field, mesh, deconvolution):
    g = contrast(field, scheme="tsc", interlace=True)
    cat = pysif.finders.exodus_raw(g, mesh, RADII, -0.7, checkpoint=False,
                                   deconvolution=deconvolution)
    assert cat.n_voids > 0
    cat = pysif.finders.spherical(g, RADII, -0.7, deconvolution=deconvolution)
    assert cat.n_voids > 0


def test_deconvolution_changes_the_field(field):
    g = contrast(field)
    def variance(**kwargs):
        d = pysif.measure.delta_distribution_grid(g, RADII, 400, -2.0, 10.0,
                                                  **kwargs)
        c, p = np.asarray(d.delta_centres), np.asarray(d.distributions)
        p = p / p.sum(axis=1, keepdims=True)
        return (p * c**2).sum(axis=1) - (p * c).sum(axis=1)**2

    full, alias, none, kept = (
        variance(), variance(deconvolution="aliasing"),
        variance(deconvolution="none"), variance(keep_cic_window=True))
    # Each correction boosts the small scales less than the last.
    assert np.all(full > alias) and np.all(alias > none)
    assert np.array_equal(none, kept)


def test_deconvolution_refusals(field, mesh):
    g = contrast(field)
    with pytest.raises(ValueError, match="'full', 'aliasing' or 'none'"):
        pysif.finders.spherical(g, RADII, -0.7, deconvolution="partial")
    with pytest.raises(ValueError, match="'full', 'aliasing' or 'none'"):
        pysif.measure.delta_distribution_grid(g, RADII, 10, -1.0, 1.0,
                                              deconvolution="partial")
    with pytest.raises(ValueError, match="keep_cic_window=True"):
        pysif.measure.delta_distribution_grid(g, RADII, 10, -1.0, 1.0,
                                              keep_cic_window=True,
                                              deconvolution="aliasing")



VARIANTS = {
    "excursion-set": {},
    "lagrangian-excursion-set": {"overlap_radius": "lagrangian"},
}


@pytest.mark.parametrize("variant", [None, *VARIANTS])
def test_exodus_takes_variants(field, mesh, tmp_path, variant):
    # Each variant is exodus_raw() at its settings, bit for bit.
    kw = {} if variant is None else {"variant": variant}
    cat = pysif.finders.exodus(contrast(field), mesh, RADII, -0.7,
                               checkpoint=tmp_path / "run.ckpt", **kw)
    raw = pysif.finders.exodus_raw(contrast(field), mesh, RADII, -0.7,
                                   checkpoint=False,
                                   **VARIANTS[variant or "excursion-set"])
    assert cat.n_voids > 0
    np.testing.assert_array_equal(cat.radii, raw.radii)
    np.testing.assert_array_equal(cat.centres, raw.centres)


@pytest.mark.parametrize("mode", ["newton", "hill"])
def test_refine_centres(field, mesh, mode):
    # The keyword reaches the finder: the refined cells' catalogue is another.
    plain = pysif.finders.exodus_raw(contrast(field), mesh, RADII, -0.7,
                                     checkpoint=False)
    cat = pysif.finders.exodus_raw(contrast(field), mesh, RADII, -0.7,
                                   checkpoint=False, refine_centres=mode)
    assert cat.n_voids > 0
    assert not np.array_equal(cat.centres, plain.centres)


@pytest.mark.parametrize("seeds", ["cells", "minima"])
@pytest.mark.parametrize("refine", ["none", "newton", "hill"])
@pytest.mark.parametrize("overlap_rule", ["refuse", "displace", "max-volume"])
@pytest.mark.parametrize("ordering", ["legacy", "radius"])
def test_settings_are_independent(field, mesh, seeds, refine, overlap_rule,
                                  ordering):
    if overlap_rule == "max-volume" and seeds == "cells":
        pytest.skip("volume needs the minima")
    if ordering == "radius" and overlap_rule != "refuse":
        pytest.skip("the radius order needs the refuse rule")
    # Every combination runs, and keeps the overlap it was asked for.
    cat = pysif.finders.exodus_raw(contrast(field), mesh, RADII, -0.3,
                                   checkpoint=False, seeds=seeds,
                                   refine_centres=refine,
                                   overlap_rule=overlap_rule,
                                   ordering=ordering)
    assert cat.n_voids > 0
    c, r = np.asarray(cat.centres, dtype=float), np.asarray(cat.radii, float)
    c = c.T if c.shape[0] == 3 else c
    d = np.abs(c[:, None] - c[None])
    d = np.sqrt((np.minimum(d, BOX - d) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    assert (d >= (r[:, None] + r[None]) * (1 - 1e-5)).all()


def test_variant_refusals(field, mesh):
    g = contrast(field)
    with pytest.raises(ValueError, match="variant must be 'excursion-set'"):
        pysif.finders.exodus(g, mesh, RADII, -0.7, variant="excursion-peek")
    with pytest.raises(ValueError, match="seeds must be 'cells' or 'minima'"):
        pysif.finders.exodus_raw(g, mesh, RADII, -0.7, checkpoint=False,
                                 seeds="nodes")
    with pytest.raises(ValueError, match="refine_centres must be 'none'"):
        pysif.finders.exodus_raw(g, mesh, RADII, -0.7, checkpoint=False,
                                 refine_centres="gaussian-grid")
    with pytest.raises(TypeError):
        pysif.finders.exodus_raw(g, mesh, RADII, -0.7, checkpoint=False,
                                 refine_centres=True)
    with pytest.raises(ValueError, match="ordering must be 'legacy', 'fast'"):
        pysif.finders.exodus_raw(g, mesh, RADII, -0.7, checkpoint=False,
                                 ordering="size")
    for rule in ("displace", "max-volume"):
        with pytest.raises(ValueError, match="SIF_FINDER_ORDER_RADIUS"):
            pysif.finders.exodus_raw(g, mesh, RADII, -0.7, checkpoint=False,
                                     seeds="minima", ordering="radius",
                                     overlap_rule=rule)
    # What a variant fixes is not taken alongside it.
    for kw in ({"seeds": "minima"}, {"refine_centres": "newton"},
               {"overlap_rule": "displace"}, {"overlap_fraction": 0.5},
               {"deconvolution": "aliasing"}):
        with pytest.raises(TypeError):
            pysif.finders.exodus(g, mesh, RADII, -0.7, **kw)
