# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""pysif.measure.power_spectrum(): what reaches the caller, and how."""

import numpy as np
import pysif
import pytest
from conftest import requires_hdf5

BOX, N_GRID, N = 200.0, 32, 40_000
K_F = 2 * np.pi / BOX


@pytest.fixture(scope="module")
def points():
    return np.random.default_rng(5).random((3, N)) * BOX


def assigned(points, scheme="tsc", weights=None, interlace=True):
    grid = pysif.Grid(N_GRID, BOX)
    grid.assign(pysif.field_from_numpy(*points, weights=weights), scheme,
                interlace=interlace)
    return grid


def test_against_numpy():
    delta = np.random.default_rng(1).normal(size=(N_GRID,) * 3).astype(pysif.real)
    grid = pysif.grid_from_numpy(delta, BOX, content="density-contrast",
                                 assignment="cic")
    edges = np.array([1, 2.5, 6, 11]) * K_F
    ps = pysif.measure.power_spectrum(grid, edges, z=0.5, units="h",
                                      deconvolution="none")

    m = np.fft.fftfreq(N_GRID, 1 / N_GRID)
    k = K_F * np.sqrt(m[:, None, None]**2 + m[:, None]**2 + m**2)
    p = np.abs(np.fft.fftn(delta))**2 * BOX**3 / N_GRID**6
    bins = [(k > lo * (1 - 1e-6)) & (k < hi * (1 - 1e-6))
            for lo, hi in zip(edges[:-1], edges[1:])]
    bins[-1] |= np.isclose(k, edges[-1], rtol=1e-6)
    assert ps.n_modes.tolist() == [b.sum() for b in bins]
    assert np.allclose(ps.k, [k[b].mean() for b in bins], rtol=1e-5)
    assert np.allclose(ps.pk, [p[b].mean() for b in bins], rtol=1e-5)
    assert (ps.z, ps.units, ps.kind, ps.backend) == (0.5, "h", "measured", "sif")
    assert ps.species is None and ps.params == {} and ps.shot_noise is None


def test_result_is_a_power_spectrum(points):
    grid = assigned(points)
    assert grid.shot_noise == pytest.approx(BOX**3 / N)
    ps = pysif.measure.power_spectrum(grid, z=0, units="physical")
    k, pk = ps
    assert k.shape == pk.shape == ps.n_modes.shape == ps.shot_noise.shape
    assert ps.n_k == N_GRID // 2 - 1 and np.all(np.diff(k) > 0)
    assert ps.n_modes.dtype == np.uint64
    for array in (ps.n_modes, ps.shot_noise):
        assert not array.flags.writeable
    # What is measured is the noise, all of it: nothing was subtracted.
    assert np.average(pk / ps.shot_noise, weights=ps.n_modes) == \
        pytest.approx(1, abs=0.05)


def test_views_outlive_the_spectrum(points):
    ps = pysif.measure.power_spectrum(assigned(points), z=0, units="h")
    modes, noise = ps.n_modes, ps.shot_noise
    want = modes.copy(), noise.copy()
    del ps
    assert np.array_equal(modes, want[0]) and np.array_equal(noise, want[1])


def test_shot_noise_of_weights_and_of_arrays(points):
    w = np.random.default_rng(2).random(N) + 0.5
    grid = assigned(points, weights=w)
    want = BOX**3 * (w**2).sum() / w.sum()**2
    assert grid.shot_noise == pytest.approx(want, rel=1e-5)

    # An array knows its shot noise when it is told.
    args = dict(content=grid.content, assignment="tsc", interlaced=True)
    bare = pysif.grid_from_numpy(grid.to_numpy(), BOX, **args)
    told = pysif.grid_from_numpy(grid.to_numpy(), BOX, **args,
                                 shot_noise=grid.shot_noise)
    assert pysif.Grid(8, BOX).shot_noise is None and bare.shot_noise is None
    a, b, c = (pysif.measure.power_spectrum(g, z=0, units="h")
               for g in (grid, told, bare))
    assert np.array_equal(a.pk, b.pk) and np.array_equal(a.pk, c.pk)
    assert np.allclose(a.shot_noise, b.shot_noise) and c.shot_noise is None
    for bad in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="shot_noise"):
            pysif.grid_from_numpy(grid.to_numpy(), BOX, **args, shot_noise=bad)
    with pytest.raises(TypeError):
        pysif.grid_from_numpy(grid.to_numpy(), BOX, **args, shot_noise="x")


@pytest.mark.parametrize("fmt", [
    "ascii", pytest.param("hdf5", marks=requires_hdf5)])
def test_files(points, tmp_path, fmt):
    ps = pysif.measure.power_spectrum(assigned(points), z=0.25, units="h")
    path = tmp_path / "pk"
    getattr(pysif.io, f"write_power_spectrum_{fmt}")(path, ps)
    back = getattr(pysif.io, f"read_power_spectrum_{fmt}")(path)
    for name in ("k", "pk", "n_modes", "shot_noise"):
        assert np.array_equal(getattr(back, name), getattr(ps, name)), name
    assert (back.z, back.units, back.kind, back.backend, back.backend_version) \
        == (0.25, "h", "measured", "sif", ps.backend_version)
    if fmt == "ascii":
        assert np.loadtxt(path).shape == (ps.n_k, 4)


def test_units(points):
    ps = pysif.measure.power_spectrum(assigned(points), z=0, units="h")
    phys = pysif.power.to_physical(ps, cosmology={"h": 0.5})
    assert np.array_equal(phys.n_modes, ps.n_modes)
    assert np.allclose(phys.shot_noise, ps.shot_noise * 8)
    assert np.allclose(phys.pk, ps.pk * 8)


def test_a_computed_spectrum_has_neither():
    k = np.logspace(-2, 0, 10)
    ps = pysif.power_spectrum_from_numpy(k, 1 / k, z=0, units="h")
    assert ps.n_modes is None and ps.shot_noise is None


def test_aliasing_warning(points, caplog):
    grid = assigned(points, "cic", interlace=False)
    pysif.measure.power_spectrum(grid, z=0, units="h")
    assert caplog.text.count("aliased power") == 1
    caplog.clear()
    pysif.measure.power_spectrum(grid, z=0, units="h", deconvolution="none")
    pysif.measure.power_spectrum(assigned(points), z=0, units="h")
    assert not caplog.records


def test_refusals(points):
    grid = assigned(points)
    measure = pysif.measure.power_spectrum
    with pytest.raises(TypeError, match="z and units"):
        measure(grid)
    with pytest.raises(TypeError, match="z and units"):
        measure(grid, z=0)
    with pytest.raises(TypeError):
        measure(grid.to_numpy(), z=0, units="h")
    for kwargs, match in [
            ({"units": "Mpc"}, "'h' or 'physical'"),
            ({"z": -2}, "z: -2"),
            ({"deconvolution": "aliasing"}, "'full' or 'none'"),
            ({"k_edges": [0.1, 0.2]}, "at least 3"),
            ({"k_edges": [0.1, 0.3, 0.2]}, "increasing"),
            ({"k_edges": [0.1, 0.2, 5.0]}, "Nyquist"),
            ({"k_edges": [0.0, 0.01, 0.3]}, "bin 0: no modes")]:
        with pytest.raises(ValueError, match=match):
            measure(grid, **{"z": 0, "units": "h", **kwargs})
    with pytest.raises(ValueError, match="nothing assigned"):
        measure(pysif.Grid(16, BOX), z=0, units="h")
