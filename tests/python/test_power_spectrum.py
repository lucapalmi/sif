# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""PowerSpectrum from Python: built from arrays, read and written in both
formats, and unpacked straight into the model functions."""

import numpy as np
import pytest

import pysif
import pysif.io as io
from conftest import requires_hdf5

K = np.logspace(-3, 1, 60)
PK = 2e4 * K / (1 + (K / 0.02) ** 2) ** 1.4
PARAMS = {"h": 0.6736, "frac_omega_b": 0.0493, "n_eff": 3.0, "n_massive": 1,
          "y_he": "bbn"}


def make(z=0.0, units="h"):
    pk = PK if np.ndim(z) == 0 else np.vstack([PK / (1 + zi) for zi in z])
    return pysif.power_spectrum_from_numpy(
        K, pk, z=z, units=units, kind="matter_linear", species="cb",
        backend="camb", backend_version="1.5.8", params=PARAMS)


def same(a, b):
    return (np.array_equal(a.k, b.k) and np.array_equal(a.pk, b.pk)
            and np.array_equal(a.z, b.z) and a.units == b.units
            and (a.kind, a.species, a.backend, a.backend_version)
            == (b.kind, b.species, b.backend, b.backend_version)
            and list(a.params.items()) == list(b.params.items()))


def test_one_redshift_reads_as_one():
    ps = make()
    k, pk = ps
    assert k.shape == pk.shape == (60,)
    assert ps.z == 0.0 and isinstance(ps.z, float)
    assert ps.n_z == 1 and ps.units == "h" and ps.kind == "matter_linear"
    assert list(ps.params) == list(PARAMS)
    assert not pk.flags.writeable
    # Straight into the model functions.
    assert pysif.model.sigma(*ps, 8.0) > 0
    # The rest of the pair the stubs promise; not a tuple for all that.
    assert len(ps) == 2 and len(ps[:]) == 2
    assert np.array_equal(ps[0], k) and np.array_equal(ps[-1], pk)
    with pytest.raises(IndexError):
        ps[2]
    assert not isinstance(ps, tuple)


def test_several_redshifts():
    ps = make(z=[0.0, 1.0, 2.0], units="physical")
    assert ps.pk.shape == (3, 60) and ps.z.tolist() == [0.0, 1.0, 2.0]
    assert ps.units == "physical"


@pytest.mark.parametrize("z", [0.5, [0.0, 1.0]])
def test_ascii_round_trip(tmp_path, z):
    ps = make(z)
    io.write_power_spectrum_ascii(tmp_path / "pk.txt", ps)
    assert same(io.read_power_spectrum_ascii(tmp_path / "pk.txt"), ps)


@requires_hdf5
@pytest.mark.parametrize("z", [0.5, [0.0, 1.0]])
def test_hdf5_round_trip_next_to_a_catalogue(tmp_path, z):
    path = tmp_path / "voids.h5"
    cat = pysif.catalogue_from_numpy([1.0], [2.0], [3.0], [4.0])
    io.write_catalogue_hdf5(path, cat)
    ps = make(z)
    io.write_power_spectrum_hdf5(path, ps)
    assert same(io.read_power_spectrum_hdf5(path), ps)
    assert io.read_catalogue_hdf5(path).n_voids == 1


def test_foreign_table(tmp_path):
    path = tmp_path / "camb.dat"
    np.savetxt(path, np.column_stack([np.arange(60), K, PK, PK / 2]),
               header="i k/h P(z=0) P(z=1)\nunits = Mpc/h")
    ps = io.read_power_spectrum_ascii(path, "* k pk pk", units="h", z=[0, 1])
    assert np.allclose(ps.pk[1], PK / 2) and ps.params == {} and ps.kind is None

    with pytest.raises(ValueError, match="units and z are required"):
        io.read_power_spectrum_ascii(path, "* k pk pk")
    with pytest.raises(ValueError, match="no sif header"):
        io.read_power_spectrum_ascii(path)
    with pytest.raises(ValueError, match="one z per pk"):
        io.read_power_spectrum_ascii(path, "* k pk", units="h", z=[0, 1])


@pytest.mark.parametrize("kwargs, match", [
    ({"params": {"Omega_b": 0.05}}, r"frac_omega_\*"),
    ({"params": {"h": [0.7]}}, "expected int, float or str"),
    ({"units": "Mpc"}, "'h' or 'physical'"),
    ({"z": [0.0, 1.0]}, r"expected shape \(2, 60\)"),
])
def test_refusals(kwargs, match):
    args = {"z": 0.0, "units": "h", **kwargs}
    with pytest.raises((ValueError, TypeError), match=match):
        pysif.power_spectrum_from_numpy(K, PK, **args)


def test_not_built_directly():
    with pytest.raises(TypeError, match="power_spectrum_from_numpy"):
        pysif.PowerSpectrum()
