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
COSMOLOGY = {"h": 0.6736, "Omega_b": 0.0493, "omega_cdm": 0.12, "N_eff": 3,
             "A_s": 2.1e-9, "T_cmb": 2.7255, "Y_He": "bbn"}


def make(z=0.0, units="h"):
    pk = PK if np.ndim(z) == 0 else np.vstack([PK / (1 + zi) for zi in z])
    return pysif.power_spectrum_from_numpy(
        K, pk, z=z, units=units, kind="matter_linear", species="cb",
        backend="camb", backend_version="1.5.8", cosmology=COSMOLOGY)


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
    assert list(ps.params.items()) == list(COSMOLOGY.items())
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
    ({"cosmology": {"omega_b": 0.02}}, "without h"),
    ({"cosmology": {"h": [0.7]}}, "cosmology: h: "),
    ({"cosmology": {"h": True}}, "expected a number"),
    ({"cosmology": {"n_massive": 1}}, "n_massive: unknown parameter"),
    ({"cosmology": 0.3}, "expected a dict"),
    ({"params": {"h": 0.7}}, "params"),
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


def test_params_are_a_cosmology():
    """What a spectrum says of its cosmology goes wherever one is asked for."""
    params = make().params
    omega_m = 0.0493 + 0.12 / 0.6736**2
    assert pysif.model.comoving_distance(1.0, params) == \
        pysif.model.comoving_distance(1.0, {"Omega_m": omega_m})
    again = pysif.power_spectrum_from_numpy(K, PK, z=0, units="h", cosmology=params)
    assert again.params == params
    params["h"] = 1.0  # a copy
    assert make().params["h"] == 0.6736


def test_a_cosmology_can_be_partial():
    ps = pysif.power_spectrum_from_numpy(K, PK, z=0, units="h",
                                         cosmology={"h": 0.7, "Omega_m": None})
    assert ps.params == {"h": 0.7}
    assert np.allclose(pysif.power.to_physical(ps).k, K * 0.7)


def test_ascii_cosmology(tmp_path, caplog):
    path = tmp_path / "camb.dat"
    np.savetxt(path, np.column_stack([K, PK]))
    ps = io.read_power_spectrum_ascii(path, "k pk", units="h", z=0, cosmology=COSMOLOGY)
    assert ps.params == COSMOLOGY
    # a file with its own keeps it, and says so when the two differ
    path = tmp_path / "sif.txt"
    io.write_power_spectrum_ascii(path, ps)
    assert io.read_power_spectrum_ascii(path, cosmology=COSMOLOGY).params == COSMOLOGY
    assert not caplog.records
    other = io.read_power_spectrum_ascii(path, cosmology={"h": 0.7})
    assert other.params == COSMOLOGY
    assert "h: 0.7, but the power spectrum has 0.6736" in caplog.text
    with pytest.raises(ValueError, match="did you mean"):
        io.read_power_spectrum_ascii(path, cosmology={"Omega_M": 0.3})


def test_other_names_in_a_file(tmp_path):
    """Parameters a program wrote are kept, and no cosmology."""
    path = tmp_path / "pk.txt"
    ps = pysif.power_spectrum_from_numpy(K, PK, z=0, units="h",
                                         cosmology={"alpha_s": 0.0})
    io.write_power_spectrum_ascii(path, ps)
    text = path.read_text()
    assert "alpha_s" in text
    path.write_text(text.replace("alpha_s", "my_note"))
    ps = io.read_power_spectrum_ascii(path)
    assert ps.params == {"my_note": 0.0}
    assert pysif.power.to_physical(ps, cosmology={"h": 0.5}).params == {
        "my_note": 0.0, "h": 0.5}
