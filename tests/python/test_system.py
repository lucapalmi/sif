# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""The system state: everything starts on first use, system_finalise()
releases it for the next use to start again, and the settings refuse what the
config file cannot hold."""

import logging
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pysif
import pytest

# conftest.py has used the library by now, so a first use has to be in a
# process of its own. pysif before numpy: see conftest.py.
FIRST_USE = textwrap.dedent("""
    import pysif
    import numpy as np

    rng = np.random.default_rng(1)
    tracers = pysif.field_from_numpy(
        *(rng.random((3, 5000)) * 100.0).astype(pysif.real))
    radii = np.array([20.0, 15.0], dtype=pysif.real)

    for round in range(2):
        grid = pysif.Grid(n_cells=16, box_length=100.0)
        grid.assign_cic(field=tracers)
        grid.to_density_contrast()
        pysif.finders.spherical(grid, radii, -0.2)
        pysif.measure.delta_distribution_grid(grid, radii, 10, -1.0, 1.0)
        pysif.set_setting("fft_tuning_max_gib", "3")
        print(round, pysif.get_setting("fft_tuning_max_gib"))
        pysif.system_finalise()
        print(round, pysif.get_setting("fft_tuning_max_gib"))
""")


def test_first_use(tmp_path):
    env = {**os.environ, "SIF_HOME": str(tmp_path)}
    out = subprocess.run([sys.executable, "-c", FIRST_USE], env=env,
                         capture_output=True, text=True, check=True).stdout
    # The library logs to stdout at info level, "[INFO] tag: ..."; keep only
    # what the script printed.
    lines = [line for line in out.splitlines() if not line.startswith("[")]
    assert lines == ["0 3", "0 16", "1 3", "1 16"]


@pytest.mark.parametrize("key, value, match", [
    ("a=b", "x", "not a setting"),
    ("fft_tuning_max_gb", "2", "not a setting"),
    ("fft_tuning_max_gib", "x\ny", "config file cannot hold"),
    ("fft_tuning_max_gib", "lots", "expected a number"),
    ("pk_cache_enabled", "maybe", "expected 1/0"),
])
def test_set_setting_refuses(key, value, match):
    with pytest.raises(ValueError, match=match):
        pysif.set_setting(key, value)


@pytest.mark.parametrize("key, match", [
    ("thread", r"did you mean threads\?"),
    ("fft-tuning-max-gib", r"did you mean fft_tuning_max_gib\?"),
    ("grid_cache_enabled", r"no longer a setting \(the grid cache"),
])
def test_unknown_key_suggests(key, match):
    with pytest.raises(ValueError, match=match):
        pysif.set_setting(key, 1)


def test_set_setting_is_for_this_process():
    key = "cache_max_age_days"
    unset = pysif.get_setting(key)
    pysif.set_setting(key, 3)
    assert pysif.get_setting(key) == "3"
    pysif.set_setting(key, None)
    assert pysif.get_setting(key) == unset
    with pytest.raises(ValueError, match="persist=False"):
        pysif.set_setting(key, None, persist=True)


def test_persist_writes_the_file_now():
    key = "cache_max_age_days"
    saved = pysif.get_setting(key)
    config = os.path.join(os.environ["SIF_HOME"], "config")
    try:
        pysif.set_setting(key, 12, persist=True)
        with open(config) as f:
            assert f"{key} = 12" in f.read().splitlines()
    finally:
        pysif.set_setting(key, saved, persist=True)


def test_reload_settings_reads_the_environment_again(monkeypatch):
    key, var = "cache_max_age_days", "SIF_CACHE_MAX_AGE_DAYS"
    before = pysif.get_setting(key)
    monkeypatch.setenv(var, "77")
    assert pysif.get_setting(key) == before  # read once, at first use
    try:
        pysif.reload_settings()
        assert pysif.get_setting(key) == "77"
        pysif.set_setting(key, 5)
        pysif.reload_settings()
        assert pysif.get_setting(key) == "5"  # this process's value stays
    finally:
        pysif.set_setting(key, None)
        monkeypatch.delenv(var)
        pysif.reload_settings()
    assert pysif.get_setting(key) == before


def test_get_setting_stores_nothing():
    assert pysif.get_setting("not_a_setting") is None
    assert pysif.get_setting("not_a_setting", "x") == "x"


def test_threads_is_for_this_process():
    unset = pysif.get_setting("threads")
    assert int(unset) >= 1  # the count in force, not a stand-in
    pysif.set_setting("threads", 2)
    try:
        assert pysif.get_setting("threads") == "2"
        with pytest.raises(ValueError, match="each process"):
            pysif.set_setting("threads", 2, persist=True)
        with pytest.raises(ValueError, match="expected a number from 1"):
            pysif.set_setting("threads", 0)
    finally:
        pysif.set_setting("threads", None)
    assert pysif.get_setting("threads") == unset


def test_log_level_is_pythons():
    with pytest.raises(ValueError, match=r'logging\.getLogger\("pysif"\)'):
        pysif.set_setting("log_level", "debug")
    logger = logging.getLogger("pysif")
    saved = logger.level
    try:
        logger.setLevel(logging.ERROR)
        assert pysif.get_setting("log_level") == "error"
        logger.setLevel(logging.DEBUG)
        assert pysif.get_setting("log_level") == "debug"
    finally:
        logger.setLevel(saved)


def test_no_init():
    assert not any(hasattr(pysif, name)
                   for name in ("system_init", "init", "finalise"))


def test_version():
    cmake = Path(__file__).resolve().parents[2] / "CMakeLists.txt"
    text = cmake.read_text()
    version = re.search(r"project\(sif VERSION ([0-9.]+)", text)[1]
    suffix = re.search(r'set\(SIF_VERSION_SUFFIX "(.*)"\)', text)[1]
    assert pysif.__version__ == version + suffix


def test_build_flags():
    """The flags against what the readers themselves do."""
    data = Path(__file__).resolve().parents[1] / "data"

    def works(read, path, **kwargs):
        try:
            read(str(path), **kwargs)
        except RuntimeError:
            return False
        return True

    assert pysif.HAS_HDF5 is works(
        pysif.io.gadget_header,
        data / "gadget" / "hdf5_legacy" / "snap_005.hdf5")
    assert pysif.HAS_FITS is works(
        pysif.io.read_fits, data / "fits" / "catalogue.fits",
        x="RA", y="DEC", z="Z")
