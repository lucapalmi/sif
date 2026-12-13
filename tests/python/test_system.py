# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""The system state: what used to need pysif.system_init() starts on first
use, system_finalise() releases it for the next use to start again, and the
settings refuse what the config file cannot hold."""

import os
import subprocess
import sys
import textwrap

import pysif
import pytest

# conftest.py initialises the session, so a process that never does has to be
# a separate one. pysif before numpy: see conftest.py.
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
        pysif.measure.delta_moments_grid(grid, radii, 2)
        pysif.set_setting("fft_tuning_max_gib", "3", persist=False)
        print(round, pysif.get_setting("fft_tuning_max_gib"))
        pysif.system_finalise()
        print(round, pysif.get_setting("fft_tuning_max_gib"))
""")


def test_first_use_without_system_init(tmp_path):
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


def test_setting_override_is_for_this_process():
    saved = pysif.get_setting("fft_tuning_max_gib")
    pysif.set_setting("fft_tuning_max_gib", "3", persist=False)
    assert pysif.get_setting("fft_tuning_max_gib") == "3"
    pysif.set_setting("fft_tuning_max_gib", None, persist=False)
    assert pysif.get_setting("fft_tuning_max_gib") == saved
    with pytest.raises(ValueError, match="persist=False"):
        pysif.set_setting("fft_tuning_max_gib", None)


def test_get_setting_stores_nothing():
    assert pysif.get_setting("not_a_setting") is None
    assert pysif.get_setting("not_a_setting", "x") == "x"


def test_deprecated_names_warn():
    with pytest.warns(FutureWarning, match=r"pysif\.system_init\(\)"):
        pysif.init(skip_tuning=True)  # already up: a no-op
