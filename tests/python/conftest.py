# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""Shared setup for the pysif tests.

These test the bindings -- argument handling, the numpy views, what reaches
Python and how -- against an installed pysif. The library itself is tested in
C, by ctest; nothing here re-checks what those tests already do.
"""

import atexit
import os
import shutil
import tempfile
from pathlib import Path

import pysif
import pytest

GADGET = Path(__file__).resolve().parent.parent / "data" / "gadget"
FITS = Path(__file__).resolve().parent.parent / "data" / "fits"

# A SIF_HOME of the session's own, so the tests never read or write the
# developer's settings, wisdom or caches. Inherited by the subprocesses
# some tests start.
os.environ["SIF_HOME"] = tempfile.mkdtemp(prefix="pysif-test-home-")
atexit.register(shutil.rmtree, os.environ["SIF_HOME"], ignore_errors=True)

# Estimated FFTW plans: tuning costs more than the tests' small grids save.
# For this process only, so the session's settings file stays as it was.
#
# The library's log reaches the logging module, which pytest captures and
# shows with a failing test, so nothing needs silencing here. pytest's
# --log-level (TRACE is 5) shows more of it.
pysif.set_setting("fft_tuning_max_gib", 0)

def pytest_unconfigure(config):
    pysif.system_finalise()


HAS_HDF5, HAS_FITS = pysif.HAS_HDF5, pysif.HAS_FITS
requires_hdf5 = pytest.mark.skipif(not HAS_HDF5, reason="pysif built without HDF5")
requires_fits = pytest.mark.skipif(not HAS_FITS, reason="pysif built without cfitsio")
