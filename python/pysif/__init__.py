# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""sif: cosmic void finding and analysis.

Data structures live in the package root; operations are in the
submodules io, finders, measure and model, and power spectra from
Boltzmann codes in pysif.power.

pysif.real is the NumPy scalar type matching the library's precision.
pysif.HAS_HDF5 and pysif.HAS_FITS say which file formats it was built with.
"""

# Everything is compiled into _pysif, which also registers the submodules
# (pysif.io, pysif.finders, ...) in sys.modules as it loads. This file only
# makes that the package's public face. It is a package rather than a lone
# extension module so the wheel has somewhere to put other files -- the
# command-line programs among them.
from ._pysif import *  # noqa: F401,F403
from . import _pysif
from . import _log
from . import power

# What sif logs goes to the logging module from here on, under pysif.<tag>.
_pysif._log_install(_log.emit, _log.c_level)
_log.follow_levels(_pysif._log_sync)

# Names with underscores are not part of the import * above.
__version__ = _pysif.__version__

# The functions defined at the root report _pysif as their module, which
# autodoc reads as "imported from elsewhere" and leaves out of the pysif page.
# They are pysif's, so they say so. The types need nothing: their names are
# spelled "pysif.Field" and so on in C.
for _obj in vars(_pysif).values():
    if getattr(_obj, "__module__", None) == _pysif.__name__:
        _obj.__module__ = __name__
del _obj
