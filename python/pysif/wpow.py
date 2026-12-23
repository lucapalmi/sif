# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""Power spectra from Boltzmann codes and emulators, as PowerSpectrum objects.

The backends are optional: each is imported when a function first needs it
(``pip install pysif[camb]``; CosmoBolognaLib from its repository).
"""

# How a call becomes a spectrum:
#
#   matter_linear()         the user's names, the model's fixed values filled in
#        |
#   _resolve()       one dict of sif's parameter names (the PowerSpectrum's
#        |           params, in the order they are stored), checked
#   _compute()       the cache, keyed on everything that changes the numbers
#        |
#   <backend>.matter_linear()   sif's names translated to the backend's
#
# A model fixes values rather than defaulting them, and the fixed values are
# stored like the given ones, so an "lcdm" spectrum and a flat "klcdm" one are
# the same spectrum: same params, same cache entry.

import hashlib
import itertools
import json
import logging
import math
import os
import time
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike

from . import _pysif

if TYPE_CHECKING:
    from . import PowerSpectrum

__all__ = ["matter_linear", "rescale", "to_h_units", "to_physical"]

_log = logging.getLogger("pysif.wpow")

# Bumped whenever the translation to a backend changes the numbers it
# returns, so a fix is never hidden behind entries cached before it.
_WRAPPER_VERSION = 1

# The values the models fix, in sif's names: a model's free parameters are the
# ones missing here. The curvature is fixed the same in both unit systems.
_LCDM = {"omega_k": 0.0, "w0": -1.0, "wa": 0.0, "de_model": "fluid",
         "t_cmb": 2.7255, "n_eff": 3.044, "y_he": "bbn", "alpha_s": 0.0,
         "k_pivot": 0.05}
_MODELS = {
    "lcdm": _LCDM,
    "klcdm": {n: v for n, v in _LCDM.items() if n != "omega_k"},
    "w0wacdm": {**{n: v for n, v in _LCDM.items() if n not in ("w0", "wa")},
                "de_model": "ppf"},
    "kw0wacdm": {**{n: v for n, v in _LCDM.items()
                    if n not in ("omega_k", "w0", "wa")}, "de_model": "ppf"},
}

# Order of the stored parameters.
_ORDER = ("h", "omega_b", "omega_cdm", "omega_k", "n_s", "alpha_s", "k_pivot",
          "a_s", "sigma8", "sigma12", "w0", "wa", "de_model", "t_cmb",
          "n_eff", "y_he", "m_nu", "nu_hierarchy")

_DENSITY_NAMES = ("Omega_b", "Omega_cdm", "Omega_k", "omega_b", "omega_cdm", "omega_k")
_HIERARCHIES = ("degenerate", "normal", "inverted")
_SPECIES = ("cb", "m")
_RESCALE_METHODS = ("no-radiation", "radiation")


# --- checks ---------------------------------------------------------------

def _number(fn, name, value, *, low=None, low_open=False):
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    if (isinstance(value, bool) or
            not isinstance(value, (int, float, np.integer, np.floating))):
        raise TypeError(f"{fn}: {name}: {value!r} (expected a number)")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{fn}: {name}: {value} (expected a finite number)")
    if low is not None and (value <= low if low_open else value < low):
        raise ValueError(
            f"{fn}: {name}: {value:g} (expected {'>' if low_open else '>='} {low:g})")
    return value


def _one_of(choices):
    names = [repr(c) for c in choices]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


def _choice(fn, name, value, choices):
    if value not in choices:
        raise ValueError(f"{fn}: {name}: {value!r} (expected {_one_of(choices)})")
    return value


def _k_array(fn, k):
    k = np.asarray(k, dtype=np.float64)
    # The common case in one pass: ascending (which NaN fails) from > 0 to
    # finite. The checks below only find what to report.
    if (k.ndim == 1 and k.size >= 2 and k[0] > 0 and math.isfinite(k[-1])
            and (k[1:] > k[:-1]).all()):
        return k
    if k.ndim != 1 or k.size < 2:
        raise ValueError(f"{fn}: k: shape {k.shape} (expected 1-D, at least 2 values)")
    bad = np.flatnonzero(~np.isfinite(k) | (k <= 0))
    if bad.size:
        i = bad[0]
        raise ValueError(f"{fn}: k[{i}]: {k[i]:g} (expected finite > 0)")
    bad = np.flatnonzero(np.diff(k) <= 0)
    if bad.size:
        i = bad[0] + 1
        raise ValueError(f"{fn}: k[{i}]: {k[i]:g} after {k[i - 1]:g} (expected ascending)")
    return k


def _z_array(fn, z):
    if type(z) is float or type(z) is int:  # the common case, quickly
        zf = float(z)
        if math.isfinite(zf) and zf > -1:
            return np.array([zf]), True
    scalar = np.ndim(z) == 0
    za = np.atleast_1d(np.asarray(z, dtype=np.float64))
    if za.ndim != 1 or za.size == 0:
        raise ValueError(f"{fn}: z: shape {np.shape(z)} (expected a number or a 1-D array)")
    bad = np.flatnonzero(~np.isfinite(za) | (za <= -1))
    if bad.size:
        i = bad[0]
        where = "z" if scalar else f"z[{i}]"
        raise ValueError(f"{fn}: {where}: {za[i]:g} (expected finite > -1)")
    return za, scalar


# --- parameters -----------------------------------------------------------

def _resolve(fn, given, fixed):
    """sif's parameters from the user's: (params, units, species).

    given holds the user's names, None for not given; fixed, the model's
    values in sif's names."""
    # The system, from the density names: Omega_* (h units) or omega_*
    # (physical). Never both.
    dens = {n: given[n] for n in _DENSITY_NAMES if given.get(n) is not None}
    upper = sorted(n for n in dens if n[0] == "O")
    lower = sorted(n for n in dens if n[0] == "o")
    if upper and lower:
        raise ValueError(f"{fn}: {upper[0]} with {lower[0]} mixes the two systems. "
                         "Give every density as Omega_* (h units) or as omega_* (physical)")
    physical = bool(lower)
    units = "physical" if physical else "h"
    prefix, sym = ("phys_", "omega") if physical else ("frac_", "Omega")

    p = dict(fixed)
    p["h"] = _number(fn, "h", given["h"], low=0, low_open=True)
    for d in ("b", "cdm", "k"):
        if f"omega_{d}" in p:  # fixed by the model
            continue
        name = f"{sym}_{d}"
        if name not in dens:
            raise TypeError(f"{fn}: missing {name}")
        p[f"omega_{d}"] = _number(fn, name, dens[name], low=None if d == "k" else 0)
    p["n_s"] = _number(fn, "n_s", given["n_s"])

    # The normalisation: A_s, or the sigma of the system.
    sigma, other = ("sigma12", "sigma8") if physical else ("sigma8", "sigma12")
    if given.get(other) is not None:
        raise ValueError(
            f"{fn}: {other} with {'omega_*' if physical else 'Omega_*'} densities. "
            f"Give {sigma} or A_s")
    if given.get("A_s") is not None:
        p["a_s"] = _number(fn, "A_s", given["A_s"], low=0, low_open=True)
        if given.get(sigma) is not None:
            _log.warning("%s: A_s and %s both given, %s ignored. Pass only one",
                         fn, sigma, sigma)
    elif given.get(sigma) is not None:
        p[sigma] = _number(fn, sigma, given[sigma], low=0, low_open=True)
    else:
        raise TypeError(f"{fn}: missing A_s or {sigma}")

    for name in ("w0", "wa"):
        if name not in p:
            p[name] = _number(fn, name, given[name])

    # Neutrinos: massless unless m_nu > 0, which then needs the rest.
    p["m_nu"] = _number(fn, "m_nu", given["m_nu"], low=0)
    species = given.get("species")
    if p["m_nu"] > 0:
        missing = [n for n in ("nu_hierarchy", "species") if given.get(n) is None]
        if missing:
            raise TypeError(f"{fn}: m_nu > 0: missing {' and '.join(missing)}")
        p["nu_hierarchy"] = _choice(fn, "nu_hierarchy", given["nu_hierarchy"], _HIERARCHIES)
    if species is None:
        species = "m"  # massless neutrinos: cb and m are the same
    species = _choice(fn, "species", species, _SPECIES)

    # Stored under sif's names, densities with their system's prefix.
    params = {}
    for key in _ORDER:
        if key in p:
            params[prefix + key if key.startswith("omega_") else key] = p[key]
    return params, units, species


# --- growth ---------------------------------------------------------------

def _expansion(a, omega, w0, wa):
    """E(a)^2 and its derivative in ln a, from today's density parameters."""
    w = w0 + wa * (1 - a)
    de = omega["de"] * a ** (-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))
    r, m, k = omega["r"] * a**-4, omega["m"] * a**-3, omega["k"] * a**-2
    return r + m + k + de, -4 * r - 3 * m - 2 * k - 3 * (1 + w) * de


def _growth_rhs(omega, w0, wa):
    """The linear growth equation in N = ln a, for y = (D, D')."""
    def rhs(n, y):
        a = np.exp(n)
        e2, de2 = _expansion(a, omega, w0, wa)
        return [y[1], -(2 + de2 / (2 * e2)) * y[1] + 1.5 * omega["m"] * a**-3 / e2 * y[0]]
    return rhs


def _growth(a, f0, omega, w0, wa):
    """D(a) / D(1) at a >= 1 (or any a), from the growth rate today.

    The linear growth equation in N = ln a,
        D'' + (2 + dln E/dN) D' = 3/2 Omega_m(a) D,
    started at a = 1 from D = 1, D' = f0: the backend's f0 carries the whole
    past (radiation, neutrinos), so the equation only has to run forward,
    where matter, curvature and dark energy are all there is. omega holds
    today's density parameters: m (clustering), r, k, de.
    """
    from scipy.integrate import solve_ivp

    rhs = _growth_rhs(omega, w0, wa)
    n = np.log(np.asarray(a, dtype=np.float64))
    order = np.argsort(n)
    out = np.empty(n.size)
    for sign, idx in ((1, order[n[order] > 0]), (-1, order[n[order] < 0][::-1])):
        if idx.size:
            sol = solve_ivp(rhs, (0.0, n[idx[-1]]), [1.0, f0], t_eval=n[idx],
                            rtol=1e-10, atol=1e-12)
            if not sol.success:
                raise RuntimeError(f"growth factor: {sol.message}")
            out[idx] = sol.y[0]
    out[n == 0] = 1.0
    return out


def _growing_mode(fn, a, omega, w0, wa):
    """D(a), arbitrary normalisation, of the mode that grows from early times.

    Needs no backend, unlike _growth(). It starts from D = a + 2/3 a_eq, the
    growing mode of matter and radiation (D = a without radiation), long
    before the first a. Any decaying mode left in the start dies on the way.
    """
    from scipy.integrate import solve_ivp

    if w0 + wa >= 0:  # dark energy would dominate the start
        raise ValueError(f"{fn}: w0 + wa: {w0 + wa:g} (expected < 0)")
    au, inverse = np.unique(a, return_inverse=True)
    start = min(1e-8, 1e-4 * au[0])
    grid = np.geomspace(start, au[-1], 4000)
    e2 = _expansion(grid, omega, w0, wa)[0]
    bad = np.flatnonzero(~(e2 > 0))
    if bad.size:
        i = bad[0]
        raise ValueError(f"{fn}: E(z)^2: {e2[i]:g} at z = {1 / grid[i] - 1:g} "
                         "(expected > 0)")
    n = np.log(au)
    sol = solve_ivp(_growth_rhs(omega, w0, wa), (math.log(start), n[-1]),
                    [start + 2 / 3 * omega["r"] / omega["m"], start], t_eval=n,
                    method="DOP853", rtol=1e-10, atol=1e-10 * start)
    if not sol.success:
        raise RuntimeError(f"{fn}: growth factor: {sol.message}")
    return sol.y[0][inverse]


# --- backends -------------------------------------------------------------

class _Camb:
    name = "camb"
    cached = True

    # The mass splittings CAMB uses for its normal and inverted hierarchies,
    # in eV^2, and so the smallest sum of masses each allows.
    _DM21, _DM31 = 7.54e-5, 2.46e-3
    _MIN_SUM = {"normal": math.sqrt(_DM21) + math.sqrt(_DM31),
                "inverted": math.sqrt(_DM31) + math.sqrt(_DM31 + _DM21)}

    @staticmethod
    def _import():
        try:
            import camb
        except ImportError:
            raise ImportError("wpow: camb not installed. Install it with "
                              "pip install camb") from None
        return camb

    def version(self):
        return self._import().__version__

    def matter_linear(self, fn, k, z, units, species, p):
        """P(k) at the unique, ascending z: (n_z, n_k), float64."""
        camb = self._import()
        from scipy.interpolate import CubicSpline

        h = p["h"]
        hunits = units == "h"

        def phys(name):  # omega h^2
            return p[f"phys_{name}"] if f"phys_{name}" in p else p[f"frac_{name}"] * h * h

        m_nu = p["m_nu"]
        hierarchy = p.get("nu_hierarchy", "degenerate")
        if m_nu > 0 and hierarchy in self._MIN_SUM and m_nu < self._MIN_SUM[hierarchy]:
            low = self._MIN_SUM[hierarchy]
            raise ValueError(f"{fn}: m_nu: {m_nu:g} eV, below the {hierarchy} "
                             f"hierarchy's minimum {low:.4f} eV. Raise m_nu or use "
                             "nu_hierarchy='degenerate'")

        pars = camb.CAMBparams()
        pars.WantCls = False
        pars.set_cosmology(
            H0=100.0 * h, ombh2=phys("omega_b"), omch2=phys("omega_cdm"),
            omk=phys("omega_k") / (h * h), mnu=m_nu,
            num_massive_neutrinos=3 if m_nu > 0 else 0,
            neutrino_hierarchy=hierarchy, nnu=p["n_eff"],
            YHe=None if p["y_he"] == "bbn" else p["y_he"], TCMB=p["t_cmb"])
        pars.set_dark_energy(w=p["w0"], wa=p["wa"], dark_energy_model=p["de_model"])
        pars.InitPower.set_params(As=p.get("a_s", 2e-9), ns=p["n_s"],
                                  nrun=p["alpha_s"], pivot_scalar=p["k_pivot"])

        # z < 0 is z = 0 grown forward; with massive neutrinos the growth
        # depends on k, which that cannot follow.
        # z is ascending: any z < 0 is at the start.
        has_future = z[0] < 0
        future = z < 0 if has_future else None
        if has_future and m_nu > 0:
            raise ValueError(f"{fn}: z: {z[future][0]:g} with m_nu > 0, growth "
                             "scale-dependent. Use z >= 0 or m_nu = 0")

        # The sigma normalisation is at z = 0, and so is the start of the
        # growth: then z = 0 is always computed.
        sigma = "sigma8" if "sigma8" in p else "sigma12" if "sigma12" in p else None
        zs = z[~future] if has_future else z
        if sigma or has_future:
            zs = np.union1d(zs, [0.0])
        # CAMB's kmax is in 1/Mpc, and its table stops near it: with the
        # margin, every k is inside the table, never extrapolated.
        kmax = float(k[-1]) * (h if hunits else 1.0) * 1.2
        pars.set_matter_power(redshifts=zs[::-1].tolist(), kmax=max(kmax, 0.1),
                              nonlinear=False)
        res = camb.get_results(pars)

        var = "delta_nonu" if species == "cb" else "delta_tot"
        kc, zc, pkc = res.get_linear_matter_power_spectrum(
            var1=var, var2=var, hubble_units=hunits, k_hunit=hunits)
        u = "h/Mpc" if hunits else "1/Mpc"
        if k[0] < kc[0]:
            raise ValueError(f"{fn}: k[0]: {k[0]:g} {u}, below CAMB's smallest k "
                             f"{kc[0]:.3g} {u}. Start k from {kc[0]:.3g}")
        if k[-1] > kc[-1]:  # the margin above makes this unreachable
            raise ValueError(f"{fn}: k[-1]: {k[-1]:g} {u}, above CAMB's largest k "
                             f"{kc[-1]:.3g} {u}")

        zc = np.asarray(zc)
        lnk = np.log(kc)
        out = np.empty((len(z), k.size))
        for i, zi in enumerate(z):
            r = int(np.argmin(np.abs(zc - max(zi, 0.0))))
            out[i] = np.exp(CubicSpline(lnk, np.log(pkc[r]))(np.log(k)))

        if has_future:
            # f today, from CAMB's f sigma8 and sigma8, which come in the
            # order of its transfer redshifts.
            tr = res.Params.Transfer
            tz = np.asarray(tr.PK_redshifts[:tr.PK_num_redshifts])
            i0 = int(np.argmin(np.abs(tz)))
            f0 = float(res.get_fsigma8()[i0] / res.get_sigma8()[i0])
            omega = {"m": float(res.get_Omega("cdm") + res.get_Omega("baryon")),
                     "r": float(res.get_Omega("photon") + res.get_Omega("neutrino")),
                     "k": float(res.get_Omega("K")), "de": float(res.get_Omega("de"))}
            d = _growth(1.0 / (1.0 + z[future]), f0, omega, p["w0"], p["wa"])
            out[future] *= (d**2)[:, None]

        if sigma:
            # sigma of the total matter, as sigma8 is quoted.
            R = 8.0 if sigma == "sigma8" else 12.0
            # Its redshifts come in CAMB's order, not the table's: looked
            # up, not indexed.
            _, zs_sigma, sig = res.get_sigmaR(
                R, var1="delta_tot", var2="delta_tot", hubble_units=hunits,
                return_R_z=True)
            sig = np.asarray(sig).reshape(len(zs_sigma), -1)[:, 0]
            s0 = float(sig[int(np.argmin(np.abs(np.asarray(zs_sigma))))])
            out *= (p[sigma] / s0) ** 2
        return out


def _omega_r(t_cmb, n_eff):
    """Physical radiation density, photons and massless neutrinos."""
    return 2.47282e-5 * (t_cmb / 2.7255) ** 4 * (1 + 0.22710731 * n_eff)


class _CblEmulator:
    """CosmoBolognaLib's CAMB emulator ("CAMB_emulated").

    A CBL error aborts the process rather than raising, so everything CBL
    would refuse is refused here first."""

    name = "cbl_emulator"
    cached = False  # faster than reading the cache

    _H_REF = 0.6736  # h of the training cosmology (CBL's Planck18)
    _K_RANGE = (1.5e-4, 75.0)  # the network's modes, 1/Mpc
    # Training ranges, as CBL checks them: Omega at _H_REF.
    _OMEGA_RANGE = {"b": (0.03, 0.07), "cdm": (0.06, 0.7)}
    _Z_MAX = 9999.0
    @staticmethod
    def _import():
        try:
            import CosmoBolognaLib
        except ImportError:
            raise ImportError("wpow: CosmoBolognaLib not installed. Install it "
                              "from its repository") from None
        return CosmoBolognaLib

    _version = None

    def version(self):
        if self._version is None:  # reading the metadata takes ~0.1 ms
            from importlib.metadata import PackageNotFoundError, version
            self._import()
            try:
                self._version = version("CosmoBolognaLib")
            except PackageNotFoundError:
                self._version = "unknown"
        return self._version

    def _check(self, fn, k, z, units, p, dens):
        """Everything CBL would refuse, as a ValueError."""
        be = f"backend='{self.name}'"
        if p["m_nu"] != 0:
            raise ValueError(f"{fn}: m_nu: {p['m_nu']:g} (expected 0 with {be})")

        h = p["h"]
        physical = units == "physical"
        for d, (lo, hi) in self._OMEGA_RANGE.items():
            # CBL's own arithmetic, so the edges agree.
            if not lo <= dens[d] * (h / self._H_REF) ** 2 <= hi:
                scale = self._H_REF**2 / (1.0 if physical else h * h)
                name = f"{'omega' if physical else 'Omega'}_{d}"
                v = dens[d] * (h * h if physical else 1.0)
                raise ValueError(f"{fn}: {name}: {v:g} (expected {lo * scale:.4g} to "
                                 f"{hi * scale:.4g}, the emulator's training range"
                                 f"{'' if physical else f' at h = {h:g}'})")

        u = "1/Mpc" if physical else "h/Mpc"
        scale = 1.0 if physical else 1.0 / h
        kmin, kmax = (x * scale for x in self._K_RANGE)
        if k[0] < kmin * (1 - 1e-9):
            raise ValueError(f"{fn}: k[0]: {k[0]:g} {u} (expected >= {kmin:.4g} {u}, "
                             "the emulator's smallest k)")
        if k[-1] > kmax * (1 + 1e-9):
            raise ValueError(f"{fn}: k[-1]: {k[-1]:g} {u} (expected <= {kmax:.4g} {u}, "
                             "the emulator's largest k)")

        if z[-1] > self._Z_MAX:
            raise ValueError(f"{fn}: z: {z[-1]:g} (expected <= {self._Z_MAX:g} with {be})")

        # The curvature correction needs k^2 - 3K > 0 at every mode,
        # K = -Omega_k (H0/c)^2 in 1/Mpc^2.
        k0 = self._K_RANGE[0]
        ok_min = -k0 * k0 / (3 * (h / 2997.92458) ** 2)
        if dens["k"] <= ok_min:
            name, v, m = ("omega_k", dens["k"] * h * h, ok_min * h * h) if physical \
                else ("Omega_k", dens["k"], ok_min)
            raise ValueError(f"{fn}: {name}: {v:g} (expected > {m:.4g} with {be})")

        # The growth runs from a = 1e-4 to the largest a asked for: E(a)^2
        # must stay positive on the way, as it does when no term is negative.
        if dens["k"] >= 0 and dens["de"] >= 0:
            return
        a = np.geomspace(1e-4, max(1.0, 1.0 / (1.0 + z[0])), 4000)
        w0, wa = p["w0"], p["wa"]
        de = dens["de"] * a ** (-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))
        e2 = (dens["b"] + dens["cdm"]) * a**-3 + dens["r"] * a**-4 + dens["k"] * a**-2 + de
        bad = np.flatnonzero(~(e2 > 0))
        if bad.size:
            i = bad[0]
            raise ValueError(f"{fn}: E(z)^2: {e2[i]:g} at z = {1 / a[i] - 1:g} "
                             "(expected > 0). Change Omega_k, w0 or wa")

    def matter_linear(self, fn, k, z, units, species, p):
        """P(k) at the unique, ascending z: (n_z, n_k), float64."""
        h = p["h"]
        physical = units == "physical"

        def frac(name):  # Omega
            return p[f"phys_{name}"] / (h * h) if physical else p[f"frac_{name}"]

        dens = {"b": frac("omega_b"), "cdm": frac("omega_cdm"), "k": frac("omega_k"),
                "r": _omega_r(p["t_cmb"], p["n_eff"]) / (h * h)}
        dens["de"] = 1.0 - dens["b"] - dens["cdm"] - dens["r"] - dens["k"]
        self._check(fn, k, z, units, p, dens)
        cbl = self._import()

        # CBL's units are h units; the cosmology is set whole, with Omega_DE
        # last, so no parameter keeps a Planck18 value.
        cosmo = cbl.cosmology.kw0waCDM("Planck18")
        for name, v in (("h", h), ("Omega_baryon", dens["b"]), ("Omega_CDM", dens["cdm"]),
                        ("Omega_radiation", dens["r"]), ("Omega_DE", dens["de"]),
                        ("n_spec", p["n_s"]), ("scalar_amp", p.get("a_s", 2.1e-9)),
                        ("scalar_pivot", p["k_pivot"]), ("w0", p["w0"]), ("wa", p["wa"])):
            cosmo.set_parameter(name, float(v))
        pkxi = cbl.cosmology.PkXi(cosmo)

        # Inside the modes, by more than CBL's round-off allowance.
        lo, hi = (x / h for x in self._K_RANGE)
        kh = k / h if physical else k
        lo, hi = lo * (1 + 1e-11), hi * (1 - 1e-11)
        if kh[0] < lo or kh[-1] > hi:
            kh = np.clip(kh, lo, hi)

        def table(kk, zz):  # (n_z, n_k), h units
            rows = pkxi.Pk_matter(kk.tolist(), "CAMB_emulated", False,
                                  [float(x) for x in zz], False, "test", 0)
            return np.fromiter(itertools.chain.from_iterable(rows), np.float64,
                               len(zz) * kk.size).reshape(len(zz), kk.size)

        # z < 0 is z = 0 grown forward; z is ascending.
        if z[0] < 0:
            future = z < 0
            zs = np.union1d(z[~future], [0.0])
            out = table(kh, zs)[np.searchsorted(zs, np.maximum(z, 0.0))]
        else:
            future = None
            out = table(kh, z)

        if future is not None:
            f0 = float(cbl.cosmology.f_ODE(cosmo, 0.0, 1e-8))
            omega = {"m": dens["b"] + dens["cdm"], "r": dens["r"], "k": dens["k"],
                     "de": dens["de"]}
            d = _growth(1.0 / (1.0 + z[future]), f0, omega, p["w0"], p["wa"])
            out[future] *= (d**2)[:, None]

        sigma = "sigma8" if "sigma8" in p else "sigma12" if "sigma12" in p else None
        if sigma:
            # sigma at z = 0, over the emulator's modes.
            kg = np.geomspace(lo * (1 + 1e-9), hi * (1 - 1e-9), 4096)
            x = kg * (8.0 if sigma == "sigma8" else 12.0 * h)  # kR, R in Mpc/h
            w = 3 * (np.sin(x) - x * np.cos(x)) / x**3
            f = kg**3 * table(kg, [0.0])[0] * w * w
            lnk = np.log(kg)
            var = float(np.sum((f[1:] + f[:-1]) * np.diff(lnk))) / (4 * math.pi**2)
            out *= p[sigma] ** 2 / var

        if physical:
            out /= h**3
        return out


_BACKENDS = {"camb": _Camb(), "cbl_emulator": _CblEmulator()}


def _backend(fn, name):
    if name not in _BACKENDS:
        raise ValueError(f"{fn}: backend: {name!r} (expected {_one_of(_BACKENDS)})")
    return _BACKENDS[name]


# --- cache ----------------------------------------------------------------

_cleaned = False


def _flag(value, default):
    v = str(value).strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return default


def _cache_dir():
    """The cache directory, or None when the cache is off."""
    enabled = _pysif.get_setting("pk_cache_enabled")
    if enabled is None or not _flag(enabled, True):  # None: no settings
        return None
    d = _pysif.get_setting("pk_cache_directory")
    if not d:
        return None
    try:
        os.makedirs(d, exist_ok=True)
    except OSError as e:
        _log.warning("pk cache: %s: cannot create (%s), spectra not cached. "
                     "Set pk_cache_directory", d, e.strerror)
        return None
    _clean_once(d)
    return d


def _clean_once(d):
    """Evict old entries at the first use in a process, at most daily."""
    global _cleaned
    if _cleaned:
        return
    _cleaned = True
    stamp = os.path.join(d, ".last_clean")
    try:
        if time.time() - os.stat(stamp).st_mtime < 86400:
            return
    except OSError:
        pass
    try:
        with open(stamp, "a"):
            pass
        os.utime(stamp)
        _pysif.clean(("pk_cache",))
    except (OSError, RuntimeError) as e:
        _log.warning("pk cache: %s: cannot clean (%s)", d, e)


def _cache_key(kind, units, species, backend, version, params, k, z):
    head = json.dumps({"wrapper": _WRAPPER_VERSION, "kind": kind, "units": units,
                       "species": species, "backend": backend, "version": version,
                       "params": list(params.items())}, sort_keys=True)
    h = hashlib.sha256(head.encode())
    h.update(k.tobytes())
    h.update(z.tobytes())
    return h.hexdigest()


def _cache_load(path, shape):
    try:
        with open(path, "rb") as f:
            pk = np.load(f, allow_pickle=False)
    except (OSError, ValueError):
        return None  # missing, or half a file from elsewhere: a miss
    if pk.shape != shape or pk.dtype != np.float64:
        return None
    try:
        os.utime(path)
    except OSError:
        pass
    return pk


def _cache_store(path, pk):
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "wb") as f:
            np.save(f, pk, allow_pickle=False)
        os.replace(tmp, path)
    except OSError as e:
        _log.warning("pk cache: %s: cannot write (%s), spectrum not cached",
                     path, e.strerror)
        try:
            os.remove(tmp)
        except OSError:
            pass


# --- the spectra ----------------------------------------------------------

def _compute(fn, kind, k, z, backend, given, fixed, cache):
    k = _k_array(fn, k)
    za, scalar = _z_array(fn, z)
    be = _backend(fn, backend)
    if not isinstance(cache, (bool, np.bool_)):
        raise TypeError(f"{fn}: cache: {cache!r} (expected True or False)")
    params, units, species = _resolve(fn, given, fixed)
    version = be.version()

    d = _cache_dir() if cache and be.cached else None
    path = None
    pk = None
    if d:
        key = _cache_key(kind, units, species, be.name, version, params, k, za)
        path = os.path.join(d, key + ".npy")
        pk = _cache_load(path, (za.size, k.size))
        if pk is not None:
            _log.debug("%s: from the cache, %s", fn, key)

    if pk is None:
        if za.size == 1:
            pk = getattr(be, kind)(fn, k, za, units, species, params)
        else:
            zu, inverse = np.unique(za, return_inverse=True)
            pk = getattr(be, kind)(fn, k, zu, units, species, params)[inverse]
        if path:
            _cache_store(path, pk)

    return _pysif.power_spectrum_from_numpy(
        k, pk[0] if scalar else pk, z=float(za[0]) if scalar else za, units=units,
        kind=kind, species=species, backend=be.name, backend_version=version,
        params=params)


def matter_linear(
    k: ArrayLike,
    z: float | ArrayLike,
    *,
    model: Literal["lcdm", "klcdm", "w0wacdm", "kw0wacdm"],
    backend: Literal["camb", "cbl_emulator"],
    h: float,
    Omega_b: float | None = None,
    Omega_cdm: float | None = None,
    Omega_k: float | None = None,
    omega_b: float | None = None,
    omega_cdm: float | None = None,
    omega_k: float | None = None,
    n_s: float,
    A_s: float | None = None,
    sigma8: float | None = None,
    sigma12: float | None = None,
    w0: float | None = None,
    wa: float | None = None,
    m_nu: float = 0.0,
    nu_hierarchy: Literal["degenerate", "normal", "inverted"] | None = None,
    species: Literal["cb", "m"] | None = None,
    cache: bool = True,
) -> "PowerSpectrum":
    """Linear matter power spectrum of a cosmological model.

    Args:
        k: Wavenumbers, ascending: in h/Mpc with Omega_* densities, in 1/Mpc
            with omega_* densities.
        z: Redshift, or an array of them; z < 0 (> -1) is z = 0 scaled by
            the linear growth factor, with m_nu = 0 only.
        model: 'lcdm' (flat, w0 = -1, wa = 0), 'klcdm' (the same with
            curvature), 'w0wacdm' (flat, with w0 and wa, PPF dark energy) or
            'kw0wacdm' (the same with curvature). All fix N_eff = 3.044, T_cmb = 2.7255 K, Y_He from BBN, no
            running and k_pivot = 0.05/Mpc.
        backend: The code that computes it: 'camb', or 'cbl_emulator'
            (CosmoBolognaLib's CAMB emulator: m_nu = 0, densities within its
            training range, k from 1.5e-4 to 75 1/Mpc, z <= 9999).
        h: H0 / (100 km/s/Mpc).
        Omega_b: Baryon density parameter; with Omega_cdm, for h units.
        Omega_cdm: Cold dark matter density parameter.
        Omega_k: Curvature density parameter; 'klcdm' and 'kw0wacdm' only.
        omega_b: Physical baryon density, Omega_b h^2; with omega_cdm, for
            physical units.
        omega_cdm: Physical cold dark matter density, Omega_cdm h^2.
        omega_k: Physical curvature density, Omega_k h^2; 'klcdm' and
            'kw0wacdm' only.
        n_s: Scalar spectral index.
        A_s: Primordial amplitude at k_pivot; used over sigma8 or sigma12.
        sigma8: Linear rms of the total matter in 8 Mpc/h spheres at z = 0;
            with Omega_* only.
        sigma12: The same in 12 Mpc spheres; with omega_* only.
        w0: Dark energy w today; 'w0wacdm' and 'kw0wacdm' only.
        wa: Dark energy w slope in the scale factor; 'w0wacdm' and
            'kw0wacdm' only.
        m_nu: Sum of the neutrino masses, in eV.
        nu_hierarchy: 'degenerate', 'normal' or 'inverted'; required when
            m_nu > 0.
        species: 'cb' (CDM and baryons) or 'm' (all matter); required when
            m_nu > 0.
        cache: Read and write the disk cache (pk_cache_* settings).

    Returns:
        PowerSpectrum: P(k) in (Mpc/h)^3 with Omega_*, in Mpc^3 with
        omega_*; (n_k,) for one z, (n_z, n_k) for an array.
    """
    fn = "matter_linear"
    fixed = _MODELS.get(model)
    if fixed is None:
        raise ValueError(f"{fn}: model: {model!r} (expected {_one_of(_MODELS)})")
    for name, v, key in (("Omega_k", Omega_k, "omega_k"),
                         ("omega_k", omega_k, "omega_k"),
                         ("w0", w0, "w0"), ("wa", wa, "wa")):
        if v is not None and key in fixed:
            # The model that frees this one and keeps what this one frees.
            curved = key == "omega_k" or "omega_k" not in fixed
            dark = key != "omega_k" or "w0" not in fixed
            other = ("k" if curved else "") + ("w0wacdm" if dark else "lcdm")
            raise ValueError(f"{fn}: {name} is fixed by model={model!r} "
                             f"({fixed[key]:g}). Use model={other!r}")
    missing = [n for n, v in (("w0", w0), ("wa", wa)) if v is None and n not in fixed]
    if missing:
        raise TypeError(f"{fn}: model={model!r}: missing {' and '.join(missing)}")
    given = dict(h=h, Omega_b=Omega_b, Omega_cdm=Omega_cdm, Omega_k=Omega_k,
                 omega_b=omega_b, omega_cdm=omega_cdm, omega_k=omega_k, n_s=n_s,
                 A_s=A_s, sigma8=sigma8, sigma12=sigma12, w0=w0, wa=wa, m_nu=m_nu,
                 nu_hierarchy=nu_hierarchy, species=species)
    return _compute(fn, "matter_linear", k, z, backend, given, fixed, cache)


def _rescale_cosmology(fn, params, method):
    """(omega, w0, wa) for _growing_mode(), from a spectrum's params."""
    radiation = method == "radiation"
    # The densities in either system: h turns omega into Omega.
    prefix = "phys_" if "phys_omega_cdm" in params else "frac_"
    dens = [f"{prefix}omega_{d}" for d in ("b", "cdm", "k")]
    need = dens + ["w0", "wa"]
    if radiation or prefix == "phys_":
        need.append("h")
    if radiation:
        need += ["t_cmb", "n_eff"]
    missing = [n for n in need if n not in params]
    if missing:
        raise ValueError(f"{fn}: params: missing {', '.join(missing)}. Give them "
                         "with power_spectrum_from_numpy(..., params=...)")
    low = {dens[0]: 0, dens[1]: 0, "h": 0, "t_cmb": 0, "n_eff": 0}
    p = {n: _number(fn, f"params[{n!r}]", params[n], low=low.get(n), low_open=n == "h")
         for n in need}

    m_nu = _number(fn, "params['m_nu']", params.get("m_nu", 0.0), low=0)
    if m_nu > 0:
        raise ValueError(f"{fn}: m_nu: {m_nu:g} (expected 0, growth scale-dependent)")

    h2 = p["h"] ** 2 if "h" in p else 1.0
    b, cdm, k = (p[n] / (h2 if prefix == "phys_" else 1.0) for n in dens)
    if b + cdm <= 0:
        raise ValueError(f"{fn}: {dens[0]} + {dens[1]}: 0 (expected > 0)")
    r = _omega_r(p["t_cmb"], p["n_eff"]) / h2 if radiation else 0.0
    # Dark energy closes the sum, so leaving radiation out gives it Omega_r.
    omega = {"m": b + cdm, "r": r, "k": k, "de": 1.0 - b - cdm - k - r}
    return omega, p["w0"], p["wa"]


def rescale(
    power_spectrum: "PowerSpectrum",
    z: float | ArrayLike,
    *,
    method: Literal["no-radiation", "radiation"],
) -> "PowerSpectrum":
    """Linear power spectrum scaled to other redshifts by the growth factor.

    Args:
        power_spectrum: Linear PowerSpectrum at one redshift, with its
            densities, w0 and wa in params, and m_nu = 0.
        z: Target redshift (> -1), or an array of them.
        method: What the growth factor includes: 'no-radiation' (matter,
            curvature and dark energy, which takes the place of radiation) or
            'radiation' (the same with photons and massless neutrinos).

    Returns:
        PowerSpectrum: P(k) at z, with rescaled_from_z and rescaled_method in
        its params; (n_k,) for one z, (n_z, n_k) for an array.
    """
    fn = "rescale"
    ps = power_spectrum
    if not isinstance(ps, _pysif.PowerSpectrum):
        raise TypeError(f"{fn}: power_spectrum: {type(ps).__name__} "
                        "(expected PowerSpectrum)")
    za, scalar = _z_array(fn, z)
    _choice(fn, "method", method, _RESCALE_METHODS)
    if ps.kind not in (None, "matter_linear"):
        raise ValueError(f"{fn}: kind: {ps.kind!r} (expected 'matter_linear')")
    if ps.n_z != 1:
        raise ValueError(f"{fn}: power_spectrum: {ps.n_z} redshifts (expected 1)")
    params = ps.params
    before = params.get("rescaled_method", method)
    if before != method:
        raise ValueError(f"{fn}: method: {method!r}, after a rescaling with "
                         f"{before!r}. Use the same, or start from the original")

    z0 = float(np.ravel(ps.z)[0])
    omega, w0, wa = _rescale_cosmology(fn, params, method)
    d = _growing_mode(fn, 1.0 / (1.0 + np.append(za, z0)), omega, w0, wa)
    pk = ((d[:-1] / d[-1]) ** 2)[:, None] * np.ravel(ps.pk).astype(np.float64)

    # A chain of rescalings is one, from the first redshift.
    params.setdefault("rescaled_from_z", z0)
    params["rescaled_method"] = method
    return _pysif.power_spectrum_from_numpy(
        ps.k, pk[0] if scalar else pk, z=float(za[0]) if scalar else za,
        units=ps.units, kind=ps.kind, species=ps.species, backend=ps.backend,
        backend_version=ps.backend_version, params=params)


def to_h_units(power_spectrum: "PowerSpectrum") -> "PowerSpectrum":
    """The power spectrum with k in h/Mpc and P in (Mpc/h)^3.

    Args:
        power_spectrum: PowerSpectrum with an h parameter.

    Returns:
        PowerSpectrum: A converted copy, or power_spectrum if already in h
        units.
    """
    return _pysif._power_spectrum_convert(power_spectrum, "h")


def to_physical(power_spectrum: "PowerSpectrum") -> "PowerSpectrum":
    """The power spectrum with k in 1/Mpc and P in Mpc^3.

    Args:
        power_spectrum: PowerSpectrum with an h parameter.

    Returns:
        PowerSpectrum: A converted copy, or power_spectrum if already
        physical.
    """
    return _pysif._power_spectrum_convert(power_spectrum, "physical")
