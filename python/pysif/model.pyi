# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

# The types of pysif.model; see __init__.pyi. A flag that changes what a
# function returns (return_counts, return_domain) is an overload per value.

"""Theoretical predictions.

Size functions from the BBKS peak statistics, the SvdW and Vdn
excursion-set models, and the excursion-set first-crossing
problem in both its Monte Carlo and emulated forms. Also the
spectral moments and covariance of a model power spectrum, the
variance kernel the emulator takes its walk from, and
the spherical-evolution map between linear and non-linear
density contrast.

These return the same containers pysif.measure fills, so a
prediction and a measurement can be compared directly.
"""

from typing import Any, Literal, TypedDict, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import SizeFunction, _RealArray
from .measure import DeltaMoments

_Window = Literal["top_hat", "gaussian"]
_G = Literal["fitted", "exact"]
_Linearisation = Literal["b94", "eds", "exact"]
_Units = Literal["ln_r", "r"]
_Multiplicity = Literal["analytic", "montecarlo", "emulator"]
_Counts = NDArray[np.uint64]

class _Domain(TypedDict):
    in_domain: bool
    n_bins_outside: int
    nu_origin: float
    first_step_mass: float
    expected_error: float

@overload
def comoving_distance(z: float, cosmology: dict[str, Any]) -> float:
    """Line-of-sight comoving distance, in Mpc/h.

    Args:
        z: Redshift, or an array of them; at least 0.
        cosmology: Dict of parameters: Omega_m (or Omega_b and Omega_cdm),
            and optionally Omega_k, Omega_r, w0 and wa; or omega_*, with h.

    Returns:
        float or ndarray: Distance, shaped like z.
    """
@overload
def comoving_distance(z: ArrayLike, cosmology: dict[str, Any]) -> NDArray[np.float64]: ...

@overload
def expansion_rate(z: float, cosmology: dict[str, Any]) -> float:
    """Expansion rate, E(z) = H(z) / H0.

    Args:
        z: Redshift, or an array of them; above -1.
        cosmology: Dict of parameters, as for comoving_distance().

    Returns:
        float or ndarray: E, shaped like z.
    """
@overload
def expansion_rate(z: ArrayLike, cosmology: dict[str, Any]) -> NDArray[np.float64]: ...

@overload
def hubble_rate(z: float, cosmology: dict[str, Any]) -> float:
    """Hubble rate H(z), in km/s/Mpc.

    Args:
        z: Redshift, or an array of them; above -1.
        cosmology: Dict of parameters, as for comoving_distance(), with h.

    Returns:
        float or ndarray: H, shaped like z.
    """
@overload
def hubble_rate(z: ArrayLike, cosmology: dict[str, Any]) -> NDArray[np.float64]: ...

@overload
def Omega_m(z: float, cosmology: dict[str, Any]) -> float:
    """Matter density at a redshift, in units of the critical one there.

    Args:
        z: Redshift, or an array of them; above -1.
        cosmology: Dict of parameters, as for comoving_distance().

    Returns:
        float or ndarray: Omega_m, shaped like z.
    """
@overload
def Omega_m(z: ArrayLike, cosmology: dict[str, Any]) -> NDArray[np.float64]: ...

@overload
def growth_factor(z: float, cosmology: dict[str, Any],
                  normalised: bool) -> float:
    """Linear growth factor D(z) of matter.

    Args:
        z: Redshift, or an array of them; above -1.
        cosmology: Dict of parameters, as for comoving_distance(), with
            m_nu = 0.
        normalised: True for D(0) = 1, False for D = 1 / (1 + z) in matter
            domination.

    Returns:
        float or ndarray: D, shaped like z.
    """
@overload
def growth_factor(z: ArrayLike, cosmology: dict[str, Any],
                  normalised: bool) -> NDArray[np.float64]: ...

@overload
def growth_rate(z: float, cosmology: dict[str, Any]) -> float:
    """Linear growth rate of matter, f(z) = dln D / dln a.

    Args:
        z: Redshift, or an array of them; above -1.
        cosmology: Dict of parameters, as for comoving_distance(), with
            m_nu = 0.

    Returns:
        float or ndarray: f, shaped like z.
    """
@overload
def growth_rate(z: ArrayLike, cosmology: dict[str, Any]) -> NDArray[np.float64]: ...

def delta_moments_pk(k: ArrayLike, pk: ArrayLike, radii: ArrayLike,
                     order: int, window: _Window = "top_hat") -> DeltaMoments:
    """Spectral moments from a tabulated power spectrum.

    Args:
        k: Wavenumbers, positive, ascending.
        pk: Power spectrum at k.
        radii: Smoothing radii, positive.
        order: Highest moment order.
        window: 'top_hat' (default) or 'gaussian'.

    Returns:
        DeltaMoments: The moments sigma_0 to sigma_order.
    """

@overload
def sigma(k: ArrayLike, pk: ArrayLike, radii: float,
          window: _Window = "top_hat") -> float:
    """R.m.s. density contrast sigma(R) of a tabulated power spectrum.

    Args:
        k: Wavenumbers, positive, ascending.
        pk: Power spectrum at k.
        radii: Smoothing radius, or an array of them; positive.
        window: 'top_hat' (default) or 'gaussian'.

    Returns:
        float or ndarray: sigma, shaped like radii.
    """
@overload
def sigma(k: ArrayLike, pk: ArrayLike, radii: ArrayLike,
          window: _Window = "top_hat") -> _RealArray: ...

@overload
def radius_from_peak_height(k: ArrayLike, pk: ArrayLike, delta_linear: float,
                            nu: float, window: _Window = "top_hat",
                            radii: ArrayLike | None = None) -> float:
    """Smoothing radius of a peak height: sigma(R) = abs(delta_linear) / nu.

    Args:
        k: Wavenumbers, positive, ascending.
        pk: Linear power spectrum at k.
        delta_linear: Linear density contrast, non-zero; only its magnitude
            is used.
        nu: Peak height, or an array of them; positive.
        window: 'top_hat' (default) or 'gaussian'.
        radii: Radii bracketing the search, ascending, at least 2; None for
            200 log-spaced radii from 0.1 to 200.

    Returns:
        float or ndarray: Radius, shaped like nu, in the inverse units of k.
    """
@overload
def radius_from_peak_height(k: ArrayLike, pk: ArrayLike, delta_linear: float,
                            nu: ArrayLike,
                            window: _Window = "top_hat",
                            radii: ArrayLike | None = None) -> _RealArray: ...

@overload
def bbks_g(gamma: float, w: float, g: _G = "fitted") -> float:
    """The BBKS G function.

    Args:
        gamma: Spectral parameter, in (0, 1); a number or an array.
        w: Peak-height variable, gamma * nu; a number or an array,
            broadcast against gamma.
        g: 'fitted' (default) or 'exact'.

    Returns:
        float or ndarray: G(gamma, w), shaped like gamma and w broadcast.
    """
@overload
def bbks_g(gamma: ArrayLike, w: ArrayLike,
           g: _G = "fitted") -> NDArray[np.float64]: ...

def bbks_number_density_differential(nu: ArrayLike, gamma: ArrayLike,
                                     r_star: ArrayLike,
                                     g: _G = "fitted") -> _RealArray:
    """Differential number density of maxima, per unit volume and unit nu.

    Args:
        nu: Peak heights, in units of sigma_0.
        gamma: Spectral parameter, one per nu, in (0, 1).
        r_star: Coherence scale, one per nu, positive.
        g: 'fitted' (default) or 'exact'.

    Returns:
        ndarray: One value per nu.
    """

def bbks_number_density_cumulative(moments: DeltaMoments, delta: float,
                                   g: _G = "fitted") -> _RealArray:
    """Number density of maxima above a threshold, per radius.

    Args:
        moments: DeltaMoments of order >= 2.
        delta: Density-contrast threshold; only its magnitude is used.
        g: 'fitted' (default) or 'exact'.

    Returns:
        ndarray: One value per radius of moments.
    """

def size_function_bbks(moments: DeltaMoments, delta: float,
                       units: _Units = "ln_r",
                       g: _G = "fitted") -> SizeFunction:
    """BBKS size function, at the radii of the moments.

    Args:
        moments: DeltaMoments of order >= 2, radii strictly increasing.
        delta: Density-contrast threshold; only its magnitude is used.
        units: 'ln_r' (default) for dn/dlnR, 'r' for dn/dR.
        g: 'fitted' (default) or 'exact'.

    Returns:
        SizeFunction: One bin per radius.
    """

def delta_sigma_slope_pk(k: ArrayLike, pk: ArrayLike, radii: ArrayLike,
                         window: _Window = "top_hat") -> _RealArray:
    """Logarithmic slope dln(sigma)/dln(R) from a tabulated power spectrum.

    Args:
        k: Wavenumbers, positive, ascending.
        pk: Power spectrum at k.
        radii: Smoothing radii, positive.
        window: 'top_hat' (default) or 'gaussian'.

    Returns:
        ndarray: One value per radius.
    """

@overload
def spherical_map_nonlinear(delta_linear: float,
                            linearisation: _Linearisation = "b94",
                            cosmology: dict[str, Any] | None = None,
                            z: float | None = None) -> float:
    """Non-linear density contrast of a void from its linear one.

    Args:
        delta_linear: Linear density contrast, negative; a number or an
            array.
        linearisation: Spherical-evolution mapping: 'b94' (default), 'eds'
            or 'exact'.
        cosmology: Dict of parameters, as for comoving_distance(); read by
            'exact' only, which requires it.
        z: Redshift of the voids; read by 'exact' only, which requires it.

    Returns:
        float or ndarray: Non-linear contrast, in (-1, 0), shaped like
        delta_linear.
    """
@overload
def spherical_map_nonlinear(delta_linear: ArrayLike,
                            linearisation: _Linearisation = "b94",
                            cosmology: dict[str, Any] | None = None,
                            z: float | None = None
                            ) -> NDArray[np.float64]: ...

@overload
def spherical_map_linear(delta_nonlinear: float,
                         linearisation: _Linearisation = "b94",
                         cosmology: dict[str, Any] | None = None,
                         z: float | None = None) -> float:
    """Linear density contrast of a void from its non-linear one.

    Args:
        delta_nonlinear: Non-linear density contrast, in (-1, 0); a number or
            an array.
        linearisation: Spherical-evolution mapping: 'b94' (default), 'eds'
            or 'exact'.
        cosmology: Dict of parameters, as for comoving_distance(); read by
            'exact' only, which requires it.
        z: Redshift of the voids; read by 'exact' only, which requires it.

    Returns:
        float or ndarray: Linear contrast, negative, shaped like
        delta_nonlinear.
    """
@overload
def spherical_map_linear(delta_nonlinear: ArrayLike,
                         linearisation: _Linearisation = "b94",
                         cosmology: dict[str, Any] | None = None,
                         z: float | None = None
                         ) -> NDArray[np.float64]: ...

def svdw_multiplicity_function(sigma: ArrayLike, delta_v: float,
                               delta_c: float) -> _RealArray:
    """Sheth & van de Weygaert multiplicity function f_ln(sigma).

    Args:
        sigma: R.m.s. density contrast, positive.
        delta_v: Void barrier, negative.
        delta_c: Collapse barrier, positive.

    Returns:
        ndarray: One value per sigma.
    """

def size_function_svdw(k: ArrayLike | None = None, pk: ArrayLike | None = None,
                       radii: ArrayLike | None = None, delta_nl: float = -0.8,
                       delta_c: float = 1.686, units: _Units = "ln_r",
                       linearisation: _Linearisation = "b94",
                       cosmology: dict[str, Any] | None = None, z: float | None = None,
                       *, multiplicity: _Multiplicity = "analytic",
                       n_paths: int | None = None, seed: int = 0,
                       kernel: VarianceKernel | None = None,
                       walk: Walk | None = None) -> SizeFunction:
    """Sheth & van de Weygaert void size function.

    Args:
        k: Wavenumbers, positive, ascending.
        pk: Linear power spectrum at k.
        radii: Eulerian void radii, positive, ascending.
        delta_nl: Non-linear void threshold, in (-1, 0).
        delta_c: Collapse barrier, positive.
        units: 'ln_r' (default) for dn/dlnR, 'r' for dn/dR.
        linearisation: Spherical-evolution mapping: 'b94' (default), 'eds'
            or 'exact'.
        cosmology: Dict of parameters, as for comoving_distance(); read by
            'exact' only, which requires it.
        z: Redshift of the voids; read by 'exact' only, which requires it.
        multiplicity: 'analytic' (default), 'montecarlo' or 'emulator'.
        n_paths: Number of Monte Carlo walks; required by 'montecarlo',
            ignored otherwise.
        seed: Monte Carlo random seed.
        kernel: VarianceKernel with a top-hat window, in place of k; pk is
            then at kernel.k.
        walk: Walk from a top-hat VarianceKernel, in place of k and pk.

    Returns:
        SizeFunction: One bin per radius.
    """

def delta_covariance_pk(
        k: ArrayLike, pk: ArrayLike, radii: ArrayLike,
        window: _Window = "top_hat"
) -> tuple[NDArray[np.float64], _RealArray, _RealArray, NDArray[np.float64]]:
    """Covariance of the smoothed field between every pair of radii.

    Args:
        k: Wavenumbers, positive, ascending.
        pk: Power spectrum at k, non-negative.
        radii: Smoothing radii, positive.
        window: 'top_hat' (default) or 'gaussian'.

    Returns:
        tuple: (cov, sigma, high_k_fraction, deriv_variance). cov is the packed
        lower triangle, S(i, j) at i * (i + 1) / 2 + j for j <= i; sigma is the
        square root of its diagonal; high_k_fraction is the fraction of each
        diagonal element from above k[-1] / 2; deriv_variance is
        <(d delta / dS)^2>, S = sigma^2. One value per radius for the
        last three.
    """

def ep_barrier_smt(sigma: ArrayLike, alpha: float, beta: float,
                   gamma: float) -> _RealArray:
    """Sheth-Mo-Tormen moving barrier, alpha * (1 + (beta / sigma)**gamma).

    Args:
        sigma: R.m.s. density contrast, positive.
        alpha: Amplitude, positive.
        beta: Scale, in units of sigma, positive.
        gamma: Slope.

    Returns:
        ndarray: One value per sigma.
    """

@overload
def ep_first_crossing_counts(radii: ArrayLike, cov: ArrayLike,
                             barrier: ArrayLike, n_paths: int, seed: int = 0,
                             collapse: float | ArrayLike | None = None,
                             return_collapse_counts: Literal[False] = False
                             ) -> _Counts:
    """First-crossing counts of correlated random walks, per radius.

    Args:
        radii: Smoothing radii, positive, ascending.
        cov: Covariance between radii, packed lower triangle
            (delta_covariance_pk).
        barrier: Void barrier, one value per radius, positive.
        n_paths: Number of walks.
        seed: Random seed.
        collapse: Collapse barrier, a number or one value per radius; None for
            a single barrier.
        return_collapse_counts: Also return the walks that reached collapse
            first, per radius.

    Returns:
        ndarray: Counts, one per radius; (counts, collapse_counts) with
        return_collapse_counts.
    """
@overload
def ep_first_crossing_counts(radii: ArrayLike, cov: ArrayLike,
                             barrier: ArrayLike, n_paths: int, seed: int = 0,
                             collapse: float | ArrayLike | None = None, *,
                             return_collapse_counts: Literal[True]
                             ) -> tuple[_Counts, _Counts]: ...
@overload
def ep_first_crossing_counts(radii: ArrayLike, cov: ArrayLike,
                             barrier: ArrayLike, n_paths: int, seed: int = 0,
                             collapse: float | ArrayLike | None = None,
                             return_collapse_counts: bool = False
                             ) -> _Counts | tuple[_Counts, _Counts]: ...

def ep_first_crossing_joint_counts(radii: ArrayLike, cov: ArrayLike,
                                   barrier: ArrayLike, n_paths: int,
                                   seed: int = 0,
                                   collapse: float | ArrayLike | None = None
                                   ) -> dict[str, _Counts]:
    """All first-crossing counts of one walk ensemble.

    Args:
        radii: Smoothing radii, positive, ascending.
        cov: Covariance between radii, packed lower triangle
            (delta_covariance_pk).
        barrier: Void barrier, one value per radius, positive.
        n_paths: Number of walks.
        seed: Random seed.
        collapse: Collapse barrier, a number or one value per radius; None for
            a single barrier.

    Returns:
        dict: Counts per radius, under 'single', 'vic' and 'cloud' (walks that
        reached collapse first), and the same on every second radius under
        'single_2h', 'vic_2h' and 'cloud_2h'.
    """

@overload
def ep_multiplicity_function(radii: ArrayLike, cov: ArrayLike,
                             barrier: ArrayLike, n_paths: int, seed: int = 0,
                             return_counts: Literal[False] = False,
                             collapse: float | ArrayLike | None = None
                             ) -> _RealArray:
    """Monte Carlo excursion-set multiplicity function.

    Args:
        radii: Smoothing radii, positive, ascending.
        cov: Covariance between radii, packed lower triangle
            (delta_covariance_pk).
        barrier: Void barrier, one value per radius, positive.
        n_paths: Number of walks.
        seed: Random seed.
        return_counts: Also return the first-crossing counts.
        collapse: Collapse barrier, a number or one value per radius; None for
            a single barrier.

    Returns:
        ndarray: len(radii) - 1 values, one per bin between consecutive radii;
        (values, counts) with return_counts.
    """
@overload
def ep_multiplicity_function(radii: ArrayLike, cov: ArrayLike,
                             barrier: ArrayLike, n_paths: int, seed: int = 0,
                             *, return_counts: Literal[True],
                             collapse: float | ArrayLike | None = None
                             ) -> tuple[_RealArray, _Counts]: ...
@overload
def ep_multiplicity_function(radii: ArrayLike, cov: ArrayLike,
                             barrier: ArrayLike, n_paths: int, seed: int = 0,
                             return_counts: bool = False,
                             collapse: float | ArrayLike | None = None
                             ) -> _RealArray | tuple[_RealArray, _Counts]: ...

class VarianceKernel:
    """Variance of the smoothed field and of its slope, as a linear map from
    P(k). kernel(pk) returns a Walk.

    Args:
        k: Wavenumber nodes, positive, ascending, at least 4; None for 600
            log-spaced from 1e-4 to 100 h/Mpc.
        r_min: Smallest lattice radius, in Mpc/h.
        r_max: Largest lattice radius, in Mpc/h.
        dln_r: Lattice spacing in ln R.
        window: 'top_hat' (default) or 'gaussian'.
    """

    def __init__(self, k: ArrayLike | None = None, r_min: float = 0.5,
                 r_max: float = 400.0, dln_r: float = 0.02,
                 window: _Window = "top_hat") -> None: ...

    def __call__(self, pk: ArrayLike) -> Walk: ...

    @property
    def k(self) -> _RealArray:
        """Wavenumber nodes, ascending"""

    @property
    def radii(self) -> _RealArray:
        """Radius lattice, ascending, in Mpc/h"""

    @property
    def dln_r(self) -> float:
        """Lattice spacing in ln R"""

    @property
    def window(self) -> _Window:
        """'top_hat' or 'gaussian'"""

class Walk:
    """Variance of the smoothed field and of its slope on a
    VarianceKernel's lattice, for one power spectrum. Returned by
    kernel(pk); not constructed directly.
    """

    def __init__(self) -> None: ...

    @property
    def n_radii(self) -> int:
        """Number of lattice radii"""

    @property
    def radii(self) -> _RealArray:
        """Radius lattice, ascending, in Mpc/h"""

    @property
    def sigma(self) -> _RealArray:
        """sigma(R) at each lattice radius"""

    @property
    def deriv_variance(self) -> NDArray[np.float64]:
        """<(d delta / dS)^2>, S = sigma^2, at each lattice radius (float64)"""

    @property
    def k(self) -> _RealArray:
        """Wavenumber nodes"""

    @property
    def pk(self) -> _RealArray:
        """Power spectrum at the kernel's nodes"""

    @property
    def window(self) -> _Window:
        """'top_hat' or 'gaussian'"""

@overload
def ep_multiplicity_function_emu(walk: Walk, barrier: ArrayLike,
                                 radii: ArrayLike,
                                 collapse: float | ArrayLike | None = None,
                                 binned: bool = False,
                                 return_domain: Literal[False] = False
                                 ) -> _RealArray:
    """Emulated excursion-peak multiplicity function.

    Args:
        walk: Walk from a VarianceKernel, kernel(pk).
        barrier: Void barrier, one value per lattice radius, positive.
        radii: Output radii, ascending, within the walk's lattice.
        collapse: Collapse barrier, a number or one value per lattice radius;
            None for a single barrier.
        binned: Return averages over the bins between consecutive radii.
        return_domain: Also return the domain report.

    Returns:
        ndarray: len(radii) values (len(radii) - 1 if binned); (values, domain)
        with return_domain.
    """
@overload
def ep_multiplicity_function_emu(walk: Walk, barrier: ArrayLike,
                                 radii: ArrayLike,
                                 collapse: float | ArrayLike | None = None,
                                 binned: bool = False, *,
                                 return_domain: Literal[True]
                                 ) -> tuple[_RealArray, _Domain]: ...
@overload
def ep_multiplicity_function_emu(walk: Walk, barrier: ArrayLike,
                                 radii: ArrayLike,
                                 collapse: float | ArrayLike | None = None,
                                 binned: bool = False,
                                 return_domain: bool = False
                                 ) -> _RealArray | tuple[_RealArray, _Domain]:
    ...

def size_function_vdn(k: ArrayLike | None = None, pk: ArrayLike | None = None,
                      radii: ArrayLike | None = None, delta_nl: float = -0.8,
                      delta_c: float = 1.686, units: _Units = "ln_r",
                      linearisation: _Linearisation = "b94",
                      cosmology: dict[str, Any] | None = None, z: float | None = None,
                      *, multiplicity: _Multiplicity = "analytic",
                      n_paths: int | None = None, seed: int = 0,
                      kernel: VarianceKernel | None = None,
                      walk: Walk | None = None) -> SizeFunction:
    """Volume-conserving (Vdn) void size function.

    Args:
        k: Wavenumbers, positive, ascending.
        pk: Linear power spectrum at k.
        radii: Eulerian void radii, positive, ascending.
        delta_nl: Non-linear void threshold, in (-1, 0).
        delta_c: Collapse barrier, positive.
        units: 'ln_r' (default) for dn/dlnR, 'r' for dn/dR.
        linearisation: Spherical-evolution mapping: 'b94' (default), 'eds'
            or 'exact'.
        cosmology: Dict of parameters, as for comoving_distance(); read by
            'exact' only, which requires it.
        z: Redshift of the voids; read by 'exact' only, which requires it.
        multiplicity: 'analytic' (default), 'montecarlo' or 'emulator'.
        n_paths: Number of Monte Carlo walks; required by 'montecarlo',
            ignored otherwise.
        seed: Monte Carlo random seed.
        kernel: VarianceKernel with a top-hat window, in place of k; pk is
            then at kernel.k.
        walk: Walk from a top-hat VarianceKernel, in place of k and pk.

    Returns:
        SizeFunction: One bin per radius.
    """

def size_function_evm(k: ArrayLike | None = None, pk: ArrayLike | None = None,
                      radii: ArrayLike | None = None, delta_nl: float | None = None,
                      cosmology: dict[str, Any] | None = None, units: _Units = "ln_r",
                      linearisation: _Linearisation = "b94", z: float | None = None,
                      *, multiplicity: Literal["emulator", "montecarlo"] = "emulator",
                      n_paths: int | None = None, seed: int = 0,
                      kernel: VarianceKernel | None = None,
                      walk: Walk | None = None) -> SizeFunction:
    """EVM void size function.

    Args:
        k: Wavenumbers, positive, ascending, at least 4.
        pk: Linear power spectrum at k, at the epoch of the voids.
        radii: Eulerian void radii, positive, ascending.
        delta_nl: Non-linear void threshold, in (-1, 0).
        cosmology: Dict of parameters, with h; 'exact' needs its Omega_m
            too.
        units: 'ln_r' (default) for dn/dlnR, 'r' for dn/dR.
        linearisation: Spherical-evolution mapping: 'b94' (default), 'eds'
            or 'exact'.
        z: Redshift of the voids; read by 'exact' only, which requires it.
        multiplicity: 'emulator' (default) or 'montecarlo'.
        n_paths: Number of Monte Carlo walks; required by 'montecarlo',
            ignored otherwise.
        seed: Monte Carlo random seed.
        kernel: VarianceKernel with a top-hat window, in place of k; pk is
            then at kernel.k.
        walk: Walk from a top-hat VarianceKernel, in place of k and pk.

    Returns:
        SizeFunction: One bin per radius.
    """
