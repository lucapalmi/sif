/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#define Py_MODULE_HEAD_UNIFIED
#include "model/py_model.h"
#include "model/py_variance_kernel.h"

static PyMethodDef model_methods[] = {
  {"comoving_distance", (PyCFunction)py_sif_comoving_distance,
    METH_VARARGS | METH_KEYWORDS,
    "comoving_distance(z, cosmology)\n"
    "--\n\n"
    "Line-of-sight comoving distance, in Mpc/h.\n\n"
    "Args:\n"
    "    z: Redshift, or an array of them; at least 0.\n"
    "    cosmology: Dict of parameters: Omega_m (or Omega_b and Omega_cdm),\n"
    "        and optionally Omega_k, Omega_r, w0 and wa; or omega_*, with "
    "h.\n\n"
    "Returns:\n"
    "    float or ndarray: Distance, shaped like z."},

  {"expansion_rate", (PyCFunction)py_sif_expansion_rate,
    METH_VARARGS | METH_KEYWORDS,
    "expansion_rate(z, cosmology)\n"
    "--\n\n"
    "Expansion rate, E(z) = H(z) / H0.\n\n"
    "Args:\n"
    "    z: Redshift, or an array of them; above -1.\n"
    "    cosmology: Dict of parameters, as for comoving_distance().\n"
    "\n"
    "Returns:\n"
    "    float or ndarray: E, shaped like z."},

  {"hubble_rate", (PyCFunction)py_sif_hubble_rate, METH_VARARGS | METH_KEYWORDS,
    "hubble_rate(z, cosmology)\n"
    "--\n\n"
    "Hubble rate H(z), in km/s/Mpc.\n\n"
    "Args:\n"
    "    z: Redshift, or an array of them; above -1.\n"
    "    cosmology: Dict of parameters, as for comoving_distance(), with h.\n"
    "\n"
    "Returns:\n"
    "    float or ndarray: H, shaped like z."},

  {"Omega_m", (PyCFunction)py_sif_Omega_m, METH_VARARGS | METH_KEYWORDS,
    "Omega_m(z, cosmology)\n"
    "--\n\n"
    "Matter density at a redshift, in units of the critical one there.\n\n"
    "Args:\n"
    "    z: Redshift, or an array of them; above -1.\n"
    "    cosmology: Dict of parameters, as for comoving_distance().\n"
    "\n"
    "Returns:\n"
    "    float or ndarray: Omega_m, shaped like z."},

  {"growth_factor", (PyCFunction)py_sif_growth_factor,
    METH_VARARGS | METH_KEYWORDS,
    "growth_factor(z, cosmology, normalised)\n"
    "--\n\n"
    "Linear growth factor D(z) of matter.\n\n"
    "Args:\n"
    "    z: Redshift, or an array of them; above -1.\n"
    "    cosmology: Dict of parameters, as for comoving_distance(), with\n"
    "        m_nu = 0.\n"
    "    normalised: True for D(0) = 1, False for D = 1 / (1 + z) in matter\n"
    "        domination.\n"
    "\n"
    "Returns:\n"
    "    float or ndarray: D, shaped like z."},

  {"growth_rate", (PyCFunction)py_sif_growth_rate, METH_VARARGS | METH_KEYWORDS,
    "growth_rate(z, cosmology)\n"
    "--\n\n"
    "Linear growth rate of matter, f(z) = dln D / dln a.\n\n"
    "Args:\n"
    "    z: Redshift, or an array of them; above -1.\n"
    "    cosmology: Dict of parameters, as for comoving_distance(), with\n"
    "        m_nu = 0.\n"
    "\n"
    "Returns:\n"
    "    float or ndarray: f, shaped like z."},

  {"delta_moments_pk", (PyCFunction)py_sif_delta_moments_pk,
    METH_VARARGS | METH_KEYWORDS,
    "delta_moments_pk(k, pk, radii, order, window='top_hat')"
    "\n"
    "--\n\n"
    "Spectral moments from a tabulated power spectrum.\n\n"
    "Args:\n"
    "    k: Wavenumbers, positive, ascending.\n"
    "    pk: Power spectrum at k.\n"
    "    radii: Smoothing radii, positive.\n"
    "    order: Highest moment order.\n"
    "    window: 'top_hat' (default) or 'gaussian'.\n\n"
    "Returns:\n"
    "    DeltaMoments: The moments sigma_0 to sigma_order."},

  {"sigma", (PyCFunction)py_sif_sigma_pk, METH_VARARGS | METH_KEYWORDS,
    "sigma(k, pk, radii, window='top_hat')"
    "\n"
    "--\n\n"
    "R.m.s. density contrast sigma(R) of a tabulated power spectrum.\n\n"
    "Args:\n"
    "    k: Wavenumbers, positive, ascending.\n"
    "    pk: Power spectrum at k.\n"
    "    radii: Smoothing radius, or an array of them; positive.\n"
    "    window: 'top_hat' (default) or 'gaussian'.\n\n"
    "Returns:\n"
    "    float or ndarray: sigma, shaped like radii."},

  {"radius_from_peak_height", (PyCFunction)py_sif_radius_from_peak_height,
    METH_VARARGS | METH_KEYWORDS,
    "radius_from_peak_height(k, pk, delta_linear, nu, window='top_hat', "
    "radii=None)"
    "\n"
    "--\n\n"
    "Smoothing radius of a peak height: sigma(R) = abs(delta_linear) / nu.\n\n"
    "Args:\n"
    "    k: Wavenumbers, positive, ascending.\n"
    "    pk: Linear power spectrum at k.\n"
    "    delta_linear: Linear density contrast, non-zero; only its magnitude\n"
    "        is used.\n"
    "    nu: Peak height, or an array of them; positive.\n"
    "    window: 'top_hat' (default) or 'gaussian'.\n"
    "    radii: Radii bracketing the search, ascending, at least 2; None for\n"
    "        200 log-spaced radii from 0.1 to 200.\n\n"
    "Returns:\n"
    "    float or ndarray: Radius, shaped like nu, in the inverse units of k."},

  {"bbks_g", (PyCFunction)py_sif_bbks_g, METH_VARARGS | METH_KEYWORDS,
    "bbks_g(gamma, w, g='fitted')"
    "\n"
    "--\n\n"
    "The BBKS G function.\n\n"
    "Args:\n"
    "    gamma: Spectral parameter, in (0, 1); a number or an array.\n"
    "    w: Peak-height variable, gamma * nu; a number or an array,\n"
    "        broadcast against gamma.\n"
    "    g: 'fitted' (default) or 'exact'.\n\n"
    "Returns:\n"
    "    float or ndarray: G(gamma, w), shaped like gamma and w broadcast."},

  {"bbks_number_density_differential",
    (PyCFunction)py_sif_bbks_number_density_differential,
    METH_VARARGS | METH_KEYWORDS,
    "bbks_number_density_differential(nu, gamma, r_star, g='fitted')"
    "\n"
    "--\n\n"
    "Differential number density of maxima, per unit volume and unit nu.\n\n"
    "Args:\n"
    "    nu: Peak heights, in units of sigma_0.\n"
    "    gamma: Spectral parameter, one per nu, in (0, 1).\n"
    "    r_star: Coherence scale, one per nu, positive.\n"
    "    g: 'fitted' (default) or 'exact'.\n\n"
    "Returns:\n"
    "    ndarray: One value per nu."},

  {"bbks_number_density_cumulative",
    (PyCFunction)py_sif_bbks_number_density_cumulative,
    METH_VARARGS | METH_KEYWORDS,
    "bbks_number_density_cumulative(moments, delta, g='fitted')"
    "\n"
    "--\n\n"
    "Number density of maxima above a threshold, per radius.\n\n"
    "Args:\n"
    "    moments: DeltaMoments of order >= 2.\n"
    "    delta: Density-contrast threshold; only its magnitude is used.\n"
    "    g: 'fitted' (default) or 'exact'.\n\n"
    "Returns:\n"
    "    ndarray: One value per radius of moments."},

  {"size_function_bbks", (PyCFunction)py_sif_size_function_bbks,
    METH_VARARGS | METH_KEYWORDS,
    "size_function_bbks(moments, delta, units='ln_r', g='fitted')"
    "\n"
    "--\n\n"
    "BBKS size function, at the radii of the moments.\n\n"
    "Args:\n"
    "    moments: DeltaMoments of order >= 2, radii strictly increasing.\n"
    "    delta: Density-contrast threshold; only its magnitude is used.\n"
    "    units: 'ln_r' (default) for dn/dlnR, 'r' for dn/dR.\n"
    "    g: 'fitted' (default) or 'exact'.\n\n"
    "Returns:\n"
    "    SizeFunction: One bin per radius."},

  {"delta_sigma_slope_pk", (PyCFunction)py_sif_delta_sigma_slope_pk,
    METH_VARARGS | METH_KEYWORDS,
    "delta_sigma_slope_pk(k, pk, radii, window='top_hat')"
    "\n"
    "--\n\n"
    "Logarithmic slope dln(sigma)/dln(R) from a tabulated power spectrum.\n\n"
    "Args:\n"
    "    k: Wavenumbers, positive, ascending.\n"
    "    pk: Power spectrum at k.\n"
    "    radii: Smoothing radii, positive.\n"
    "    window: 'top_hat' (default) or 'gaussian'.\n\n"
    "Returns:\n"
    "    ndarray: One value per radius."},

  {"spherical_map_nonlinear", (PyCFunction)py_sif_spherical_map_nonlinear,
    METH_VARARGS | METH_KEYWORDS,
    "spherical_map_nonlinear(delta_linear, linearisation='b94', "
    "cosmology=None, z=None)"
    "\n"
    "--\n\n"
    "Non-linear density contrast of a void from its linear one.\n\n"
    "Args:\n"
    "    delta_linear: Linear density contrast, negative; a number or an\n"
    "        array.\n"
    "    linearisation: Spherical-evolution mapping: 'b94' (default), 'eds'\n"
    "        or 'exact'.\n"
    "    cosmology: Dict of parameters, as for comoving_distance(); read by\n"
    "        'exact' only, which requires it.\n"
    "    z: Redshift of the voids; read by 'exact' only, which requires it.\n"
    "\n"
    "Returns:\n"
    "    float or ndarray: Non-linear contrast, in (-1, 0), shaped like\n"
    "    delta_linear."},

  {"spherical_map_linear", (PyCFunction)py_sif_spherical_map_linear,
    METH_VARARGS | METH_KEYWORDS,
    "spherical_map_linear(delta_nonlinear, linearisation='b94', "
    "cosmology=None, z=None)"
    "\n"
    "--\n\n"
    "Linear density contrast of a void from its non-linear one.\n\n"
    "Args:\n"
    "    delta_nonlinear: Non-linear density contrast, in (-1, 0); a number "
    "or\n"
    "        an array.\n"
    "    linearisation: Spherical-evolution mapping: 'b94' (default), 'eds'\n"
    "        or 'exact'.\n"
    "    cosmology: Dict of parameters, as for comoving_distance(); read by\n"
    "        'exact' only, which requires it.\n"
    "    z: Redshift of the voids; read by 'exact' only, which requires it.\n"
    "\n"
    "Returns:\n"
    "    float or ndarray: Linear contrast, negative, shaped like\n"
    "    delta_nonlinear."},

  {"svdw_multiplicity_function", (PyCFunction)py_sif_svdw_multiplicity_function,
    METH_VARARGS | METH_KEYWORDS,
    "svdw_multiplicity_function(sigma, delta_v, delta_c)"
    "\n"
    "--\n\n"
    "Sheth & van de Weygaert multiplicity function f_ln(sigma).\n\n"
    "Args:\n"
    "    sigma: R.m.s. density contrast, positive.\n"
    "    delta_v: Void barrier, negative.\n"
    "    delta_c: Collapse barrier, positive.\n\n"
    "Returns:\n"
    "    ndarray: One value per sigma."},

  {"size_function_svdw", (PyCFunction)py_sif_size_function_svdw,
    METH_VARARGS | METH_KEYWORDS,
    "size_function_svdw(k=None, pk=None, radii=None, delta_nl=-0.8, "
    "delta_c=1.686, units='ln_r', linearisation='b94', cosmology=None, "
    "z=None, *, "
    "multiplicity='analytic', n_paths=None, seed=0, kernel=None, "
    "walk=None)"
    "\n"
    "--\n\n"
    "Sheth & van de Weygaert void size function.\n\n"
    "Args:\n"
    "    k: Wavenumbers, positive, ascending.\n"
    "    pk: Linear power spectrum at k.\n"
    "    radii: Eulerian void radii, positive, ascending.\n"
    "    delta_nl: Non-linear void threshold, in (-1, 0).\n"
    "    delta_c: Collapse barrier, positive.\n"
    "    units: 'ln_r' (default) for dn/dlnR, 'r' for dn/dR.\n"
    "    linearisation: Spherical-evolution mapping: 'b94' (default), 'eds'\n"
    "        or 'exact'.\n"
    "    cosmology: Dict of parameters, as for comoving_distance(); read by\n"
    "        'exact' only, which requires it.\n"
    "    z: Redshift of the voids; read by 'exact' only, which requires it.\n"
    "    multiplicity: 'analytic' (default), 'montecarlo' or 'emulator'.\n"
    "    n_paths: Number of Monte Carlo walks; required by 'montecarlo',\n"
    "        ignored otherwise.\n"
    "    seed: Monte Carlo random seed.\n"
    "    kernel: VarianceKernel with a top-hat window, in place of k; pk is\n"
    "        then at kernel.k.\n"
    "    walk: Walk from a top-hat VarianceKernel, in place of k and pk.\n"
    "\n"
    "Returns:\n"
    "    SizeFunction: One bin per radius."},

  {"delta_covariance_pk", (PyCFunction)py_sif_delta_covariance_pk,
    METH_VARARGS | METH_KEYWORDS,
    "delta_covariance_pk(k, pk, radii, window='top_hat')"
    "\n"
    "--\n\n"
    "Covariance of the smoothed field between every pair of radii.\n\n"
    "Args:\n"
    "    k: Wavenumbers, positive, ascending.\n"
    "    pk: Power spectrum at k, non-negative.\n"
    "    radii: Smoothing radii, positive.\n"
    "    window: 'top_hat' (default) or 'gaussian'.\n\n"
    "Returns:\n"
    "    tuple: (cov, sigma, high_k_fraction, deriv_variance). cov is the "
    "packed\n"
    "    lower triangle, S(i, j) at i * (i + 1) / 2 + j for j <= i; sigma is "
    "the\n"
    "    square root of its diagonal; high_k_fraction is the fraction of each\n"
    "    diagonal element from above k[-1] / 2; deriv_variance is\n"
    "    <(d delta / dS)^2>, S = sigma^2. One value per radius for the\n"
    "    last three."},

  {"ep_barrier_smt", (PyCFunction)py_sif_ep_barrier_smt,
    METH_VARARGS | METH_KEYWORDS,
    "ep_barrier_smt(sigma, alpha, beta, gamma)"
    "\n"
    "--\n\n"
    "Sheth-Mo-Tormen moving barrier, alpha * (1 + (beta / sigma)**gamma).\n\n"
    "Args:\n"
    "    sigma: R.m.s. density contrast, positive.\n"
    "    alpha: Amplitude, positive.\n"
    "    beta: Scale, in units of sigma, positive.\n"
    "    gamma: Slope.\n\n"
    "Returns:\n"
    "    ndarray: One value per sigma."},

  {"ep_first_crossing_counts", (PyCFunction)py_sif_ep_first_crossing_counts,
    METH_VARARGS | METH_KEYWORDS,
    "ep_first_crossing_counts(radii, cov, barrier, n_paths, seed=0, collapse="
    "None, return_collapse_counts=False)"
    "\n"
    "--\n\n"
    "First-crossing counts of correlated random walks, per radius.\n\n"
    "Args:\n"
    "    radii: Smoothing radii, positive, ascending.\n"
    "    cov: Covariance between radii, packed lower triangle\n"
    "        (delta_covariance_pk).\n"
    "    barrier: Void barrier, one value per radius, positive.\n"
    "    n_paths: Number of walks.\n"
    "    seed: Random seed.\n"
    "    collapse: Collapse barrier, a number or one value per radius; None "
    "for\n"
    "        a single barrier.\n"
    "    return_collapse_counts: Also return the walks that reached collapse\n"
    "        first, per radius.\n\n"
    "Returns:\n"
    "    ndarray: Counts, one per radius; (counts, collapse_counts) with\n"
    "    return_collapse_counts."},

  {"ep_first_crossing_joint_counts",
    (PyCFunction)py_sif_ep_first_crossing_joint_counts,
    METH_VARARGS | METH_KEYWORDS,
    "ep_first_crossing_joint_counts(radii, cov, barrier, n_paths, seed=0, "
    "collapse=None)"
    "\n"
    "--\n\n"
    "All first-crossing counts of one walk ensemble.\n\n"
    "Args:\n"
    "    radii: Smoothing radii, positive, ascending.\n"
    "    cov: Covariance between radii, packed lower triangle\n"
    "        (delta_covariance_pk).\n"
    "    barrier: Void barrier, one value per radius, positive.\n"
    "    n_paths: Number of walks.\n"
    "    seed: Random seed.\n"
    "    collapse: Collapse barrier, a number or one value per radius; None "
    "for\n"
    "        a single barrier.\n\n"
    "Returns:\n"
    "    dict: Counts per radius, under 'single', 'vic' and 'cloud' (walks "
    "that\n"
    "    reached collapse first), and the same on every second radius under\n"
    "    'single_2h', 'vic_2h' and 'cloud_2h'."},

  {"ep_multiplicity_function", (PyCFunction)py_sif_ep_multiplicity_function,
    METH_VARARGS | METH_KEYWORDS,
    "ep_multiplicity_function(radii, cov, barrier, n_paths, seed=0, retur"
    "n_counts=False, collapse=None)"
    "\n"
    "--\n\n"
    "Monte Carlo excursion-set multiplicity function.\n\n"
    "Args:\n"
    "    radii: Smoothing radii, positive, ascending.\n"
    "    cov: Covariance between radii, packed lower triangle\n"
    "        (delta_covariance_pk).\n"
    "    barrier: Void barrier, one value per radius, positive.\n"
    "    n_paths: Number of walks.\n"
    "    seed: Random seed.\n"
    "    return_counts: Also return the first-crossing counts.\n"
    "    collapse: Collapse barrier, a number or one value per radius; None "
    "for\n"
    "        a single barrier.\n\n"
    "Returns:\n"
    "    ndarray: len(radii) - 1 values, one per bin between consecutive "
    "radii;\n"
    "    (values, counts) with return_counts."},

  {"ep_multiplicity_function_emu",
    (PyCFunction)py_sif_ep_multiplicity_function_emu,
    METH_VARARGS | METH_KEYWORDS,
    "ep_multiplicity_function_emu(walk, barrier, radii, collapse=None, "
    "binned=False, return_domain=False)"
    "\n"
    "--\n\n"
    "Emulated excursion-peak multiplicity function.\n\n"
    "Args:\n"
    "    walk: Walk from a VarianceKernel, kernel(pk).\n"
    "    barrier: Void barrier, one value per lattice radius, positive.\n"
    "    radii: Output radii, ascending, within the walk's lattice.\n"
    "    collapse: Collapse barrier, a number or one value per lattice "
    "radius;\n"
    "        None for a single barrier.\n"
    "    binned: Return averages over the bins between consecutive radii.\n"
    "    return_domain: Also return the domain report.\n\n"
    "Returns:\n"
    "    ndarray: len(radii) values (len(radii) - 1 if binned); (values, "
    "domain)\n"
    "    with return_domain."},

  {"size_function_vdn", (PyCFunction)py_sif_size_function_vdn,
    METH_VARARGS | METH_KEYWORDS,
    "size_function_vdn(k=None, pk=None, radii=None, delta_nl=-0.8, "
    "delta_c=1.686, units='ln_r', linearisation='b94', cosmology=None, "
    "z=None, *, "
    "multiplicity='analytic', n_paths=None, seed=0, kernel=None, "
    "walk=None)"
    "\n"
    "--\n\n"
    "Volume-conserving (Vdn) void size function.\n\n"
    "Args:\n"
    "    k: Wavenumbers, positive, ascending.\n"
    "    pk: Linear power spectrum at k.\n"
    "    radii: Eulerian void radii, positive, ascending.\n"
    "    delta_nl: Non-linear void threshold, in (-1, 0).\n"
    "    delta_c: Collapse barrier, positive.\n"
    "    units: 'ln_r' (default) for dn/dlnR, 'r' for dn/dR.\n"
    "    linearisation: Spherical-evolution mapping: 'b94' (default), 'eds'\n"
    "        or 'exact'.\n"
    "    cosmology: Dict of parameters, as for comoving_distance(); read by\n"
    "        'exact' only, which requires it.\n"
    "    z: Redshift of the voids; read by 'exact' only, which requires it.\n"
    "    multiplicity: 'analytic' (default), 'montecarlo' or 'emulator'.\n"
    "    n_paths: Number of Monte Carlo walks; required by 'montecarlo',\n"
    "        ignored otherwise.\n"
    "    seed: Monte Carlo random seed.\n"
    "    kernel: VarianceKernel with a top-hat window, in place of k; pk is\n"
    "        then at kernel.k.\n"
    "    walk: Walk from a top-hat VarianceKernel, in place of k and pk.\n"
    "\n"
    "Returns:\n"
    "    SizeFunction: One bin per radius."},

  {"size_function_evm", (PyCFunction)py_sif_size_function_evm,
    METH_VARARGS | METH_KEYWORDS,
    "size_function_evm(k=None, pk=None, radii=None, delta_nl=None, "
    "cosmology=None, units='ln_r', linearisation='b94', z=None, *, "
    "multiplicity='emulator', n_paths=None, seed=0, kernel=None, "
    "walk=None)"
    "\n"
    "--\n\n"
    "EVM void size function.\n\n"
    "Args:\n"
    "    k: Wavenumbers, positive, ascending, at least 4.\n"
    "    pk: Linear power spectrum at k, at the epoch of the voids.\n"
    "    radii: Eulerian void radii, positive, ascending.\n"
    "    delta_nl: Non-linear void threshold, in (-1, 0).\n"
    "    cosmology: Dict of parameters, with h; 'exact' needs its Omega_m\n"
    "        too.\n"
    "    units: 'ln_r' (default) for dn/dlnR, 'r' for dn/dR.\n"
    "    linearisation: Spherical-evolution mapping: 'b94' (default), 'eds'\n"
    "        or 'exact'.\n"
    "    z: Redshift of the voids; read by 'exact' only, which requires it.\n"
    "    multiplicity: 'emulator' (default) or 'montecarlo'.\n"
    "    n_paths: Number of Monte Carlo walks; required by 'montecarlo',\n"
    "        ignored otherwise.\n"
    "    seed: Monte Carlo random seed.\n"
    "    kernel: VarianceKernel with a top-hat window, in place of k; pk is\n"
    "        then at kernel.k.\n"
    "    walk: Walk from a top-hat VarianceKernel, in place of k and pk.\n"
    "\n"
    "Returns:\n"
    "    SizeFunction: One bin per radius."},

  {NULL, NULL, 0, NULL}};

static struct PyModuleDef model_module = {PyModuleDef_HEAD_INIT,
  .m_name = "pysif.model",
  .m_doc = "Theoretical predictions.\n\n"
           "Size functions from the BBKS peak statistics, the SvdW and Vdn\n"
           "excursion-set models, and the excursion-set first-crossing\n"
           "problem in both its Monte Carlo and emulated forms. Also the\n"
           "spectral moments and covariance of a model power spectrum, the\n"
           "variance kernel the emulator takes its walk from, and\n"
           "the spherical-evolution map between linear and non-linear\n"
           "density contrast.\n\n"
           "These return the same containers pysif.measure fills, so a\n"
           "prediction and a measurement can be compared directly.",
  .m_size = -1, .m_methods = model_methods};

/* The kernel and the walk it gives, which the emulator takes. */
static const struct {
  const char* name;
  PyTypeObject* type;
} MODEL_TYPES[] = {
  {"VarianceKernel", &sifVarianceKernelType},
  {"Walk", &sifWalkType},
};

/* Submodule exporter called from the parent module initialisation routing */
PyObject* py_sif_init_model(void) {
  const size_t n = sizeof(MODEL_TYPES) / sizeof(MODEL_TYPES[0]);
  for (size_t i = 0; i < n; i++)
    if (PyType_Ready(MODEL_TYPES[i].type) < 0)
      return NULL;

  PyObject* m = PyModule_Create(&model_module);
  if (!m)
    return NULL;

  for (size_t i = 0; i < n; i++) {
    if (PyModule_AddObjectRef(
          m, MODEL_TYPES[i].name, (PyObject*)MODEL_TYPES[i].type) < 0) {
      Py_DECREF(m);
      return NULL;
    }
  }
  return m;
}
