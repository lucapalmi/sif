/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/core/system.h"

#include "sif/utils/logger.h"

#include "core/settings_internal.h"
#include "core/threads_internal.h"
#include "math/fft.h"

const char* sif_version(void) { return SIF_VERSION_STRING; }

bool sif_has_hdf5(void) {
#ifdef SIF_HAVE_HDF5
  return true;
#else
  return false;
#endif
}

bool sif_has_fits(void) {
#ifdef SIF_HAVE_FITS
  return true;
#else
  return false;
#endif
}

void sif_system_finalise(void) {
  /* Flush before tearing anything down: the teardown below can abort the
   * process on a broken FFTW state, and a buffered log line would be lost. */
  SIF_LOG_FLUSH();

  /* Whatever first use started; each is a no-op otherwise. The FFT state
   * first: its start read the settings. */
  sif__fft_stop();
  sif__settings_stop(); /* saves the table if anything changed */
  sif__threads_stop();
}
