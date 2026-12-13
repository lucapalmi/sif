/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "core/threads_internal.h"

#include "sif/utils/logger.h"

#ifdef _OPENMP
#  include <omp.h>
#endif

#define TAG "core.threads"

/* The ceiling read back by sif__threads_start(); 0 when it has not run. */
static uint32_t max_threads = 0;

/* OpenMP's own ceiling before the first sif__threads_start() changed it, for
 * sif__threads_stop() to put back; 0 until then. */
static int runtime_default = 0;

void sif__threads_start(uint32_t n_threads) {
#ifdef _OPENMP
  if (n_threads > 0) {
    if (runtime_default == 0)
      runtime_default = omp_get_max_threads();
    omp_set_num_threads((int)n_threads);
  }
  /* Read back rather than trusting the request: OMP_THREAD_LIMIT, a cgroup or
   * the batch scheduler may cap us below it, and every work-splitting decision
   * in the library sizes its buffers from this number. */
  max_threads = (uint32_t)omp_get_max_threads();

  /* omp_get_num_procs() counts the processors this process may run on -- the
   * affinity mask it started with, not the machine. Fewer of them than
   * threads means the threads share cores, and nothing else would say so:
   * the log shows the full thread count while the run crawls. The usual cause
   * is a parent that was pinned before it exec'd us -- a launcher that loaded
   * an OpenMP runtime with OMP_PROC_BIND set binds itself to one core, and
   * the mask is inherited -- or a cpu-bind or cgroup narrower than intended.
   * Running this way is not an error, so it is a warning. */
  const int n_procs = omp_get_num_procs();
  if (n_procs > 0 && max_threads > (uint32_t)n_procs) {
    SIF_LOG_WARNING(TAG,
      "%u threads but %d processor%s available to this process: the threads "
      "will share them. Check the CPU affinity this process inherited "
      "(taskset -p, or Cpus_allowed_list in /proc/self/status)",
      max_threads, n_procs, n_procs == 1 ? "" : "s");
  }
#else
  max_threads = 1;
  if (n_threads > 1) {
    SIF_LOG_WARNING(TAG,
      "requested %u threads, but compiled without OpenMP", n_threads);
  }
#endif
}

void sif__threads_stop(void) {
#ifdef _OPENMP
  if (runtime_default > 0)
    omp_set_num_threads(runtime_default);
#endif
  max_threads = 0;
}

int sif__threads_max(void) {
  if (max_threads > 0)
    return (int)max_threads;

  /* Not started: the runtime's own ceiling, which is what a caller that never
   * asked for anything else expects. */
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

int sif__threads_team(void) {
#ifdef _OPENMP
  return omp_get_num_threads();
#else
  return 1;
#endif
}

int sif__threads_id(void) {
#ifdef _OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}

int sif__threads_in_parallel(void) {
#ifdef _OPENMP
  return omp_in_parallel();
#else
  return 0;
#endif
}
