/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "utils/names.h"

#include <ctype.h>
#include <string.h>

#define NAME_CAP 64

/* The optimal string alignment distance. Names are short, so the full table
 * is cheap. */
size_t sif__name_distance(const char* a, const char* b) {
  size_t na = strlen(a), nb = strlen(b);
  if (na >= NAME_CAP)
    na = NAME_CAP - 1;
  if (nb >= NAME_CAP)
    nb = NAME_CAP - 1;
  char ca[NAME_CAP], cb[NAME_CAP];
  for (size_t i = 0; i < na; i++)
    ca[i] = a[i] == '-' ? '_' : (char)tolower((unsigned char)a[i]);
  for (size_t j = 0; j < nb; j++)
    cb[j] = b[j] == '-' ? '_' : (char)tolower((unsigned char)b[j]);

  size_t dist[NAME_CAP + 1][NAME_CAP + 1];
  for (size_t i = 0; i <= na; i++)
    dist[i][0] = i;
  for (size_t j = 0; j <= nb; j++)
    dist[0][j] = j;
  for (size_t i = 1; i <= na; i++) {
    for (size_t j = 1; j <= nb; j++) {
      const size_t cost = ca[i - 1] == cb[j - 1] ? 0 : 1;
      size_t best = dist[i - 1][j] + 1;
      if (dist[i][j - 1] + 1 < best)
        best = dist[i][j - 1] + 1;
      if (dist[i - 1][j - 1] + cost < best)
        best = dist[i - 1][j - 1] + cost;
      if (i > 1 && j > 1 && ca[i - 1] == cb[j - 2] && ca[i - 2] == cb[j - 1] &&
          dist[i - 2][j - 2] + 1 < best)
        best = dist[i - 2][j - 2] + 1;
      dist[i][j] = best;
    }
  }
  return dist[na][nb];
}

#undef NAME_CAP
