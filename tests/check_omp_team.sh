#!/bin/sh
# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

# Every parallel region of the library names its team -- SIF_OMP_TEAM, or a
# num_threads() of its own -- on the pragma's first line. Without it a region
# runs on OpenMP's default for the calling thread, not on the `threads`
# setting. Usage: check_omp_team.sh <src directory>

src="${1:?usage: check_omp_team.sh <src directory>}"
missing=$(grep -rnE '^[[:space:]]*#[[:space:]]*pragma[[:space:]]+omp[[:space:]]+parallel' \
  "$src" --include='*.c' --include='*.h' |
  grep -vE 'SIF_OMP_TEAM|num_threads[[:space:]]*\(')
if [ -n "$missing" ]; then
  echo "parallel regions without SIF_OMP_TEAM:"
  echo "$missing"
  exit 1
fi
echo "every parallel region names its team"
