#!/bin/sh
# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

# sif-exodus from the outside: the command line, the configuration file and
# one run end to end. What it computes is test_finders' business; this checks
# the program around it.
#
#   test_sif_exodus.sh SIF_EXODUS DATA_DIR [SIF_INSPECT]
#
# With SIF_INSPECT, the checkpoint a run leaves is looked at with it too.

set -u

EXE=$1
DATA=$2
INSPECT=${3:-}
case $INSPECT in /*|"") ;; *) INSPECT=$PWD/$INSPECT ;; esac
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK" || exit 1

failures=0
fail() {
  echo "FAIL: $*"
  failures=$((failures + 1))
}

# Run the program, keeping its exit status and what it said on stderr.
run() {
  "$EXE" "$@" >out.txt 2>err.txt
  status=$?
}

expect_status() {
  [ "$status" -eq "$1" ] || { fail "$2: exit $status, expected $1"; cat err.txt; }
}

expect_error() {
  grep -qF -- "$1" err.txt || { fail "$2: no \"$1\" in"; cat err.txt; }
}

# The setting itself passes: the survey template's inputs do not exist here,
# so the check fails on them, but nothing is said about $1.
expect_accepted() {
  ! grep -qF -- "$1" err.txt || { fail "$2: refused"; cat err.txt; }
}

# --- the command line -----------------------------------------------------

run --version
expect_status 0 "--version"
grep -q '^sif-exodus ' out.txt || fail "--version: $(cat out.txt)"

# A build without HDF5 refuses HDF5 outputs, the template's among them; an
# .xfield has to be in the build's precision.
if grep -q 'without HDF5' out.txt; then
  HDF5=0
else
  HDF5=1
fi
if grep -q 'without FITS' out.txt; then
  FITS=0
else
  FITS=1
fi
if grep -q 'double precision' out.txt; then
  DOUBLE=1
else
  DOUBLE=0
fi

# A one-particle .xfield, which is all --check reads of it: the 64-byte
# header (magic, version 2, one particle, a box of 1000, no weights or
# velocities, the precision, no checksum, padding), then x, y, z = 0.5 in
# little-endian order.
make_xfield() {
  z4='\000\000\000\000'
  {
    printf 'XFLD\002\000\000\000\001\000\000\000\000\000\000\000'
    printf '\000\000\000\000\000\100\217\100'
    printf "$z4$z4"
    if [ "$DOUBLE" -eq 1 ]; then printf '\001\000\000\000'; else printf "$z4"; fi
    printf "$z4$z4$z4$z4$z4$z4$z4"
    for _ in 1 2 3; do
      if [ "$DOUBLE" -eq 1 ]; then
        printf '\000\000\000\000\000\000\340\077'
      else
        printf '\000\000\000\077'
      fi
    done
  } >"$1"
}

run
expect_status 2 "no CONFIG"

run --bogus x.lua
expect_status 2 "unknown option"

run -D novalue x.lua
expect_status 2 "-D without ="

# --- the template, and what --check makes of it ---------------------------

run --template
expect_status 2 "--template without a mode"
expect_error "--template takes the mode" "--template without a mode"

run --template survey
expect_status 0 "--template survey"
grep -q '^mode = "survey"' out.txt || fail "--template survey: not a survey"

run --template box
expect_status 0 "--template box"
cp out.txt template.lua
if [ "$HDF5" -eq 0 ]; then
  run --check template.lua
  expect_status 2 "an HDF5 output without HDF5"
  expect_error "built without HDF5" "an HDF5 output without HDF5"
  sed 's/voids\.h5/voids.txt/' template.lua >t.lua && mv t.lua template.lua
fi

run --check template.lua
expect_status 2 "template without its input"
expect_error "input.path: cannot open tracers.xfield" "template without its input"

make_xfield tracers.xfield
run --check template.lua
expect_status 0 "template --check"
cp out.txt resolved.lua

# The resolved configuration is a configuration, and resolves to itself.
run --check resolved.lua
expect_status 0 "resolved --check"
tail -n +2 resolved.lua >a.txt
tail -n +2 out.txt >b.txt
cmp -s a.txt b.txt || fail "resolving the resolved configuration changed it"

# The variant: always in the resolved configuration, with exodus_params only
# where it differs from the variant -- which still resolves to itself -- and
# refused as anything but one of the four. The keys it replaced are refused
# with a word on what took their place.
grep -q '^  variant = "excursion-set",$' resolved.lua ||
  fail "the variant: not in the resolved configuration"
grep -q 'exodus_params' resolved.lua && fail "exodus_params written at the variant's settings"
resolves_to_itself() {
  cp out.txt "$1"
  run --check "$1"
  tail -n +2 "$1" >a.txt
  tail -n +2 out.txt >b.txt
  cmp -s a.txt b.txt || fail "$2: resolving it again changed it"
}
sed 's/variant = "excursion-set"/variant = "lagrangian-excursion-set"/' template.lua >variant.lua
run --check variant.lua
expect_status 0 "variant --check"
grep -q '^  variant = "lagrangian-excursion-set",$' out.txt ||
  fail "variant: not in the resolved configuration"
resolves_to_itself variant_resolved.lua "variant"
sed 's/variant = "excursion-set",/variant = "lagrangian-excursion-set", exodus_params = { overlap_fraction = 0.5, ordering = "fast" },/' \
  template.lua >params.lua
run --check params.lua
expect_status 0 "exodus_params --check"
grep -q '^    overlap_fraction = 0.5,$' out.txt && grep -q '^    ordering = "fast",$' out.txt ||
  fail "exodus_params: overrides not in the resolved configuration"
grep -q 'seeds' out.txt &&
  fail "exodus_params: settings the variant fixes written as overrides"
resolves_to_itself params_resolved.lua "exodus_params"
sed 's/  variant = "excursion-set",/  exodus_params = { seeds = "minima" },/' template.lua >params_only.lua
run --check params_only.lua
expect_status 0 "exodus_params without a variant"
grep -q '^  variant = "excursion-set",$' out.txt &&
  grep -q '^    seeds = "minima",$' out.txt ||
  fail "exodus_params without a variant: not resolved from the default one"
sed 's/  variant = "excursion-set",/  exodus_params = { refine_centres = "newton" },/' template.lua >params_refine.lua
run --check params_refine.lua
expect_status 0 "exodus_params.refine_centres"
grep -q '^    refine_centres = "newton",$' out.txt ||
  fail "exodus_params.refine_centres: not in the resolved configuration"
resolves_to_itself params_refine_resolved.lua "exodus_params.refine_centres"
sed 's/  variant = "excursion-set",/  exodus_params = { refine_centres = "gaussian-grid" },/' template.lua >refine_gaussian.lua
run --check refine_gaussian.lua
expect_status 2 "refine_centres = gaussian-grid"
expect_error "finder.exodus_params.refine_centres: must be one of" "refine_centres = gaussian-grid"
sed 's/  variant = "excursion-set",/  exodus_params = { overlap_radius = "lagrangian" },/' template.lua >params_lagrangian.lua
run --check params_lagrangian.lua
expect_status 0 "exodus_params.overlap_radius"
grep -q '^    overlap_radius = "lagrangian",$' out.txt ||
  fail "exodus_params.overlap_radius: not in the resolved configuration"
resolves_to_itself params_lagrangian_resolved.lua "exodus_params.overlap_radius"
sed 's/variant = "excursion-set"/variant = "lagrangian-excursion-set"/' template.lua >variant_lagrangian.lua
run --check variant_lagrangian.lua
expect_status 0 "variant = lagrangian-excursion-set --check"
grep -q 'overlap_radius' out.txt &&
  fail "variant = lagrangian-excursion-set: its overlap radius written as an override"
resolves_to_itself variant_lagrangian_resolved.lua "variant = lagrangian-excursion-set"
sed 's/variant = "excursion-set",/variant = "excursion-set", exodus_params = { overlap_radius = "comoving" },/' template.lua >overlap_bad.lua
run --check overlap_bad.lua
expect_status 2 "overlap_radius = comoving"
expect_error "finder.exodus_params.overlap_radius: must be one of" "overlap_radius = comoving"
sed 's/variant = "excursion-set",/variant = "excursion-set", exodus_params = { overlap_type = "lagrangian" },/' template.lua >overlap_old.lua
run --check overlap_old.lua
expect_status 2 "overlap_type, renamed"
expect_error "finder.exodus_params.overlap_type: renamed: finder.exodus_params.overlap_radius" "overlap_type, renamed"
sed 's/  variant = "excursion-set",/  exodus_params = { ordering = "fast" },/' template.lua >params_fast.lua
run --check params_fast.lua
expect_status 0 "exodus_params.ordering"
grep -q '^    ordering = "fast",$' out.txt ||
  fail "exodus_params.ordering: not in the resolved configuration"
resolves_to_itself params_fast_resolved.lua "exodus_params.ordering"
sed 's/  variant = "excursion-set",/  exodus_params = { ordering = "radius", overlap_rule = "displace" },/' template.lua >radius_displace.lua
run --check radius_displace.lua
expect_status 2 "ordering = radius with displace"
expect_error 'finder.exodus_params.ordering: "radius" needs overlap_rule = "refuse"' \
  "ordering = radius with displace"
sed 's/variant = "excursion-set",/variant = "excursion-set", exodus_params = { ordering = "legacy" },/' template.lua >order_legacy.lua
run --check order_legacy.lua
expect_status 0 "ordering = legacy --check"
grep -q 'ordering' out.txt &&
  fail "ordering = legacy: the default written as an override"
sed 's/variant = "excursion-set",/variant = "excursion-set", exodus_params = { displace = true },/' template.lua >displace_old.lua
run --check displace_old.lua
expect_status 2 "displace, renamed"
expect_error "finder.exodus_params.displace: renamed: finder.exodus_params.overlap_rule = \"displace\"" "displace, renamed"
sed 's/  variant = "excursion-set",/  exodus_params = { seeds = "minima", overlap_rule = "max-volume" },/' template.lua >params_volume.lua
run --check params_volume.lua
expect_status 0 "overlap_rule = max-volume"
grep -q '^    overlap_rule = "max-volume",$' out.txt ||
  fail "overlap_rule = max-volume: not in the resolved configuration"
resolves_to_itself params_volume_resolved.lua "overlap_rule = max-volume"
sed 's/variant = "excursion-set",/variant = "excursion-set", exodus_params = { overlap_rule = "max-volume" },/' template.lua >volume_cells.lua
run --check volume_cells.lua
expect_status 2 "overlap_rule = max-volume on cells"
expect_error "finder.exodus_params.overlap_rule: \"max-volume\" needs seeds = \"minima\"" "overlap_rule = max-volume on cells"
sed 's/variant = "excursion-set",/variant = "excursion-set", exodus_params = { seeds = "minima", overlap_rule = "max-volume", overlap_fraction = 1 },/' template.lua >volume_overlap.lua
run --check volume_overlap.lua
expect_status 2 "overlap_rule = max-volume at overlap 1"
expect_error "finder.exodus_params.overlap_rule: \"max-volume\" needs overlap_fraction = 0 (got 1)" "overlap_rule = max-volume at overlap 1"
sed 's/variant = "excursion-set",/variant = "excursion-set", exodus_params = { overlap_rule = "merge" },/' template.lua >overlap_rule_bad.lua
run --check overlap_rule_bad.lua
expect_status 2 "overlap_rule = merge"
expect_error "finder.exodus_params.overlap_rule: must be one of" "overlap_rule = merge"
sed 's/variant = "excursion-set",/variant = "excursion-set", exodus_params = { ordering = "quick" },/' template.lua >ordering_bad.lua
run --check ordering_bad.lua
expect_status 2 "ordering = quick"
expect_error "finder.exodus_params.ordering: must be one of" "ordering = quick"
sed 's/  variant = "excursion-set",//' template.lua >no_variant.lua
run --check no_variant.lua
expect_status 2 "neither variant nor exodus_params"
expect_error "finder.variant: missing" "neither variant nor exodus_params"
sed 's/variant = "excursion-set"/variant = "excursion-sets"/' template.lua >variant_bad.lua
run --check variant_bad.lua
expect_status 2 "variant = excursion-sets"
expect_error "finder.variant: must be one of" "variant = excursion-sets"
sed 's/variant = "excursion-set",/variant = "excursion-set", exodus_params = { seeds = "nodes" },/' \
  template.lua >params_bad.lua
run --check params_bad.lua
expect_status 2 "seeds = nodes"
expect_error "finder.exodus_params.seeds: must be one of" "seeds = nodes"
"$EXE" --template survey >survey_template.lua 2>/dev/null
sed 's/variant = "excursion-set",/variant = "excursion-set", exodus_params = { refine_centres = "newton" },/' \
  survey_template.lua >refine_survey.lua
run --check refine_survey.lua
expect_accepted "finder.exodus_params.refine_centres" "refine_centres in a survey"

sed 's/  variant = "excursion-set",/  exodus_params = { refine_centres = "hill" },/' template.lua >refine_climb.lua
run --check refine_climb.lua
expect_status 0 "refine_centres = hill"

sed 's/  variant = "excursion-set",/  exodus_params = { seeds = "minima", refine_centres = "newton", overlap_rule = "displace" },/' template.lua >params_all.lua
run --check params_all.lua
expect_status 0 "any settings together"
grep -q '^    refine_centres = "newton",$' out.txt && grep -q '^    overlap_rule = "displace",$' out.txt ||
  fail "refine_centres, overlap_rule: not in the resolved configuration"
resolves_to_itself params_all_resolved.lua "refine_centres, overlap_rule"

sed 's/  variant = "excursion-set",/  exodus_params = { search_factor = 2, extend_reach = true },/' template.lua >params_removed.lua
run --check params_removed.lua
expect_status 2 "removed settings"
expect_error "finder.exodus_params.search_factor: removed:" "removed settings"
expect_error "finder.exodus_params.extend_reach: removed:" "removed settings"

sed 's/variant = "excursion-set",/variant = "excursion-set", exodus_params = { overlap_rule = "displace" },/' \
  survey_template.lua >displace_survey.lua
run --check displace_survey.lua
expect_accepted "finder.exodus_params.overlap_rule" "displace in a survey"

sed 's/  variant = "excursion-set",/  exodus_params = { refine_centres = true },/' template.lua >refine_bool.lua
run --check refine_bool.lua
expect_status 2 "refine_centres = true"
sed 's/variant = "excursion-set",/variant = "excursion-set", exodus_params = { seeds = "minima" },/' \
  survey_template.lua >minima_survey.lua
run --check minima_survey.lua
expect_accepted "finder.exodus_params.seeds" "seeds = minima in a survey"
sed 's/variant = "excursion-set",/variant = "excursion-set", exodus_params = { ordering = "radius" },/' \
  survey_template.lua >radius_survey.lua
run --check radius_survey.lua
expect_accepted "finder.exodus_params.ordering" "ordering = radius in a survey"
sed 's/variant = "excursion-set",/variant = "excursion-set", overlap_fraction = 0,/' \
  template.lua >overlap_old.lua
run --check overlap_old.lua
expect_status 2 "finder.overlap_fraction"
expect_error "finder.overlap_fraction: moved: set finder.variant, or finder.exodus_params.overlap_fraction" \
  "finder.overlap_fraction"

# The assignment and its deconvolution, the same way.
grep -q 'assignment\|interlace\|deconvolution' resolved.lua &&
  fail "grid options written at their defaults"
sed -e 's/assignment = "cic"/assignment = "pcs"/' \
  -e 's/interlace = false/interlace = true/' \
  -e 's/variant = "excursion-set",/variant = "excursion-set", exodus_params = { deconvolution = "aliasing" },/' \
  template.lua >grid.lua
run --check grid.lua
expect_status 0 "grid options --check"
grep -q 'assignment = "pcs", interlace = true }$' out.txt ||
  fail "grid options: not in the resolved configuration"
grep -q '^    deconvolution = "aliasing",' out.txt ||
  fail "deconvolution: not in the resolved configuration"
resolves_to_itself grid_resolved.lua "grid options"
sed 's/assignment = "cic"/assignment = "sph"/' template.lua >grid_bad.lua
run --check grid_bad.lua
expect_status 2 "assignment = sph"
expect_error "grid.assignment: must be one of" "assignment = sph"
sed 's/variant = "excursion-set",/variant = "excursion-set", exodus_params = { deconvolution = "partial" },/' \
  template.lua >grid_bad.lua
run --check grid_bad.lua
expect_status 2 "deconvolution = partial"
expect_error "finder.exodus_params.deconvolution: must be one of" "deconvolution = partial"

# --- mistakes -------------------------------------------------------------

cat >typos.lua <<'EOF'
mode = "box"
input = "tracers.xfield"
gird = { n_cells = 64 }
finder = { radii = { 1, 2 }, treshold = -0.7 }
output = "voids.txt"
EOF
run --check typos.lua
expect_status 2 "typos"
expect_error "gird: is not a section (did you mean grid?)" "typos"
expect_error "finder.treshold: unknown key (did you mean threshold?)" "typos"
expect_error "finder.threshold: missing" "typos"

# A key an older sif-exodus took is told apart from a typo.
cat >units.lua <<'EOF'
mode = "box"
input = "tracers.xfield"
finder = { radii = { 1, 2 }, radii_units = "mps", threshold = -0.7, variant = "excursion-set" }
output = "voids.txt"
EOF
run --check units.lua
expect_status 2 "a removed key"
expect_error "finder.radii_units: removed: radii are in the positions' own" \
  "a removed key"
if grep -q "unknown key" err.txt; then
  fail "a removed key reported as unknown"
fi

echo 'io.open("x", "w")' >sandbox.lua
run --check sandbox.lua
expect_status 2 "io in the sandbox"
[ ! -e x ] || fail "the sandbox let a file be created"

echo 'os.execute("touch y")' >sandbox.lua
run --check sandbox.lua
expect_status 2 "os.execute in the sandbox"
[ ! -e y ] || fail "the sandbox let a command run"

echo 'finder = { radii = ladder(10, 5, 0.05) }' >helper.lua
run --check helper.lua
expect_status 2 "a helper's argument check"
expect_error "helper.lua:1: bad argument #2 to 'ladder'" "a helper's argument check"

run -D input=x --check template.lua
expect_status 2 "-D naming a section"

# --- a run --------------------------------------------------------------

# The legacy binary GADGET fixture: 100 type-1 particles in a 10 Mpc/h box,
# found with -D the way a batch job would.
cat >run.lua <<EOF
mode = "box"
input = {
  path = "$DATA/gadget/f1_legacy/snap_005",
  format = "gadget",
  snapformat = 1,
  ptype = tonumber(ptype),
  length = "kpc",
}
grid = { n_cells = 16 }
finder = { radii = { 2, 1.5 }, threshold = -0.7, variant = "excursion-set" }
output = "voids.txt"
settings = { log_level = "warning" }
EOF
run -D ptype=1 run.lua
expect_status 0 "a run"
[ -s voids.txt ] || fail "a run: no catalogue written"

# Run again over the catalogue just written: said, and done.
cp voids.txt previous.txt
run -D ptype=1 --check run.lua
expect_status 0 "--check over an existing output"
expect_error "voids.txt exists, and will be replaced" "an existing output"
expect_error "memory: about" "the memory estimate"
expect_error "input: 100 unweighted tracers, box 10" "what the header says"

# A run that fails leaves an existing output as it was, and nothing beside
# it: the finder refuses a radius too large for the box only once the data
# is read, so the pre-flight check has to be the one catching it here.
sed 's/radii = { 2, 1.5 }/radii = { 9, 1.5 }/' run.lua >toobig.lua
run -D ptype=1 toobig.lua
expect_status 2 "a radius wider than the box"
expect_error "needs a search sphere wider than the box" "a radius wider than the box"
cmp -s voids.txt previous.txt || fail "a refused run changed the output"
ls voids.txt.tmp.* >/dev/null 2>&1 && fail "a refused run left a temporary"

run -D ptype=4 --check run.lua
expect_status 2 "a type the snapshot does not have"
expect_error "has no particles of type 4" "a type the snapshot does not have"

# --- any HDF5 file ----------------------------------------------------------

# The HDF5 GADGET fixture holds the particles of the binary one: read as a
# plain HDF5 file, through its datasets, it gives the same voids.
cat >h5.lua <<EOF
mode = "box"
input = {
  path = "$DATA/gadget/hdf5_legacy/snap_005.hdf5",
  format = "hdf5",
  box_length = 10,
  columns = {
    x = "ParticleType1/Coordinates[0]",
    y = "ParticleType1/Coordinates[1]",
    z = "ParticleType1/Coordinates[2]",
  },
  length_scale = 1e-3,
}
grid = { n_cells = 16 }
finder = { radii = { 2, 1.5 }, threshold = -0.7, variant = "excursion-set" }
output = "h5_voids.txt"
settings = { log_level = "warning" }
EOF
if [ "$HDF5" -eq 1 ]; then
  run h5.lua
  expect_status 0 "an HDF5 run"
  sed 's/voids.txt/gadget_voids.txt/' run.lua >gadget.lua
  run -D ptype=1 gadget.lua
  grep -v '^#' h5_voids.txt >a.txt
  grep -v '^#' gadget_voids.txt >b.txt
  [ -s a.txt ] && cmp -s a.txt b.txt ||
    fail "the snapshot read as plain HDF5 gave other voids than as GADGET"

  run --check h5.lua
  expect_status 0 "HDF5 --check"
  cp out.txt h5_resolved.lua
  run --check h5_resolved.lua
  tail -n +2 h5_resolved.lua >a.txt
  tail -n +2 out.txt >b.txt
  cmp -s a.txt b.txt || fail "resolving a resolved HDF5 configuration changed it"
fi

cat >h5_bad.lua <<EOF
mode = "box"
input = { path = "$DATA/gadget/hdf5_legacy/snap_005.hdf5", format = "hdf5",
  box_length = 10 }
finder = { radii = { 1 }, threshold = -0.7, variant = "excursion-set" }
output = "voids.txt"
EOF
run --check h5_bad.lua
expect_status 2 "an hdf5 input without datasets"
expect_error "input.columns: missing" "an hdf5 input without datasets"

# --- a FITS catalogue ------------------------------------------------------

# The FITS fixture: 100 rows, whole and split over two files. Its columns
# are no survey's, only numbers to read: POS is a vector column, and the
# weight an expression over two others.
cat >fits.lua <<EOF
mode = "box"
input = {
  path = { "$DATA/fits/part_a.fits", "$DATA/fits/part_b.fits" },
  box_length = 400,
  columns = { x = "POS[1]", y = "RA", z = "POS[3]", w = "W1 * W2" },
  where = "Z < 0.5",
}
grid = { n_cells = 16 }
finder = { radii = { 80, 60 }, threshold = -0.7, variant = "excursion-set" }
output = "fits_voids.txt"
settings = { log_level = "warning" }
EOF
if [ "$FITS" -eq 1 ]; then
  run fits.lua
  expect_status 0 "a FITS run"
  [ -s fits_voids.txt ] || fail "a FITS run: no catalogue written"

  # The two halves are the whole catalogue: the same voids from either.
  sed "s|{ \"$DATA/fits/part_a.fits\", \"$DATA/fits/part_b.fits\" }|\"$DATA/fits/catalogue.fits\"|; s|fits_voids|whole_voids|" \
    fits.lua >whole.lua
  run whole.lua
  expect_status 0 "a FITS run on the whole file"
  # The voids, not the header: that records which files were read.
  grep -v '^#' fits_voids.txt >a.txt
  grep -v '^#' whole_voids.txt >b.txt
  cmp -s a.txt b.txt ||
    fail "the halves and the whole file gave different catalogues"
  grep -q '^#finder="exodus"' fits_voids.txt ||
    fail "an ASCII catalogue does not record the run's settings"

  run --check fits.lua
  expect_status 0 "FITS --check"
  cp out.txt fits_resolved.lua
  run --check fits_resolved.lua
  tail -n +2 fits_resolved.lua >a.txt
  tail -n +2 out.txt >b.txt
  cmp -s a.txt b.txt || fail "resolving a resolved FITS configuration changed it"

  # A FITS catalogue out, with the run's settings in its primary header.
  sed "s|fits_voids.txt|fits_voids.fits|" fits.lua >fits_out.lua
  run fits_out.lua
  expect_status 0 "a FITS output"
  grep -aq "CATALOGUE" fits_voids.fits || fail "a FITS output: no CATALOGUE table"
  grep -aq "HIERARCH OVERLAP_FRACTION" fits_voids.fits ||
    fail "a FITS output: the settings are not in the header"
  run --check fits_out.lua
  grep -q 'format = "fits"' out.txt || fail "a FITS output: not resolved as fits"

  sed "s|part_b.fits|no_such_part.fits|" fits.lua >missing.lua
  run --check missing.lua
  expect_status 2 "a missing FITS file"
  expect_error "no_such_part.fits cannot be read as a FITS file" "a missing FITS file"
else
  run --check fits.lua
  expect_status 2 "FITS without cfitsio"
  expect_error "built without FITS support" "FITS without cfitsio"
fi

# Mistakes a FITS configuration can make, found whatever the build.
cat >fits_bad.lua <<EOF
mode = "box"
input = {
  path = "$DATA/fits/catalogue.fits",
  columns = { x = "RA", y = "DEC", vx = "RA" },
  delimiter = ",",
}
finder = { radii = { 1 }, threshold = -0.7, variant = "excursion-set" }
output = "voids.txt"
EOF
run --check fits_bad.lua
expect_status 2 "FITS mistakes"
expect_error "input.columns.vx: velocities are not read" "FITS mistakes"
expect_error "input.columns.z: missing" "FITS mistakes"
expect_error "input.delimiter: a setting of ascii files, and this is fits" \
  "FITS mistakes"
expect_error "input.box_length: missing" "FITS mistakes"

cat >list_bad.lua <<EOF
mode = "box"
input = {
  path = { "a", "b" },
  format = "gadget",
}
finder = { radii = { 1 }, threshold = -0.7, variant = "excursion-set" }
output = "voids.txt"
EOF
run --check list_bad.lua
expect_status 2 "a list of files for GADGET"
expect_error "input.path: a list of files, which only the fits and hdf5 formats" \
  "a list of files for GADGET"

# --- the mode --------------------------------------------------------------

cat >nomode.lua <<'EOF'
input = "tracers.xfield"
finder = { radii = { 1 }, threshold = -0.7, variant = "excursion-set" }
output = "voids.txt"
EOF
run --check nomode.lua
expect_status 2 "no mode"
expect_error 'mode: missing: mode = "box"' "no mode"

# A key of the other mode is named as such.
cat >crossed.lua <<'EOF'
mode = "box"
input = { path = "tracers.xfield", random = "r.xfield" }
mesh = { n_cells_data = 16 }
finder = { radii = { 1 }, threshold = -0.7, variant = "excursion-set" }
output = "voids.txt"
EOF
run --check crossed.lua
expect_status 2 "survey keys in a box"
expect_error 'input.random: a setting of mode = "survey"' "survey keys in a box"
expect_error 'mesh.n_cells_data: a setting of mode = "survey"' "survey keys in a box"

# --- a survey ---------------------------------------------------------------

# A patch of sky, 40 by 30 degrees at redshift 0.1 to 0.2, uniformly filled:
# data and randoms alike, five times as many randoms. awk's generator makes
# it; the voids are whatever it gives, only their shape is checked.
sky_points() {
  awk -v n="$1" -v seed="$2" 'BEGIN {
    srand(seed); pi = atan2(0, -1); top = sin(30 * pi / 180)
    for (i = 0; i < n; i++) {
      s = top * rand()
      printf "%.6f %.6f %.6f\n", 150 + 40 * rand(),
        atan2(s, sqrt(1 - s * s)) * 180 / pi, 0.1 + 0.1 * rand()
    }
  }'
}
sky_points 3000 1 >sky_data.txt
sky_points 15000 2 >sky_randoms.txt

cat >survey.lua <<'EOF'
mode = "survey"
input = {
  cosmology = { Omega_m = 0.31 },
  data = { path = "sky_data.txt", format = "ascii" },
  random = { path = "sky_randoms.txt", format = "ascii" },
}
finder = { radii = { 45, 35 }, threshold = -0.7, variant = "excursion-set" }
output = "survey_voids.txt"
settings = { log_level = "warning" }
EOF
run survey.lua
expect_status 0 "a survey"
grep -q '^#mode="survey"' survey_voids.txt ||
  fail "a survey: the catalogue does not record its mode"
grep -q '^#ra dec z r footprint footprint_shell r_error$' survey_voids.txt ||
  fail "a survey on the sky: the voids are not on the sky, with footprints"

run --check survey.lua
expect_status 0 "survey --check"
expect_error "data: 3000 unweighted tracers; randoms: 15000" "survey --check"
expect_error "memory: about" "survey --check"
grep -q 'coordinates = "sky"' out.txt || fail "a survey: sky is not the default"
cp out.txt survey_resolved.lua
run --check survey_resolved.lua
tail -n +2 survey_resolved.lua >a.txt
tail -n +2 out.txt >b.txt
cmp -s a.txt b.txt || fail "resolving a resolved survey configuration changed it"

# A survey in Cartesian coordinates: positions in, positions out, and no
# cosmology. The patch's numbers, read as positions, make a slab.
awk '{ print $1 - 150, 10 * $2, 1000 * $3 }' sky_data.txt >xyz_data.txt
awk '{ print $1 - 150, 10 * $2, 1000 * $3 }' sky_randoms.txt >xyz_randoms.txt
cat >cartesian.lua <<'EOF'
mode = "survey"
input = {
  coordinates = "cartesian",
  data = { path = "xyz_data.txt", format = "ascii", columns = "x y z" },
  random = { path = "xyz_randoms.txt", format = "ascii", columns = "x y z" },
}
mesh = { n_cells_data = 16, n_cells_random = 20 }
finder = { radii = { 25, 20 }, threshold = -0.7, variant = "excursion-set" }
output = "cartesian_voids.txt"
settings = { log_level = "warning" }
EOF
run cartesian.lua
expect_status 0 "a Cartesian survey"
grep -q '^#cx cy cz r footprint footprint_shell r_error$' cartesian_voids.txt ||
  fail "a Cartesian survey: the voids are not in Cartesian coordinates"
grep -q '^#random_mesh_n_cells=20$' cartesian_voids.txt ||
  fail "a Cartesian survey: mesh.n_cells_random was not used"

# A mesh coarser than the search sphere breaks the padding the box has.
sed 's/n_cells_data = 16/n_cells_data = 4/' cartesian.lua >coarse.lua
run coarse.lua
expect_status 1 "a mesh too coarse for the survey box"
expect_error "mesh.n_cells_data = 4 makes cells of" "a mesh too coarse for the survey box"
run --check coarse.lua
expect_status 2 "--check: a mesh too coarse for the survey box"
expect_error "mesh.n_cells_data = 4 makes cells of" "a mesh too coarse for the survey box"

# The slab is no lightcone around the origin, so its volume is not
# measurable from the randoms, and they say so; given, it is taken as it is,
# and nothing is measured.
run --check cartesian.lua
expect_error "radial range differs across the sky" "a slab measured"
awk '/^mesh = /{ print "input.footprint_volume = 2.5e6" } { print }' \
  cartesian.lua >given.lua
run --check given.lua
expect_status 0 "a given footprint volume"
expect_error "footprint: 2.5e+06 (Mpc/h)^3 (as given)" "a given footprint volume"
if grep -q "radial range differs" err.txt; then
  fail "a given footprint volume was measured anyway"
fi
grep -q "footprint_volume = 2500000" out.txt ||
  fail "a given footprint volume is missing from the resolved configuration"

# finder.radii_errors, as in a box: the same voids, without the column.
sed 's/^finder = {/finder = { radii_errors = false,/; s/cartesian_voids/bare_voids/' \
  cartesian.lua >survey_bare.lua
run survey_bare.lua
expect_status 0 "a survey without radii_errors"
grep -q '^#cx cy cz r footprint footprint_shell$' bare_voids.txt ||
  fail "radii_errors = false in a survey: a column more"
grep -v '^#' cartesian_voids.txt | cut -d ' ' -f 1-6 >with.txt
grep -v '^#' bare_voids.txt >without.txt
cmp -s with.txt without.txt || fail "radii_errors changed the survey's voids"

# The observer: Cartesian only, three finite numbers, and kept.
awk '/^mesh = /{ print "input.observer = { 1, 2, 3 }" } { print }' \
  cartesian.lua >observer.lua
run --check observer.lua
expect_status 0 "an observer"
grep -q "observer = { 1, 2, 3 }" out.txt ||
  fail "the observer is missing from the resolved configuration"
awk '/^mesh = /{ print "input.observer = { 1, 2 }" } { print }' \
  cartesian.lua >observer_bad.lua
run --check observer_bad.lua
expect_status 2 "an observer of two numbers"
expect_error "input.observer: must be three numbers" "an observer of two numbers"
awk '/^finder = /{ print "input.observer = { 1, 2, 3 }" } { print }' \
  survey.lua >observer_sky.lua
run --check observer_sky.lua
expect_status 2 "an observer on the sky"
expect_error "input.observer: not used: sky coordinates put the observer" \
  "an observer on the sky"
awk '/^mesh = /{ print "input.footprint_volume = -1" } { print }' \
  cartesian.lua >volume_bad.lua
run --check volume_bad.lua
expect_status 2 "a negative footprint volume"
expect_error "input.footprint_volume: must be positive, got -1" \
  "a negative footprint volume"

# A grid coarser than the smallest radius, which the survey box does not
# allow for: refused before the run, by the run and by --check alike.
awk '/^mesh = /{ print "grid = { n_cells = 8 }" } { print }' cartesian.lua \
  >coarse_grid.lua
run coarse_grid.lua
expect_status 1 "a grid too coarse for the survey box"
expect_error "grid.n_cells = 8: cells of" "a grid too coarse for the survey box"
run --check coarse_grid.lua
expect_status 2 "--check: a grid too coarse for the survey box"
expect_error "grid.n_cells = 8: cells of" "a grid too coarse for the survey box"

# What a survey configuration can get wrong.
cat >survey_bad.lua <<'EOF'
mode = "survey"
input = {
  path = "sky_data.txt",
  box_length = 100,
  data = { path = "sky_data.txt", format = "ascii", columns = "x y z" },
  random = { path = "r.xfield" },
}
mesh = { n_cells = 16 }
finder = { radii = { 40 }, threshold = -0.7, variant = "excursion-set" }
output = "voids.txt"
EOF
run --check survey_bad.lua
expect_status 2 "survey mistakes"
expect_error 'input.box_length: a setting of mode = "box"' "survey mistakes"
expect_error "input.path: a survey reads two inputs" "survey mistakes"
expect_error 'mesh.n_cells: a setting of mode = "box"' "survey mistakes"
expect_error "input.cosmology: missing" "survey mistakes"
expect_error 'input.coordinates is "sky": read ra dec z' "survey mistakes"
expect_error "input.random.format: xfield files hold positions" "survey mistakes"

cat >box_sky.lua <<'EOF'
mode = "box"
input = { path = "d.txt", format = "ascii", box_length = 10,
  columns = "ra dec z" }
finder = { radii = { 4 }, threshold = -0.7, variant = "excursion-set" }
output = "voids.txt"
EOF
run --check box_sky.lua
expect_status 2 "sky coordinates in a box"
expect_error "which only a survey does" "sky coordinates in a box"

# --- data files are sif-inspect's ------------------------------------------

printf 'x y z\n1 2 3\n4 5\n7 8 abc\n1,2,3\n' >bad.txt
run --check bad.txt
expect_status 2 "--check a data file"
expect_error "not a configuration? sif-inspect checks data files" \
  "--check a data file"
run --check --columns "x y z" bad.txt
expect_status 2 "--columns"
expect_error "data files are checked by sif-inspect now" "--columns"
run --deep template.lua
expect_status 2 "--deep without --check"

# A configuration with --deep reads its input, every row of it.
cat >deep.lua <<'EOF'
mode = "box"
input = { path = "bad.txt", format = "ascii", columns = "x y z",
  skip_header = 1, box_length = 10 }
finder = { radii = { 2 }, threshold = -0.7, variant = "excursion-set" }
output = "voids.txt"
EOF
run --check deep.lua
expect_status 0 "a configuration without --deep does not read its input"
run --check --deep deep.lua
expect_status 2 "a configuration with --deep"
expect_error "bad.txt:3: 2 columns, format 'x y z' needs 3" "--deep, row 3"
expect_error "bad.txt:4: column 3 (z): 'abc' is not a number" "--deep, row 4"

# A tracer past the box means a wrong box_length or unit: the check says so
# and the run stops, rather than folding it in. One on the face is rounding.
awk 'BEGIN { srand(3); for (i = 0; i < 2000; i++)
  print 10 * rand(), 10 * rand(), 10 * rand(); print "10 5 5" }' >face.txt
{ cat face.txt; echo "12 5 5"; } >past.txt
for f in face past; do
  cat >$f.lua <<EOF
mode = "box"
input = { path = "$f.txt", format = "ascii", columns = "x y z",
  box_length = 10 }
grid = { n_cells = 16 }
finder = { radii = { 2 }, threshold = -0.7, variant = "excursion-set" }
output = "$f.voids"
EOF
done
run --check --deep face.lua
expect_status 0 "--deep, a tracer on the face"
run face.lua
expect_status 0 "a tracer on the face"
run --check --deep past.lua
expect_status 2 "--deep, a tracer past the box"
expect_error "1 of 2002 tracers outside the box [0, 10)" "--deep, past the box"
run past.lua
[ "$status" -ne 0 ] || fail "a tracer past the box: the run went on"
expect_error "1 of 2002 particles outside the box [0, 10)" "past the box"
[ ! -e past.voids ] || fail "a tracer past the box: a catalogue was written"

# --- checkpoints and prior catalogues ----------------------------------------

# A box with three spheres emptied out of it, so that there are voids at
# several rungs: awk's generator again, rejecting what falls in a hole.
awk 'BEGIN {
  srand(7); n = 0
  while (n < 30000) {
    x = 100 * rand(); y = 100 * rand(); z = 100 * rand()
    if ((x-25)^2 + (y-25)^2 + (z-25)^2 < 225 ||
        (x-70)^2 + (y-40)^2 + (z-60)^2 < 144 ||
        (x-40)^2 + (y-75)^2 + (z-80)^2 < 81) continue
    printf "%.5f %.5f %.5f\n", x, y, z; n++
  }
}' >holes.txt
cat >holes.lua <<'EOF'
mode = "box"
input = { path = "holes.txt", format = "ascii", box_length = 100 }
grid = { n_cells = 32 }
finder = {
  radii = radii == "large" and { 15, 12 } or radii == "small" and { 10, 8 }
    or { 15, 12, 10, 8 },
  threshold = -0.7,
  variant = variant or "excursion-set",
}
output = out or "holes_full.txt"
prior = from
settings = { log_level = "warning" }
EOF
voids() { grep -v '^#' "$1"; }

run holes.lua
expect_status 0 "the reference run"
[ ! -e holes_full.txt.ckpt ] || fail "a completed run left its checkpoint"
[ "$(voids holes_full.txt | wc -l)" -ge 3 ] || fail "the reference run: too few voids"

# The large radii, then the small ones from there: the single run's voids.
run -D radii=large -D out=holes_large.txt holes.lua
expect_status 0 "the large radii"
run -D radii=small -D out=holes_ext.txt -D from=holes_large.txt holes.lua
expect_status 0 "the small radii, from the large"
voids holes_full.txt >a.txt
voids holes_ext.txt >b.txt
cmp -s a.txt b.txt || fail "large then small radii differ from one run"
grep -q '^#prior="holes_large.txt"$' holes_ext.txt &&
  grep -q '^#n_prior=' holes_ext.txt ||
  fail "an extended catalogue does not record its prior"

# finder.radii_errors: measured unless turned off, for the same voids.
grep -q '^#cx cy cz r r_error$' holes_full.txt || fail "no r_error column"
sed 's/^  variant = variant or "excursion-set",$/&\
  radii_errors = false,/' holes.lua >holes_bare.lua
run -D out=holes_bare.txt holes_bare.lua
expect_status 0 "radii_errors = false"
grep -q '^#cx cy cz r$' holes_bare.txt || fail "radii_errors = false: a column more"
voids holes_full.txt | cut -d ' ' -f 1-4 >with.txt
voids holes_bare.txt >without.txt
cmp -s with.txt without.txt || fail "radii_errors changed the voids"
run --check holes_bare.lua
grep -q '^  radii_errors = false,$' out.txt ||
  fail "radii_errors is missing from the resolved configuration"

# finder.save_memory: the same voids, and nothing left in the scratch
# directory.
sed 's/^  variant = variant or "excursion-set",$/&\
  save_memory = true,/' holes.lua >holes_lean.lua
grep -q '^  save_memory = true,$' holes_lean.lua || fail "holes_lean.lua: not edited"
SIF_SCRATCH_DIRECTORY="$PWD/lean_scratch"
export SIF_SCRATCH_DIRECTORY
run -D out=holes_lean.txt holes_lean.lua
unset SIF_SCRATCH_DIRECTORY
expect_status 0 "save_memory"
voids holes_lean.txt >b.txt
cmp -s a.txt b.txt || fail "save_memory changed the catalogue"
rmdir lean_scratch || fail "save_memory left its scratch file behind"

# The same through the script's own settings table, which the resolved
# configuration repeats; a key that is not a setting is the script's error.
cp holes_lean.lua holes_set.lua
echo 'settings = { log_level = "warning", scratch_directory = "set_scratch",
  fft_tuning_max_gib = 4 }' >>holes_set.lua
run -D out=holes_set.txt holes_set.lua
expect_status 0 "save_memory, scratch directory from settings"
voids holes_set.txt >b.txt
cmp -s a.txt b.txt || fail "settings: save_memory changed the catalogue"
rmdir set_scratch || fail "settings.scratch_directory was not the one used"
run --check holes_set.lua
grep -q '^  scratch_directory = "set_scratch",$' out.txt ||
  fail "--check does not repeat the settings"

echo 'settings = { scrach_directory = "x" }' >>holes_set.lua
run --check holes_set.lua
expect_status 2 "a misspelt setting"
expect_error "settings.scrach_directory: not a setting; did you mean scratch_directory?" "a misspelt setting"

run -D from=missing.txt --check holes.lua
expect_status 2 "a prior that is not there"
expect_error "prior.path: cannot open missing.txt" "a prior that is not there"

# A catalogue that cannot be written keeps the checkpoint, which --check
# reads and the same command, given somewhere to write, finishes from.
mkdir blocked.txt
run -D out=blocked.txt holes.lua
expect_status 1 "an output that cannot be written"
expect_error "blocked.txt.ckpt: kept" "an output that cannot be written"
[ -e blocked.txt.ckpt ] || fail "a run that could not write lost its checkpoint"

if [ -n "${INSPECT:-}" ]; then
  "$INSPECT" blocked.txt.ckpt >out.txt 2>err.txt
  status=$?
  expect_status 0 "sif-inspect on a checkpoint"
  grep -q '^  rungs_done  *4$' out.txt ||
    fail "sif-inspect on a checkpoint: $(cat out.txt)"
  grep -q '^  threshold  *-0.7$' out.txt ||
    fail "sif-inspect on a checkpoint: threshold"
  "$INSPECT" --check blocked.txt.ckpt >out.txt 2>err.txt
  status=$?
  expect_status 0 "sif-inspect --check on a checkpoint"
  grep -q '^result    sound$' out.txt ||
    fail "sif-inspect --check on a checkpoint: $(cat out.txt)"
  # A flipped bit in the voids: the checksum a resume would refuse.
  cp blocked.txt.ckpt flipped.ckpt
  size=$(wc -c <flipped.ckpt)
  printf '\377' | dd of=flipped.ckpt bs=1 seek=$((size - 2)) conv=notrunc 2>/dev/null
  "$INSPECT" --check flipped.ckpt >out.txt 2>err.txt
  status=$?
  expect_status 2 "sif-inspect --check on a damaged checkpoint"
  grep -q 'corrupt: checksum' out.txt ||
    fail "sif-inspect --check on a damaged checkpoint: $(cat out.txt)"
fi

run -D out=blocked.txt --check holes.lua
expect_status 0 "--check with a checkpoint to resume"
expect_error "blocked.txt.ckpt exists: the run resumes from it, with 4 of 4" \
  "--check with a checkpoint to resume"

sed 's/threshold = -0.7/threshold = -0.6/' holes.lua >holes6.lua
run -D out=blocked.txt holes6.lua
expect_status 2 "another run's checkpoint"
expect_error "is not this run's: threshold -0.7 (this run's: -0.6)" \
  "another run's checkpoint"
sed 's/n_cells = 32 }/n_cells = 32, assignment = "tsc" }/' holes.lua >holes_tsc.lua
run -D out=blocked.txt holes_tsc.lua
expect_status 2 "a checkpoint of another assignment"
expect_error "is not this run's: grid assigned with cic (this run's: tsc)" \
  "a checkpoint of another assignment"
sed 's/threshold = -0.7,/threshold = -0.7, exodus_params = { deconvolution = "aliasing" },/' \
  holes.lua >holes_alias.lua
run -D out=blocked.txt holes_alias.lua
expect_status 2 "a checkpoint of another deconvolution"
expect_error "is not this run's: window deconvolution full (this run's: aliasing)" \
  "a checkpoint of another deconvolution"

run -D out=holes_resumed.txt --checkpoint blocked.txt.ckpt holes.lua
expect_status 0 "resumed from the checkpoint"
voids holes_resumed.txt >b.txt
cmp -s a.txt b.txt || fail "the resumed run differs from the reference"
[ ! -e blocked.txt.ckpt ] || fail "a resumed run left its checkpoint"
rmdir blocked.txt

# Another assignment, end to end, recorded with the voids.
run -D out=holes_tsc.txt holes_tsc.lua
expect_status 0 "a TSC grid"
grep -q '^#grid_assignment="tsc"$' holes_tsc.txt &&
  grep -q '^#grid_interlace=0$' holes_tsc.txt &&
  grep -q '^#deconvolution="full"$' holes_tsc.txt ||
  fail "a TSC grid: the assignment is not recorded"
[ "$(voids holes_tsc.txt | wc -l)" -ge 3 ] || fail "a TSC grid: too few voids"

# Minima with displacement, end to end, recorded with the voids.
sed 's/threshold = -0.7,/threshold = -0.7, exodus_params = { seeds = "minima", overlap_rule = "displace", overlap_fraction = 1 },/' \
  holes.lua >holes_minima.lua
run -D out=holes_minima.txt holes_minima.lua
expect_status 0 "minima with displacement"
grep -q '^#seeds="minima"$' holes_minima.txt &&
  grep -q '^#overlap_fraction=1.0$' holes_minima.txt ||
  fail "minima with displacement: the settings are not recorded"
[ "$(voids holes_minima.txt | wc -l)" -ge 3 ] ||
  fail "minima with displacement: too few voids"

# Lagrangian overlap: the variant, and the same thing asked of the settings.
run -D out=holes_lag.txt -D variant=lagrangian-excursion-set holes.lua
expect_status 0 "variant = lagrangian-excursion-set"
grep -q '^#variant="lagrangian-excursion-set"$' holes_lag.txt &&
  grep -q '^#overlap_radius="lagrangian"$' holes_lag.txt ||
  fail "variant = lagrangian-excursion-set: its settings are not recorded"
[ "$(voids holes_lag.txt | wc -l)" -ge 3 ] ||
  fail "variant = lagrangian-excursion-set: too few voids"

# The fast order: recorded, and the same voids on this field.
sed 's/threshold = -0.7,/threshold = -0.7, exodus_params = { ordering = "fast" },/' \
  holes.lua >holes_fast.lua
run -D out=holes_fast.txt holes_fast.lua
expect_status 0 "ordering = fast"
grep -q '^#ordering="fast"$' holes_fast.txt ||
  fail "ordering = fast: not recorded"
[ "$(voids holes_fast.txt | wc -l)" -ge 3 ] ||
  fail "ordering = fast: too few voids"

# The radius order, end to end, recorded with the voids.
sed 's/threshold = -0.7,/threshold = -0.7, exodus_params = { ordering = "radius" },/' \
  holes.lua >holes_radius.lua
run -D out=holes_radius.txt holes_radius.lua
expect_status 0 "ordering = radius"
grep -q '^#ordering="radius"$' holes_radius.txt ||
  fail "ordering = radius: not recorded"
[ "$(voids holes_radius.txt | wc -l)" -ge 3 ] ||
  fail "ordering = radius: too few voids"

run -D out=nock.txt --no-checkpoint --check holes.lua
expect_status 0 "--no-checkpoint"
grep -q '^  checkpoint = false,$' out.txt || fail "--no-checkpoint: not resolved"
run --checkpoint a.ckpt --no-checkpoint holes.lua
expect_status 2 "--checkpoint with --no-checkpoint"

# On the sky: a prior written on the sky is taken off it with the run's
# cosmology and goes back out as it came. Not compared with one run over the
# whole ladder, as the box is: a survey's padded box and grid are sized from
# the ladder's ends, so the two sessions are not searched on the same grid.
for part in large small; do
  case $part in
    large) radii="35, 30"; extra="" ;;
    small) radii="26"; extra='prior = "sky_large.txt"' ;;
  esac
  sed "s/radii = { 45, 35 }/radii = { $radii }/; s/survey_voids.txt/sky_$part.txt/" \
    survey.lua >sky_$part.lua
  echo "$extra" >>sky_$part.lua
  run sky_$part.lua
  expect_status 0 "a survey on the sky, $part radii"
done
n_large=$(voids sky_large.txt | wc -l)
[ "$n_large" -gt 0 ] || fail "a survey on the sky: no voids at the large radii"
voids sky_large.txt | cut -d' ' -f1-4 >a.txt
voids sky_small.txt | head -n "$n_large" | cut -d' ' -f1-4 >b.txt
cmp -s a.txt b.txt || fail "the prior's voids did not come back as they went in"
[ "$(voids sky_small.txt | wc -l)" -gt "$n_large" ] ||
  fail "a survey extended from the sky added no voids"

# --- the log in a file ---------------------------------------------------------

cat >logged.lua <<'EOF'
mode = "box"
input = { path = inp or "holes.txt", format = "ascii", box_length = 100 }
grid = { n_cells = 32 }
finder = { radii = { 15, 12 }, threshold = -0.7, variant = "excursion-set",
  checkpoint = false }
output = "logged.txt"
log_file = "logged.log"
settings = { log_level = "info" }
EOF

# The whole log goes to the file, each message timed -- a block's
# entries, indented, follow its heading; the terminal is told where.
run logged.lua
expect_status 0 "a run logging to a file"
expect_error "logging to logged.log" "a run logging to a file"
[ -s logged.log ] || fail "the log file is empty or missing"
untimed=$(grep -cvE '^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3} \[(TRACE|DEBUG|INFO|WARNING|ERROR)\] |^    ' logged.log)
[ "$untimed" -eq 0 ] || fail "$untimed log line(s) without the time: $(head -3 logged.log)"
grep -q '\[INFO\] finder.exodus: ' logged.log || fail "the finder's lines are not in the log"
grep -q '\[INFO\]' err.txt out.txt && fail "the log also went to the terminal"

# Appended to, not replaced; --log-file wins over log_file.
n_before=$(wc -l <logged.log)
run --log-file other.log logged.lua
expect_status 0 "--log-file"
[ "$(wc -l <logged.log)" -eq "$n_before" ] || fail "--log-file: log_file was written too"
[ -s other.log ] || fail "--log-file: nothing in other.log"
run logged.lua
[ "$(wc -l <logged.log)" -gt "$n_before" ] || fail "the log file was not appended to"

# A run that cannot start says why on the terminal, and where the log is.
run -D inp=no_such_input.txt logged.lua
expect_status 2 "a run logging to a file, input missing"
expect_error "configuration check failed: " "a run logging to a file, input missing"
expect_error "(log: logged.log)" "a run logging to a file, input missing"

# --check shows it, and finds a directory that would not take it.
run --check logged.lua
expect_status 0 "--check, with a log file"
grep -qF 'log_file = "logged.log"' out.txt || fail "--check: log_file not in the resolved configuration"
run --check --log-file no_such_dir/x.log logged.lua
expect_status 2 "--check, a log file in a missing directory"
expect_error "log_file" "--check, a log file in a missing directory"

# The run section of 0.6 is refused, each key told where it went.
sed 's/^settings = { log_level = "warning" }$/run = { threads = 2, tune_fft = false }/' \
  holes.lua >holes_run.lua
run --check holes_run.lua
expect_status 2 "a run section"
expect_error "run.threads: no longer here: write it as settings.threads" "a run section"
expect_error "run.tune_fft: no longer here: write it as settings.fft_tuning_max_gib" "a run section"

# A log_level in settings is the one used: no INFO lines at warning.
run -D out=quiet.txt holes.lua
expect_status 0 "settings.log_level"
grep -q '\[INFO\]' err.txt out.txt && fail "settings.log_level = warning: INFO lines printed"

if [ "$failures" -ne 0 ]; then
  echo "$failures failure(s)"
  exit 1
fi
echo "sif-exodus: all checks passed"
