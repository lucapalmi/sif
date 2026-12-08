/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/* The exodus pipelines, from particle files to a void catalogue on disk.
 *
 * In a periodic box, pipeline_box():
 *
 *   field    read the positions (and weights, if asked for), fold them into
 *            the box
 *   grid     CIC-deposit them, turn the grid into a density contrast
 *   mesh     bin them into a chain mesh, which takes the field's storage over
 *   finder   sif_finder_exodus() over the grid and the mesh
 *   catalogue  write it, with what made it
 *
 * On a survey, pipeline_survey(), with randoms in place of the box mean:
 *
 *   fields   read the data and the randoms; take both off the sky with the
 *            cosmology, if they are on it
 *   box      measure the footprint off the randoms, choose the padded box
 *            the survey is searched in, move both into it
 *   grids    CIC-deposit each, left as densities
 *   meshes   one each, sized for the density inside the footprint
 *   finder   sif_finder_exodus_survey()
 *   catalogue  move the voids back out of the box -- and onto the sky, if
 *            asked -- and write it, with what made it
 *
 * main.c chooses between them by exodus_params_t::mode.
 *
 * Everything the run needs is in exodus_params_t, which says nothing about
 * where it came from: the configuration file fills it, the pipeline only
 * reads it. The library has to be initialised before pipeline_box(); the
 * thread count, log level and FFT tuning are the caller's to apply, since
 * they are sif_system_init()'s arguments and not the pipeline's.
 */

#ifndef SIF_EXODUS_PIPELINE_H
#define SIF_EXODUS_PIPELINE_H

#include "sif/core/macros.h"
#include "sif/io/field_io.h"
#include "sif/io/fits_io.h"
#include "sif/io/gadget_io.h"
#include "sif/model/cosmology.h"
#include "sif/structures/grid.h"

#include <stdbool.h>
#include <stdint.h>

/* The kind of particle file. */
typedef enum {
  /* sif's own .xfield: box and weights come from the file. */
  EXODUS_INPUT_XFIELD,
  /* A text table, laid out by `columns`. */
  EXODUS_INPUT_ASCII,
  /* A raw binary file, laid out by `columns` and the `binary` block. */
  EXODUS_INPUT_BINARY,
  /* A GADGET snapshot, binary or HDF5, one particle type. */
  EXODUS_INPUT_GADGET,
  /* A catalogue of one or more FITS tables, Cartesian positions. */
  EXODUS_INPUT_FITS,
  /* Datasets of one or more HDF5 files of any layout. */
  EXODUS_INPUT_HDF5
} exodus_input_kind_t;


/* The format the catalogue is written in. */
typedef enum {
  /* /catalogue in an HDF5 file, with the run's parameters as attributes. In a
   * build without HDF5 the library writes text next to the path instead. */
  EXODUS_OUTPUT_HDF5,
  /* sif_catalogue_write_ascii(): the voids, the run's parameters as
   * '#key=value' header lines. */
  EXODUS_OUTPUT_ASCII,
  /* sif_catalogue_write_fits(): a VOIDS table, with the run's parameters as
   * its keywords. */
  EXODUS_OUTPUT_FITS
} exodus_output_kind_t;

/* Which pipeline runs. */
typedef enum {
  /* A simulation: one tracer set in a periodic box. */
  EXODUS_MODE_BOX,
  /* A survey: data and randoms, with edges, possibly on the sky. */
  EXODUS_MODE_SURVEY
} exodus_mode_t;

/* finder.exodus_params.seeds: where candidates come from, in the order of
 * the SIF_FINDER_SEEDS_* values. */
typedef enum { EXODUS_SEEDS_CELLS, EXODUS_SEEDS_MINIMA } exodus_seeds_t;

/* finder.exodus_params.refine_centres: where candidates are placed. */
typedef enum {
  EXODUS_REFINE_NONE,
  EXODUS_REFINE_NEWTON,
  EXODUS_REFINE_GAUSSIAN_GRID,
  EXODUS_REFINE_HILL
} exodus_refine_t;

/* finder.exodus_params.overlap_radius: the radii overlap is tested on. */
typedef enum {
  EXODUS_OVERLAP_EULERIAN,
  EXODUS_OVERLAP_LAGRANGIAN
} exodus_overlap_t;

/* finder.exodus_params.ordering: how the candidates of a rung are ordered. */
typedef enum {
  EXODUS_ORDER_LEGACY,
  EXODUS_ORDER_FAST
} exodus_ordering_t;

/* finder.exodus_params.overlap_rule: what a collision between voids decides. */
typedef enum {
  EXODUS_RULE_REFUSE,
  EXODUS_RULE_DISPLACE,
  EXODUS_RULE_MAX_VOLUME
} exodus_rule_t;

/* finder.deconvolution: how the grid's assignment window is undone before
 * smoothing. */
typedef enum {
  /* Divided out: the library's default. */
  EXODUS_DECONVOLVE_FULL,
  /* Divided out together with its aliases: SIF_FINDER_ALIASING_WINDOW. */
  EXODUS_DECONVOLVE_ALIASING,
  /* Kept: SIF_FINDER_KEEP_CIC_WINDOW. */
  EXODUS_DECONVOLVE_NONE
} exodus_deconvolution_t;

/* One particle file, or set of files, and how to read it: the tracers of a
 * box, or a survey's data or randoms. */
typedef struct {
  exodus_input_kind_t kind;
  const char* path;

  /* Side of the periodic box. 0 takes it from the file, which only an
   * .xfield or a GADGET snapshot records; a text or raw binary input has to
   * give it. Given for a file that records one, it wins, with a warning if
   * the two disagree. */
  double box_length;

  /* ASCII and binary: the column format of sif_field_read_ascii() --
   * "x y z", "* x y z w", ... Positions, and a weight if the run is to be
   * weighted; velocity columns are refused, since the finder never reads
   * them. An .xfield is read whole: it is sif's own, and carries what it
   * was written with. */
  const char* columns;

  /* ASCII only. */
  char delimiter;
  uint32_t skip_header;

  /* Binary only. */
  struct {
    sif_binary_layout_t layout;
    sif_binary_precision_t precision;
    sif_binary_endian_t endian;
    uint64_t header_bytes;
  } binary;

  /* GADGET only. Velocities are never read. */
  struct {
    sif_gadget_format_t format;
    sif_gadget_ptype_t ptype;
    sif_gadget_length_t length;
    /* Read particle masses into the weights. */
    bool masses;
    /* Share of the particles to keep, in (0, 1], and the subsample's
     * seed. */
    double fraction;
    uint64_t seed;
  } gadget;

  /* FITS and HDF5: the files, read as one catalogue in order -- `path`
   * above is the first of them -- and what fills x, y, z and the weight:
   * FITS columns or expressions, HDF5 datasets. Never velocities, which
   * the finder does not read. */
  const char* const* paths;
  uint32_t n_paths;
  sif_field_columns_t named;

  /* FITS only. */
  struct {
    /* Row filter, or NULL. */
    const char* where;
    /* The table's EXTNAME or extension number, or NULL for the first. */
    const char* hdu;
    /* Share of the filtered rows to keep, in (0, 1], and its seed. */
    double fraction;
    uint64_t seed;
  } fits;

  /* HDF5 only. */
  struct {
    /* What Cartesian positions are multiplied by: 1e-3 from kpc/h. */
    double length_scale;
    double fraction;
    uint64_t seed;
  } hdf5;
} exodus_input_t;

typedef struct {
  exodus_mode_t mode;

  /* --- input ---------------------------------------------------------- */
  /* The tracers: a box's, or a survey's data. */
  exodus_input_t input;
  /* Survey only: the randoms, which describe the footprint and the
   * selection. Read like the data, from any format; box_length is not used. */
  exodus_input_t randoms;

  /* --- survey --------------------------------------------------------- */
  struct {
    /* The background that takes sky coordinates to comoving positions, in
     * Mpc/h, and the voids back. Needed when the inputs are on the sky -- and
     * both have to be, or neither -- and when sky is set. */
    bool has_cosmology;
    sif_cosmology_t cosmology;
    /* Write the voids' centres as ra, dec and redshift; otherwise as
     * comoving positions with the observer at the origin, the frame the
     * inputs were in or were converted to. The configuration sets it from
     * input.coordinates, so the voids come out as the inputs went in. */
    bool sky;
    /* Where the observer is, in the inputs' frame: the origin, unless a
     * Cartesian survey says otherwise. The footprint's volume is measured
     * as seen from here. */
    double observer[3];
    /* The footprint's volume as given, or 0 to measure it from the randoms
     * -- which takes one angular mask seen over one range of distances, so
     * a footprint of any other shape gives its volume here. */
    double footprint_volume;
  } survey;

  /* --- density grid --------------------------------------------------- */
  struct {
    /* Cells per side; 0 takes one cell per mean tracer separation, rounded
     * up to a size the FFT is fast at. In a survey the separation is the
     * data's inside the footprint, and the cells span the padded box. */
    uint32_t n_cells;
    /* The mass-assignment scheme the tracers (and a survey's randoms) are
     * deposited with, and whether with a half-cell-shifted second deposit:
     * sif_grid_assign(). */
    sif_assignment_t assignment;
    bool interlace;
  } grid;

  /* --- chain mesh ----------------------------------------------------- */
  struct {
    /* Cells per side -- a survey's data mesh -- where 0 takes
     * sif_finder_suggest_mesh_cells(), on a survey for the density inside
     * the footprint. Only speed and memory depend on it, never the
     * catalogue. */
    uint32_t n_cells;
    /* Survey only: the randoms' mesh, the same way. */
    uint32_t n_cells_random;
  } mesh;

  /* --- finder --------------------------------------------------------- */
  struct {
    /* The radius ladder, in any order, in the positions' units. */
    const sif_real* radii;
    uint32_t n_radii;
    /* Density contrast a void is grown to; negative. */
    double threshold;
    /* The sif_exodus_variant_t finder.variant names, or the default one
     * when it names none. The settings below start from its own and are what
     * the run uses, finder.exodus_params applied. */
    int variant;
    /* Whether finder.exodus_params changed any of the variant's settings. */
    bool customised;
    /* Allowed overlap, as a fraction of the smaller void's radius. */
    double overlap_fraction;
    /* The radii that fraction, and every overlap test, are on. */
    exodus_overlap_t overlap_radius;
    /* The order candidates are taken in. */
    exodus_ordering_t ordering;
    /* How far past a rung the rescaling looks, as a multiple of it: 1.25,
     * 1.5, 1.75 or 2.0 (the SIF_FINDER_SEARCH_* family). */
    double search_factor;
    /* Where candidates come from. */
    exodus_seeds_t seeds;
    /* Where candidates are placed. */
    exodus_refine_t refine_centres;
    /* Gaussian width of refine_centres = "gaussian-grid", as a fraction of the
     * rung; 0 otherwise. */
    double smoothing;
    /* Whether a crossing past a rung's reach is measured rather than refused. */
    bool extend_reach;
    /* What a collision decides: refused, the smaller displaced, or the most
     * volume of the rung kept. */
    exodus_rule_t overlap_rule;
    /* How the assignment window is undone. */
    exodus_deconvolution_t deconvolution;
  } finder;

  /* --- prior catalogue ------------------------------------------------ */
  /* Voids the run starts from and returns ahead of its own: the
   * sif_finder_exodus_extras_t::prior of the finder, read from a file.
   * path is NULL for none. */
  struct {
    const char* path;
    /* Read with the reader of this output format. */
    exodus_output_kind_t kind;
    /* ASCII only: the sif_catalogue_read_ascii() column format, for a
     * catalogue another finder wrote; NULL takes them from the file. */
    const char* columns;
  } prior;

  /* --- checkpoint ----------------------------------------------------- */
  /* Where the finder saves its progress after every rung, and resumes from
   * when the file is already there; NULL for none. The configuration
   * defaults it to the output path with ".ckpt" appended, so a job
   * resubmitted as it was picks up where it stopped. */
  const char* checkpoint;

  /* Keep the grid in a scratch file rather than its transform in memory:
   * half the memory, one more transform and one read of the grid per
   * smoothing, the same catalogue. See sif_finder_exodus_extras_t. */
  bool save_memory;

  /* --- output --------------------------------------------------------- */
  /* Written beside the path and moved into place when complete, replacing
   * whatever was there. */
  struct {
    exodus_output_kind_t kind;
    const char* path;
  } output;
} exodus_params_t;

/* Cells per side of the default grid for n tracers: one per mean
 * separation, rounded up to a size the FFT is fast at. */
uint32_t pipeline_default_grid_cells(uint64_t n_tracers);

/* About the most memory a box run holds at once, in bytes, from the sizes
 * alone. */
uint64_t pipeline_peak_bytes(
  uint64_t n_tracers, bool weighted, uint32_t grid_cells, uint32_t mesh_cells);

/* Run the pipeline on a periodic box. Returns SIF_OK, or the status of the
 * step that failed, which has already been logged. */
SIF_NODISCARD int pipeline_box(const exodus_params_t* params);

/* Read one input, as a run does. *file_box is the box the file records, or
 * 0. Returns SIF_OK, or the status of what failed, already logged. */
SIF_NODISCARD int pipeline_read_input(
  const exodus_input_t* in, sif_field_t** out, double* file_box);

/* Run the pipeline on a survey, the same way. */
SIF_NODISCARD int pipeline_survey(const exodus_params_t* params);

/* What a survey run will be. Unlike a box's, its shape is only known once
 * the randoms are read -- the footprint sizes the box, the grid and the
 * meshes -- so working it out reads both files and measures the footprint,
 * as the run does first. */
typedef struct {
  uint64_t n_tracers;
  uint64_t n_randoms;
  bool weighted;
  bool randoms_weighted;
  /* The footprint's comoving volume, and the data's mean separation in it. */
  double footprint_volume;
  double mps;
  /* The padded box the survey is searched in. */
  double box;
  /* The ladder's ends, in comoving units whatever it was given in. */
  double r_min;
  double r_max;
  uint32_t grid_cells;
  /* The meshes: as given, or about what the run will choose. */
  uint32_t mesh_cells;
  uint32_t random_mesh_cells;
  uint64_t peak_bytes;
} survey_plan_t;

/* Work out `plan`, with the library initialised. Returns SIF_OK, or the
 * status of what failed, already logged. */
SIF_NODISCARD int pipeline_survey_plan(
  const exodus_params_t* params, survey_plan_t* plan);

/* About the most memory a survey run holds at once, in bytes. */
uint64_t pipeline_survey_peak_bytes(uint64_t n_data, bool data_weighted,
  uint64_t n_randoms, bool randoms_weighted, uint32_t grid_cells,
  uint32_t data_mesh_cells, uint32_t random_mesh_cells);

#endif /* SIF_EXODUS_PIPELINE_H */
