-- sif-exodus configuration: a periodic box.
--
-- A Lua script: settings are name = value, grouped in sections, and a
-- value can be anything Lua computes. Only mode, input, finder.radii,
-- finder.threshold, finder.variant (or finder.exodus_params) and output
-- are required; every other setting below is at its default and can be
-- left out.
--
-- Command-line variables arrive as strings: `sif-exodus -D snap=010`
-- makes `snap` here "010", and `snap = snap or "010"` gives it a
-- default. `sif-exodus --check` shows what a file resolves to.

-- box: a simulation, one tracer set in a periodic box. survey: data and
-- randoms, with edges (sif-exodus --template survey).
mode = "box"

input = {
  path = "tracers.xfield",
  -- xfield | ascii | binary | gadget | fits | hdf5; an .xfield or a .fits
  -- file needs none. FITS and HDF5 inputs may be a list of files, read as
  -- one: path = { "part_0.fits", "part_1.fits" }.
  format = "xfield",
  -- The periodic box. Recorded by .xfield and GADGET files, which a
  -- value here overrides; ascii, binary, FITS and HDF5 files need it.
  -- box_length = 1000,

  -- Beside path and format, the settings of that format, and only those.
  --
  -- ascii: columns are x y z, w for a weight, * for a column to skip.
  --   columns = "x y z",      -- e.g. "* x y z w"
  --   delimiter = " ",
  --   skip_header = 0,
  -- binary:
  --   columns = "x y z",
  --   precision = "float32",  -- float32 | float64: required
  --   layout = "rows",        -- rows (x0 y0 z0 x1 ...) | blocks (x0 x1 ... y0 ...)
  --   endian = "native",      -- native | little | big
  --   header_bytes = 0,
  -- gadget:
  --   snapformat = "auto",    -- 1 | 2 | 3 (HDF5) | "auto"
  --   ptype = 1,
  --   length = "auto",        -- kpc | mpc | auto (HDF5 files only)
  --   masses = false,         -- true: particle masses as weights
  --   fraction = 1,           -- a random subsample, in (0, 1]
  --   seed = 0,
  -- fits: a column, or an expression over columns, for each position --
  -- w = "W1 * W2", x = "POS[1]" for an element of a vector column.
  --   columns = { x = "X", y = "Y", z = "Z" },  -- and w, for a weight
  --   where = "Z > 0",        -- rows to keep; nil keeps every row
  --   hdu = 1,                -- the table: EXTNAME or number; nil: the first
  --   fraction = 1,           -- a random subsample of the kept rows
  --   seed = 0,
  -- hdf5: a dataset for each position, by its path; [k] is column k of a
  -- 2D one, from 0.
  --   columns = {
  --     x = "PartType1/Coordinates[0]",
  --     y = "PartType1/Coordinates[1]",
  --     z = "PartType1/Coordinates[2]",
  --   },                      -- and w, for a weight
  --   length_scale = 1,       -- multiplies positions: 1e-3 from kpc/h
  --   fraction = 1,
  --   seed = 0,
}

grid = {
  n_cells = "auto",  -- per side; auto: one cell per mean separation
  -- How each tracer is spread over the cells: ngp | cic | tsc | pcs, over
  -- 1, 2, 3 or 4 cells per axis. Higher orders alias less, and cost more.
  assignment = "cic",
  -- true: also deposit shifted by half a cell and average the two, which
  -- cancels the leading aliasing; a second deposit and two FFTs.
  interlace = false,
}

mesh = {
  n_cells = "auto",  -- per side; only speed and memory depend on it
}

finder = {
  -- In the box's units. ladder(r_min, r_max, step): log-spaced, 5% apart
  -- here. Also linspace(a, b, n) and geomspace(a, b, n), or any list of
  -- numbers. The smallest should span two grid cells or more.
  radii = ladder(10, 40, 0.05),
  threshold = -0.7,          -- the density contrast a void is grown to
  -- The finder: one of two. excursion-set grows voids from every cell
  -- below the threshold, with no overlap -- the voids of the excursion-set
  -- models, and the finder of sif-exodus 0.4. lagrangian-excursion-set is
  -- excursion-set with voids kept apart on their Lagrangian radii,
  -- R (1 + threshold)^(1/3), not the measured ones, which stay the radii of
  -- the catalogue.
  variant = "excursion-set",
  -- The settings a variant fixes, to change one or to set them all
  -- without a variant (they then start from excursion-set's). Each one
  -- given overrides the variant's.
  -- exodus_params = {
  --   overlap_fraction = 0,   -- of the smaller radius; 0: no overlap
  --   overlap_radius = "eulerian", -- eulerian | lagrangian: the radii it is on
  --   ordering = "legacy",    -- legacy | fast: equal depths by position, by
  --                           -- a parallel radix sort, much quicker |
  --                           -- radius: a rung measured whole, then
  --                           -- accepted largest first (overlap_rule
  --                           -- "refuse" only)
  --   seeds = "cells",        -- cells | minima
  --   -- Where candidates that are minima sit: none leaves them on their
  --   -- nodes; newton moves them by one Newton step on the top-hat field;
  --   -- hill moves every candidate to where the void's radius is largest,
  --   -- by at most half of it.
  --   refine_centres = "none",
  --   -- What an overlap decides: refuse refuses the candidate; displace
  --   -- refuses it only for a larger void, and takes out the smaller ones it
  --   -- overlaps; max-volume keeps, of the rung's colliding candidates, the
  --   -- set with the most volume (needs seeds = "minima", overlap_fraction = 0).
  --   overlap_rule = "refuse",
  --   -- How the grid's assignment window is undone before smoothing: full
  --   -- divides it out (boosting aliasing and shot noise near the grid
  --   -- scale); aliasing divides out the window with its aliases (least
  --   -- squares); none keeps it.
  --   deconvolution = "full",
  -- },
  -- Progress, saved after every rung; a run that finds it resumes from it,
  -- so a job resubmitted as it was picks up where it stopped. Removed when
  -- the run completes. Default: the output's path + ".ckpt". false: none.
  -- checkpoint = "voids.h5.ckpt",
  -- Keep the grid on disk rather than its transform in memory: about half
  -- the memory, one more FFT and one read of the grid per smoothing, the
  -- same catalogue. The file goes in the setting scratch_directory (below),
  -- so put that on a fast filesystem with room for the grid.
  save_memory = false,
  -- Measure the error of each radius from the shot noise of the tracers: a
  -- column of its own in the catalogue, at little cost.
  radii_errors = true,
}

-- Voids to start from: the run adds its own and writes both, these first.
-- Under overlap_rule = "displace", a new void that grows into a smaller
-- one takes it out, these included.
-- To extend a catalogue to smaller radii, run the rungs below the ones it
-- was found with. Read like output, by its name; an ASCII catalogue from
-- another finder names its columns: "* x y z * r".
-- prior = { path = "large_voids.h5", format = "hdf5" }

-- .h5 or .hdf5: HDF5; .fits: FITS; anything else: ASCII. Each records
-- the run's settings alongside the voids.
output = "voids.h5"
-- output = { path = "voids.h5", format = "hdf5" }  -- hdf5 | ascii | fits

-- The log, to a file instead of the terminal, each line with its time;
-- appended to. The terminal still gets the reason if the run fails.
-- log_file = "exodus.log"

-- The library's settings, for this run only: over $SIF_<KEY> and the sif
-- settings file ($SIF_HOME/config, or ~/.sif/config), and never saved.
-- Keys: threads, log_level, fft_tuning_max_gib, scratch_directory,
-- fft_wisdom_dir, cic_tile_particles.
settings = {
  -- threads = 16,                 -- default: OpenMP's
  -- log_level = "info",           -- trace | debug | info | warning | error | none
  -- fft_tuning_max_gib = 0,       -- 0: estimated FFT plans, quicker to set up
  -- scratch_directory = os.getenv("TMPDIR") .. "/sif",
}
