# Inspecting files

Check files from the command line

`sif-inspect` describes and checks any file sif reads. The same reports are
available in Python (`pysif.io`) and C (`sif/io/file_info.h`,
`sif/io/file_check.h`).

## Describing a file

`sif-inspect FILE` reads only the headers, and each supported format is
summarised in the same way: metadata, tables of named, typed columns, and arrays
(datasets that aren't columns, like a grid).

```bash
sif-inspect snapdir_010/snap_010
```

```text
file      snapdir_010/snap_010
format    GADGET, SnapFormat 1, GADGET-2/3 header, single precision
files     3
size      1.41 GB

metadata
  BoxSize       1000
  Time          1
  Redshift      0
  ...

table PartType1, 134217728 rows, 3 columns
  POS           float32[3]
  VEL           float32[3]
  ID            uint32
  metadata
    MassTable     0.0123
```

:::::{tab-set}

::::{tab-item} Python
```python
info = pysif.io.describe("snapdir_010/snap_010")  # a dict
for table in info["tables"]:
    print(table["name"], table["n_rows"])

pysif.io.inspect("snapdir_010/snap_010")  # prints it
```
::::

::::{tab-item} C
```c
#include "sif/io/file_info.h"

sif_file_info_t* info =
  sif_file_info_read("snapdir_010/snap_010", SIF_FILE_FORMAT_UNKNOWN);
if (!info || sif_file_info_print(info, stdout) != SIF_OK)
  goto done;
sif_file_info_free(info);
```
::::

:::::

## Checking a file

`sif-inspect --check FILE` reads the whole file, and checks that it is complete
(sizes, record framing, checksums, every file of a snapshot), that every value
reads, and that the contents make sense (positions inside the box, positive
radii). It prints the description with each column's range, then every error
and warning. It exits with 2 if it finds an error, so a job script can stop on
it.

```bash
sif-inspect --check halos.csv || exit 1
```

:::::{tab-set}

::::{tab-item} Python
```python
check = pysif.io.check("halos.csv")
if not check["ok"]:
    for p in check["problems"]:
        print(p["severity"], p["message"])

pysif.io.inspect("halos.csv", check=True)  # prints it
```
::::

::::{tab-item} C
```c
#include "sif/io/file_check.h"

sif_file_check_t* check = sif_file_check("halos.csv", SIF_FILE_FORMAT_UNKNOWN);
if (!check || check->n_errors > 0)
  goto done;
sif_file_check_free(check);
```
::::

:::::

## Formats

The format is told from the contents; `--format` (`format=` in Python) sets it.

| Format | `--format` | Tables | Metadata |
|---|---|---|---|
| ASCII | `ascii` | one, named by a header line or the last comment | `#key=value` lines |
| FITS | `fits` | one per table HDU; images are arrays | header keywords |
| HDF5 | `hdf5` | one per group, of its same-length datasets | attributes |
| GADGET | `gadget` | one per particle type present | the snapshot header |
| .xfield | `xfield` | one: the particles | the header |
| checkpoint | `checkpoint` | one: the voids so far | the run's parameters |

Binary tables have no header to describe them, so they can't be inspected.
