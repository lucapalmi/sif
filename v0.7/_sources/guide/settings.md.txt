# Settings

Configuring the library

The general behaviour of the library can be configured with a key-value system
on three layers: a configuration file, environment variables, and an API that
can be accessed at runtime. 

## Hierarchy of the settings

When the library requires it, settings are loaded from the configuration file
and stored in memory for as long as they are required. At its first execution 
on a new machine (or in the case the configuration file is missing), a new 
configuration file is generated with the library's default settings, which can
then be customised. Environment variables override the persistent settings, 
and they are loaded right after the configuration file.

:::{admonition} Config file
:class: tip

The configuration file is an ASCII list of keys and values. Lines that start 
with `#` are comments and are ignored
```asc
# this is a comment
fft_wisdom_dir = $HOME/.sif/wisdoms
pk_cache_enabled = 1
```

:::

The runtime API always has priority over both the configuration file and 
any environment variable. By default, values are kept in memory and valid only
in that process, but they can optionally be recorded in the configuration file
and become persistent. 

:::::{tab-set}

::::{tab-item} Python
```python
import pysif

# this option is changed for this process only
pysif.set_setting('fft_wisdom_dir', '$HOME/my_wisdoms') 

# this option is changed for this process and recorded in the configuration file
pysif.set_setting('fft_wisdom_dir', '$HOME/my_wisdoms', persist=True) 
```
::::

::::{tab-item} C
```c
#include "sif/core/settings.h"

// this option is changed for this process only
sif_setting_set("fft_wisdom_dir", "$HOME/my_wisdoms");

// this option is changed for this process and recorded in the configuration file
sif_setting_save("fft_wisdom_dir", "$HOME/my_wisdoms");

```
::::

::::{tab-item} sif-exodus
```lua
settings = {
    fft_wisdom_dir = "$HOME/my_wisdoms"
}
```
::::

:::::

:::::::{admonition} Loading and erasing settings
:class: note
The configuration file and the environment variables are loaded automatically
when any option is first requested, but a manual reloading can be triggered with

:::::{tab-set}

::::{tab-item} Python
```python
import pysif

pysif.reload_settings()
```
::::

::::{tab-item} C
```c
#include "sif/core/settings.h"

sif_settings_reload();
```
::::

:::::

Reloading does not erase settings set through the API. For example
```python
import pysif, os

# settings are at their defaults: 
#   threads = OpenMP's default
#   fft_wisdom_dir = $SIF_HOME/wisdoms

# Now we change the number of threads through the API
#   threads = 4
#   fft_wisdom_dir = $SIF_HOME/wisdoms
pysif.set_setting("threads", 4)

# changing the environment variable at runtime doesn't trigger a reload
#   threads = 4
#   fft_wisdom_dir = $SIF_HOME/wisdoms
os.environ["SIF_FFT_WISDOM_DIR"] = "$HOME/my_wisdoms"

# after the manual reload, the new variable is picked up
# the number of threads was set through the API and survives the reset
#   threads = 4
#   fft_wisdom_dir = $HOME/my_wisdoms
pysif.reload_settings()
```

The in-memory settings (along with all the other internal states of the current
process) can be erased with

:::::{tab-set}

::::{tab-item} Python
```python
import pysif

pysif.system_finalise()
```
::::

::::{tab-item} C
```c
#include "sif/core/system.h"

sif_system_finalise();
```
::::

:::::

This call resets all the non-persistent settings and restarts the internal FFT
state, which is required to modify the path of `fft_wisdom_dir` at runtime.
:::::::





## Keys

Each key can also be given for one process by an environment variable, `SIF_`
followed by the key in capitals.

| Key | Environment variable | Default | Description |
|---|---|---|---|
| `fft_wisdom_dir` | `SIF_FFT_WISDOM_DIR` | `$SIF_HOME/wisdoms` | Directory of FFTW's tuned plans |
| `fft_tuning_max_gib` | `SIF_FFT_TUNING_MAX_GIB` | `16` | Largest spectrum, in GiB, whose transforms are tuned; `0` never tunes |
| `cic_tile_particles` | `SIF_CIC_TILE_PARTICLES` | `67108864` | Particles per tile of the CIC deposit's sort; at least `1` |
| `scratch_directory` | `SIF_SCRATCH_DIRECTORY` | `$SIF_HOME/scratch` | Where `save_memory` runs keep the grid |
| `pk_cache_directory` | `SIF_PK_CACHE_DIRECTORY` | `$SIF_HOME/pk_cache` | Where `pysif.power` caches power spectra |
| `pk_cache_enabled` | `SIF_PK_CACHE_ENABLED` | `1` | Whether `pysif.power` uses that cache |
| `cache_max_age_days` | `SIF_CACHE_MAX_AGE_DAYS` | `30` | Days an unused cached spectrum is kept; at least `1` |
| `log_level` | `SIF_LOG_LEVEL` | `info` | `trace`, `debug`, `info`, `warning`, `error` or `none`; not used by **pysif** (see [Special settings](#special-settings)) |
| `threads` | `SIF_THREADS` | OpenMP's default | Threads the library runs on; per process only, never saved (see [Special settings](#special-settings)) |

`SIF_HOME` is not a setting: it moves the directory holding the configuration
file (`config`) and the default directories above, `$HOME/.sif` if unset.
Values may use `$VAR` and `${VAR}`; `~` is not expanded.

## Special settings

The following settings have a peculiar behaviour:

- `log_level`: the logger of **pysif** is wired into the standard logger of 
    Python, so its level is set via the logging API
    ```python
    import logging

    logging.basicConfig()
    logging.getLogger("pysif").setLevel(logging.INFO)
    ```
    Trying to set the log level through the library's API raises a `ValueError`

- `threads`: because the number of OpenMP threads is generally sensitive to
    the other parts of the program, this setting cannot be made persistent.
    Using `persist=True` in Python or `sif_setting_save()` in C for the threads
    will raise a `ValueError` or return `SIF_ERR_INVALID`, respectively. 
    Putting `threads = ...` into the configuration file prints a warning the
    next time the library loads it, and the line is commented out.
