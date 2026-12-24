# C API Reference

API reference for the C library

The C reference is generated from the public headers in `include/sif/` by
[Hawkmoth](https://hawkmoth.readthedocs.io/), which parses them with libclang
and emits native Sphinx C-domain entries. 

One page per header, grouped by subsystem, mirroring the include tree.

```{toctree}
:maxdepth: 2

core/index
structures/index
finder/index
measure/index
model/index
io/index
utils/index
```

The pages under each subsystem are generated at build time from the contents
of `include/sif`, one per header, by `docs/_ext/apitree.py`.

## Writing Hawkmoth-compatible headers 

Comments are read in Doxygen style (`@brief`, `@param`, `@return`, `@note`).
The *body* of a comment is reStructuredText (close a multi-line comment on its
own line, bars and indentations are markup, no Markdown tables, backticks are 
literals).

The build runs with `-W`, so breaking any of them fails CI rather than quietly
rendering the wrong thing.


