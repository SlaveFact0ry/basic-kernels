# v4g2b GEMM (reference copy)

The repository owner's single-precision GEMM kernel `v4g2b` and the two headers it includes, kept as reference
material for the owner's GEMM kernels.

- Source: the repository owner's cuda-kernels repository
- Commit: `1a6ffdccacc89d811663a9493e8a0ecc7a21f099`
- Files: `v4g2b.cu` (from `gemm/src/v4g2b.cu`), `common.cuh` (from `common/common.cuh`) and `gemm.h` (from
  `gemm/include/gemm.h`). Each copy starts with one added line, a comment stating its origin
  (`// copied from the author's cuda-kernels repository, commit <hash>`, with the commit above), and a blank line
  after it. Below those two lines each file is the original, unmodified, byte for byte (`.gitattributes` keeps git
  from changing them). Nothing else of that repository is copied.
- No entry in `THIRD_PARTY_NOTICES.md`: the code is by the same author.
- Layout: the three files sit side by side, so the `#include "common.cuh"` and `#include "gemm.h"` lines of
  `v4g2b.cu` find the copies next to it without include flags (the source repository finds them with
  `-I../common -Iinclude`).
- Some comments in `v4g2b.cu` are in Korean, as in the original.

Not built: this repository's build does not compile or link these files, and no op uses them.
`backends/cuda/CMakeLists.txt` takes source files from `host/` and `kernels/` only.
