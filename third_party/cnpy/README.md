# cnpy (vendored)

`.npy` reading and writing for the C++ runners.

- Source: https://github.com/rogersce/cnpy
- Commit: `4e8810b1a8637695171ed346ce68f6984e585ef4` ("Merge branch 'lematt1991-read-scalar'", 2018-05-31)
- Files: `cnpy.h`, `cnpy.cpp` and `LICENSE`, copied unmodified (byte for byte; `.gitattributes` keeps git from
  changing them). The rest of the repository (its `CMakeLists.txt`, the example and the MATLAB scripts) is not
  copied.
- License: MIT, `Copyright (c) Carl Rogers, 2011` (`LICENSE`); the notice is also in `THIRD_PARTY_NOTICES.md`.

How the runners use it: `common/CMakeLists.txt` builds `cnpy.cpp` into the static library `bk_cnpy` with the
project's own rules, linked with zlib, which `cnpy.h` includes. `common/src/npy_io.cpp` opens every `.npy` file
itself (a regular file only), checks it before cnpy sees it (cnpy checks almost nothing of the header, and reads
it with a 256-byte buffer), has `cnpy::parse_npy_header` parse the header from the same open file and checks that
it agrees, then reads the data. The outputs are written with the header of `cnpy::create_npy_header` and checked
file writes of its own (`cnpy::npy_save` ignores write errors).
