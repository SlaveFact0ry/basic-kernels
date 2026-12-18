# Third-Party Notices

This file lists the third-party code that this repository contains, copied or adapted, and the third-party data that
it uses without redistributing it. Each code project is distributed under the MIT License; its license text is
reproduced verbatim from the project's repository at the commit given. Each data entry gives the source of the data
and how it is obtained.

## deep-learning-from-scratch

- Source: https://github.com/WegraLee/deep-learning-from-scratch
- Commit: `4fafa7151783f31c9ebc8fb24a4193dfb0e0a2ec`
- License file: `LICENSE.md`
- Used in: `ref/dlfs/`, copies of `common/layers.py`, `functions.py`, `optimizer.py`, `util.py` and `gradient.py`;
  the header of each copied file lists the source, the commit and the modifications. `ref/dlfs_upstream.diff`,
  the approved differences between those copies and the original files, which quotes lines of the originals.
  `ref/model.py`, based on `ch07/simple_convnet.py`; its header describes what it keeps and changes.

```text
The MIT License (MIT)

Copyright (c) 2016 Koki Saitoh

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## MNIST data (from deep-learning-from-scratch)

- Not redistributed: this repository does not contain the MNIST files.
- Source: https://github.com/WegraLee/deep-learning-from-scratch/tree/4fafa7151783f31c9ebc8fb24a4193dfb0e0a2ec/dataset
- Commit: `4fafa7151783f31c9ebc8fb24a4193dfb0e0a2ec`
- Files: `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz` and
  `t10k-labels-idx1-ubyte.gz`.
- Obtained by: `scripts/fetch_mnist.sh`, which downloads the four files from the commit above into `dataset/`
  (gitignored) and checks the SHA-256 of each.

## Cross-Platform-AI

- Source: https://github.com/Pseudo-Lab/Cross-Platform-AI
- Commit: `410ca1d9c50b0369eda2bf3dc8ed5ec5c7367051`
- License file: `LICENSE`
- Used in: `backends/vulkan/vk/`, a host wrapper restructured from `examples/13-multiple-dispatches/main.cpp`,
  whose multiple-dispatch parts follow the code blocks of `examples/13-multiple-dispatches/README.md` (the README
  carries no license of its own and is used under the repository's MIT License below); the header of each derived
  file lists the sources and the modifications.

```text
MIT License

Copyright (c) 2026 가짜연구소 (Pseudo Lab)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## cnpy

- Source: https://github.com/rogersce/cnpy
- Commit: `4e8810b1a8637695171ed346ce68f6984e585ef4` (head of `master` when this notice was written; the license
  text below is taken from this commit)
- License file: `LICENSE`
- Used in: `third_party/cnpy/`, vendored `.npy` read/write for C++.

```text
The MIT License

Copyright (c) Carl Rogers, 2011

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```
