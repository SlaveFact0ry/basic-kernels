`uv run python -m tests.fp32_candidates --minima --seed 0 --seed 1 --seed 2 --seed 3 --seed 4`

Measured in (the fields of ref/dump.py's environment record that can change these figures):
- python: CPython 3.12.12
- numpy: 2.5.5
- numpy exp float32: X86_V3
- numpy exp float64: X86_V3
- numpy log float32: X86_V3
- numpy log float64: X86_V3
- blas: openblas libscipy_openblas 0.3.34.237.2 Haswell

Smallest × pass over batch sizes [100, 128] and seeds [0, 1, 2, 3, 4]; rule: must fail if both are at least 10 (with seeds [0, 1, 2, 3, 4]).

| op | case | computation | min × pass normwise | min × pass elementwise | rule | tagged |
| --- | --- | --- | --- | --- | --- | --- |
| op00_saxpy | n1x | sign flipped | 2.51e+07 | 3.3e+07 | must fail | must fail |
| op00_saxpy | n1x | x and y swapped | 1.08e+07 | 3.34e+07 | must fail | must fail |
| op00_saxpy | n1x | a read as an integer | 2.51e+06 | 3.3e+06 | must fail | must fail |
| op00_saxpy | n1x | a rounded to bfloat16 | 1 | 1 | not detectable | not detectable |
| op00_saxpy | n1x | y not written | 1.26e+07 | 1.65e+07 | must fail | must fail |
| op00_saxpy | n4x | sign flipped | 2.61e+07 | 3.42e+07 | must fail | must fail |
| op00_saxpy | n4x | x and y swapped | 1.14e+07 | 3.54e+07 | must fail | must fail |
| op00_saxpy | n4x | a read as an integer | 2.61e+06 | 3.42e+06 | must fail | must fail |
| op00_saxpy | n4x | a rounded to bfloat16 | 1 | 1 | not detectable | not detectable |
| op00_saxpy | n4x | y not written | 1.3e+07 | 1.71e+07 | must fail | must fail |
| op01_relu_fwd | relu1 | mask x < 0 | 0 | 0 | not detectable | not detectable |
| op01_relu_fwd | relu2 | mask x < 0 | 0 | 0 | not detectable | not detectable |
| op01_relu_bwd | relu1 | mask x < 0 | inf | inf | must fail | must fail |
| op01_relu_bwd | relu1 | mask from dout | inf | inf | must fail | must fail |
| op01_relu_bwd | relu2 | mask x < 0 | inf | inf | must fail | must fail |
| op01_relu_bwd | relu2 | mask from dout | inf | inf | must fail | must fail |
| op01_adam | W1 | eps 0 | inf | inf | must fail | must fail |
| op01_adam | W1 | eps 1e-8 | 1.84e+04 | 5.88e+04 | must fail | must fail |
| op01_adam | W1 | eps inside the square root | 2.04e+03 | 6.53e+03 | must fail | must fail |
| op01_adam | W1 | 1 - beta in float32 | 0.807 | 1.05 | not detectable | not detectable |
| op01_adam | W1 | lr_t computed in float32 | 0.396 | 0.476 | not detectable | not detectable |
| op01_adam | W1 | lr_t rounded the other way | 0.396 | 0.476 | not detectable | not detectable |
| op01_adam | W1 | no bias correction | 6.76e+03 | 1.67e+04 | must fail | must fail |
| op01_adam | W1 | textbook bias correction | 6.26e+04 | 2e+05 | must fail | must fail |
| op01_adam | W1 | p updated with the old m | 459 | 1.2e+03 | must fail | must fail |
| op01_adam | W1 | p updated with the old v | 6.83 | 15.7 | not detectable | not detectable |
| op01_adam | b1 | eps 0 | inf | inf | must fail | must fail |
| op01_adam | b1 | eps 1e-8 | 2.05e+04 | 2.35e+04 | must fail | must fail |
| op01_adam | b1 | eps inside the square root | 2.28e+03 | 3.38e+03 | must fail | must fail |
| op01_adam | b1 | 1 - beta in float32 | 0.971 | 0.617 | not detectable | not detectable |
| op01_adam | b1 | lr_t computed in float32 | 0.535 | 0.414 | not detectable | not detectable |
| op01_adam | b1 | lr_t rounded the other way | 0.535 | 0.414 | not detectable | not detectable |
| op01_adam | b1 | no bias correction | 5.9e+03 | 1.21e+04 | must fail | must fail |
| op01_adam | b1 | textbook bias correction | 6.97e+04 | 8e+04 | must fail | must fail |
| op01_adam | b1 | p updated with the old m | 482 | 959 | must fail | must fail |
| op01_adam | b1 | p updated with the old v | 4.22 | 6.07 | not detectable | not detectable |
| op01_adam | gamma1 | eps 0 | inf | inf | must fail | must fail |
| op01_adam | gamma1 | eps 1e-8 | 1.39e+04 | 1.88e+04 | must fail | must fail |
| op01_adam | gamma1 | eps inside the square root | 1.54e+03 | 2.09e+03 | must fail | must fail |
| op01_adam | gamma1 | 1 - beta in float32 | 0.307 | 0.722 | not detectable | not detectable |
| op01_adam | gamma1 | lr_t computed in float32 | 0.307 | 0.508 | not detectable | not detectable |
| op01_adam | gamma1 | lr_t rounded the other way | 0.307 | 0.508 | not detectable | not detectable |
| op01_adam | gamma1 | no bias correction | 7.42e+03 | 1.35e+04 | must fail | must fail |
| op01_adam | gamma1 | textbook bias correction | 4.72e+04 | 6.41e+04 | must fail | must fail |
| op01_adam | gamma1 | p updated with the old m | 470 | 711 | must fail | must fail |
| op01_adam | gamma1 | p updated with the old v | 1.76 | 3.16 | not detectable | not detectable |
| op01_adam | beta1 | eps 0 | inf | inf | must fail | must fail |
| op01_adam | beta1 | eps 1e-8 | 2.07e+04 | 4.92e+04 | must fail | must fail |
| op01_adam | beta1 | eps inside the square root | 2.3e+03 | 5.7e+03 | must fail | must fail |
| op01_adam | beta1 | 1 - beta in float32 | 0.563 | 0.812 | not detectable | not detectable |
| op01_adam | beta1 | lr_t computed in float32 | 0.477 | 0.553 | not detectable | not detectable |
| op01_adam | beta1 | lr_t rounded the other way | 0.477 | 0.553 | not detectable | not detectable |
| op01_adam | beta1 | no bias correction | 8.93e+03 | 1.54e+04 | must fail | must fail |
| op01_adam | beta1 | textbook bias correction | 7.03e+04 | 1.67e+05 | must fail | must fail |
| op01_adam | beta1 | p updated with the old m | 610 | 1.2e+03 | must fail | must fail |
| op01_adam | beta1 | p updated with the old v | 3.46 | 9.65 | not detectable | not detectable |
| op01_adam | W2 | eps 0 | inf | inf | must fail | must fail |
| op01_adam | W2 | eps 1e-8 | 2.35e+04 | 9.2e+04 | must fail | must fail |
| op01_adam | W2 | eps inside the square root | 2.61e+03 | 1.02e+04 | must fail | must fail |
| op01_adam | W2 | 1 - beta in float32 | 2.01 | 1.59 | not detectable | not detectable |
| op01_adam | W2 | lr_t computed in float32 | 0.496 | 0.534 | not detectable | not detectable |
| op01_adam | W2 | lr_t rounded the other way | 0.496 | 0.534 | not detectable | not detectable |
| op01_adam | W2 | no bias correction | 7.27e+03 | 2.7e+04 | must fail | must fail |
| op01_adam | W2 | textbook bias correction | 8.01e+04 | 3.13e+05 | must fail | must fail |
| op01_adam | W2 | p updated with the old m | 559 | 1.92e+03 | must fail | must fail |
| op01_adam | W2 | p updated with the old v | 42.5 | 135 | must fail | must fail |
| op01_adam | b2 | eps 0 | inf | inf | must fail | must fail |
| op01_adam | b2 | eps 1e-8 | 1.52e+04 | 4.05e+04 | must fail | must fail |
| op01_adam | b2 | eps inside the square root | 1.69e+03 | 5.24e+03 | must fail | must fail |
| op01_adam | b2 | 1 - beta in float32 | 0.783 | 0.946 | not detectable | not detectable |
| op01_adam | b2 | lr_t computed in float32 | 0.449 | 0.467 | not detectable | not detectable |
| op01_adam | b2 | lr_t rounded the other way | 0.449 | 0.467 | not detectable | not detectable |
| op01_adam | b2 | no bias correction | 5.11e+03 | 2e+04 | must fail | must fail |
| op01_adam | b2 | textbook bias correction | 5.18e+04 | 1.38e+05 | must fail | must fail |
| op01_adam | b2 | p updated with the old m | 337 | 1.02e+03 | must fail | must fail |
| op01_adam | b2 | p updated with the old v | 2.06 | 4.86 | not detectable | not detectable |
| op01_adam | W3 | eps 0 | inf | inf | must fail | must fail |
| op01_adam | W3 | eps 1e-8 | 2e+04 | 5.23e+04 | must fail | must fail |
| op01_adam | W3 | eps inside the square root | 2.22e+03 | 5.8e+03 | must fail | must fail |
| op01_adam | W3 | 1 - beta in float32 | 0.922 | 1.05 | not detectable | not detectable |
| op01_adam | W3 | lr_t computed in float32 | 0.447 | 0.443 | not detectable | not detectable |
| op01_adam | W3 | lr_t rounded the other way | 0.447 | 0.443 | not detectable | not detectable |
| op01_adam | W3 | no bias correction | 7.63e+03 | 1.92e+04 | must fail | must fail |
| op01_adam | W3 | textbook bias correction | 6.8e+04 | 1.78e+05 | must fail | must fail |
| op01_adam | W3 | p updated with the old m | 511 | 1.48e+03 | must fail | must fail |
| op01_adam | W3 | p updated with the old v | 6.61 | 16.9 | not detectable | not detectable |
| op01_adam | b3 | eps 0 | inf | inf | must fail | must fail |
| op01_adam | b3 | eps 1e-8 | 1.25e+04 | 1.39e+04 | must fail | must fail |
| op01_adam | b3 | eps inside the square root | 1.39e+03 | 2.07e+03 | must fail | must fail |
| op01_adam | b3 | 1 - beta in float32 | 0.59 | 0.548 | not detectable | not detectable |
| op01_adam | b3 | lr_t computed in float32 | 0.333 | 0.344 | not detectable | not detectable |
| op01_adam | b3 | lr_t rounded the other way | 0.333 | 0.344 | not detectable | not detectable |
| op01_adam | b3 | no bias correction | 3.48e+03 | 1.1e+04 | must fail | must fail |
| op01_adam | b3 | textbook bias correction | 4.26e+04 | 4.72e+04 | must fail | must fail |
| op01_adam | b3 | p updated with the old m | 322 | 744 | must fail | must fail |
| op01_adam | b3 | p updated with the old v | 2.08 | 3.39 | not detectable | not detectable |
| op02_softmax_ce | model | no row-max subtraction | inf | inf | must fail | must fail |
| op02_softmax_ce | model | one global maximum | inf | inf | must fail | must fail |
| op02_softmax_ce | model | loss without +1e-7 | 2.95 | 2.77 | not detectable | not detectable |
| op02_softmax_ce | model | loss summed, not averaged | 2.81e+08 | 2.81e+08 | must fail | must fail |
| op02_softmax_ce | model | dx not divided by the batch size | 2.81e+08 | 4.27e+08 | must fail | must fail |
| op03_bn_fwd | benign | unbiased variance | 122 | 50.5 | must fail | must fail |
| op03_bn_fwd | benign | epsilon 1e-5 | 2.35e+06 | 2.42e+06 | must fail | must fail |
| op03_bn_fwd | benign | epsilon 0 | 7.1e+05 | 7.28e+05 | must fail | must fail |
| op03_bn_fwd | benign | var output after epsilon | 1.16 | 1 | not detectable | not detectable |
| op03_bn_fwd | benign | one-pass variance, sequential sums | 0.994 | 0.911 | not detectable | not detectable |
| op03_bn_fwd | benign | one-pass variance, pairwise sums | 0.994 | 0.911 | not detectable | not detectable |
| op03_bn_fwd | benign | statistics over all channels | 9.05e+06 | 6.77e+06 | must fail | must fail |
| op03_bn_fwd | benign | per-feature statistics over N | 1.38e+06 | 1.77e+06 | must fail | must fail |
| op03_bn_fwd | benign | gamma left out | 2.4e+06 | 2.64e+06 | must fail | must fail |
| op03_bn_fwd | benign | mean not subtracted | 4.27e+05 | 9.12e+05 | must fail | must fail |
| op03_bn_fwd | stress | unbiased variance | 120 | 61.9 | must fail | must fail |
| op03_bn_fwd | stress | epsilon 1e-5 | 432 | 344 | must fail | must fail |
| op03_bn_fwd | stress | epsilon 0 | 48.2 | 38.6 | must fail | must fail |
| op03_bn_fwd | stress | var output after epsilon | 2.36 | 3.03 | not detectable | not detectable |
| op03_bn_fwd | stress | one-pass variance, sequential sums | 6.75e+05 | 4.52e+05 | must fail | must fail |
| op03_bn_fwd | stress | one-pass variance, pairwise sums | 183 | 253 | must fail | must fail |
| op03_bn_fwd | stress | statistics over all channels | 1.92e+08 | 3.03e+08 | must fail | must fail |
| op03_bn_fwd | stress | per-feature statistics over N | 1.2e+06 | 2.43e+06 | must fail | must fail |
| op03_bn_fwd | stress | gamma left out | 2.2e+06 | 3.39e+06 | must fail | must fail |
| op03_bn_fwd | stress | mean not subtracted | 4.81e+07 | 1.89e+08 | must fail | must fail |
| op03_bn_bwd | benign | epsilon 1e-5 | 3.41e+04 | 3.62e+04 | must fail | must fail |
| op03_bn_bwd | benign | statistics recomputed, sequential sums | 1 | 1 | not detectable | not detectable |
| op03_bn_bwd | benign | statistics recomputed, pairwise sums | 0.0114 | 0.0171 | not detectable | not detectable |
| op03_bn_bwd | benign | mean term dropped | 20.3 | 351 | must fail | must fail |
| op03_bn_bwd | benign | variance term dropped | 300 | 3.27e+03 | must fail | must fail |
| op03_bn_bwd | benign | statistics treated as constants | 372 | 3.85e+03 | must fail | must fail |
| op03_bn_bwd | benign | dgamma from xc | 9.44e+04 | 1.59e+05 | must fail | must fail |
| op03_bn_bwd | benign | dgamma and dbeta averaged | 8.37e+04 | 6.87e+04 | must fail | must fail |
| op03_bn_bwd | stress | epsilon 1e-5 | 9.15 | 5.1 | not detectable | not detectable |
| op03_bn_bwd | stress | statistics recomputed, sequential sums | 1 | 1 | not detectable | not detectable |
| op03_bn_bwd | stress | statistics recomputed, pairwise sums | 0.0162 | 0.0143 | not detectable | not detectable |
| op03_bn_bwd | stress | mean term dropped | 76.3 | 686 | must fail | must fail |
| op03_bn_bwd | stress | variance term dropped | 401 | 3.63e+03 | must fail | must fail |
| op03_bn_bwd | stress | statistics treated as constants | 484 | 3.57e+03 | must fail | must fail |
| op03_bn_bwd | stress | dgamma from xc | 6.4e+04 | 4.79e+04 | must fail | must fail |
| op03_bn_bwd | stress | dgamma and dbeta averaged | 1.28e+05 | 5.34e+04 | must fail | must fail |
| op03_bias_grad | conv1 | mean instead of sum | 1.1e+05 | 8.43e+04 | must fail | must fail |
| op03_bias_grad | conv1 | other layout | 1.18e+05 | 1.46e+05 | must fail | must fail |
| op03_bias_grad | affine1 | mean instead of sum | 1.96e+06 | 9.91e+05 | must fail | must fail |
| op03_bias_grad | affine1 | other layout | 3.21e+06 | 2.79e+06 | must fail | must fail |
| op03_bias_grad | affine2 | mean instead of sum | 2.32e+06 | 1.64e+06 | must fail | must fail |
| op03_bias_grad | affine2 | other layout | 2.66e+06 | 4.83e+06 | must fail | must fail |
| op04_gemm_tn | conv1 | transpose flag missed | 1.19e+05 | 1.49e+05 | must fail | must fail |
| op04_gemm_tn | conv1 | c written transposed | 1.31e+05 | 1.62e+05 | must fail | must fail |
| op04_gemm_tn | conv1 | last k skipped | 239 | 734 | must fail | must fail |
| op04_gemm_tn | affine1 | transpose flag missed | 2.39e+06 | 3.86e+06 | must fail | must fail |
| op04_gemm_tn | affine1 | c written transposed | 2.36e+06 | 3.91e+06 | must fail | must fail |
| op04_gemm_tn | affine1 | last k skipped | 2.48e+05 | 6.12e+05 | must fail | must fail |
| op04_gemm_nt | affine1 | transpose flag missed | 3.13e+06 | 3.74e+06 | must fail | must fail |
| op04_gemm_nt | affine1 | c written transposed | 2.66e+06 | 3.8e+06 | must fail | must fail |
| op04_gemm_nt | affine1 | last k skipped | 4.05e+05 | 7.11e+05 | must fail | must fail |
| op04_gemm_nt | affine2 | transpose flag missed | 9.24e+06 | 1.15e+07 | must fail | must fail |
| op04_gemm_nt | affine2 | c written transposed | 7.85e+06 | 1.19e+07 | must fail | must fail |
| op04_gemm_nt | affine2 | last k skipped | 2.94e+06 | 4.06e+06 | must fail | must fail |
| op05_im2col | model | column order (filter row, filter column, channel) | 0 | 0 | not detectable | not detectable |
| op05_im2col | model | window transposed | inf | inf | must fail | must fail |
| op05_im2col | model | positions transposed | inf | inf | must fail | must fail |
| op05_col2im | conv1 | overwrite instead of add | 3.78e+06 | 1.83e+06 | must fail | must fail |
| op05_col2im | conv1 | window transposed | 4.54e+06 | 7.8e+06 | must fail | must fail |
| op05_col2im | pool1 | overwrite instead of add | 0 | 0 | not detectable | not detectable |
| op05_col2im | pool1 | window transposed | inf | inf | must fail | must fail |
| int_gemm_nn | conv1 | transpose flag missed | 4.61e+06 | 6.74e+06 | must fail | must fail |
| int_gemm_nn | conv1 | c written transposed | 4.18e+06 | 7.48e+06 | must fail | must fail |
| int_gemm_nn | conv1 | last k skipped | 6.27e+05 | 1.77e+06 | must fail | must fail |
| int_gemm_nn | affine1 | transpose flag missed | 4.53e+05 | 6.57e+05 | must fail | must fail |
| int_gemm_nn | affine1 | c written transposed | 4.16e+05 | 6.98e+05 | must fail | must fail |
| int_gemm_nn | affine1 | last k skipped | 8.57e+03 | 1.26e+04 | must fail | must fail |
| int_gemm_nn | affine2 | transpose flag missed | 3.48e+06 | 4.49e+06 | must fail | must fail |
| int_gemm_nn | affine2 | c written transposed | 3.63e+06 | 4.5e+06 | must fail | must fail |
| int_gemm_nn | affine2 | last k skipped | 3.74e+05 | 5.64e+05 | must fail | must fail |
| int_maxpool_fwd | model | output rows and columns swapped | inf | inf | must fail | must fail |
| int_maxpool_bwd | model | split among tied maxima | inf | inf | must fail | must fail |
| int_maxpool_bwd | model | to the last maximum | inf | inf | must fail | must fail |
| int_maxpool_bwd | model | first maximum in column-major order | inf | inf | must fail | must fail |
| int_bias_add | conv1 | other layout | 1.26e+07 | 5.01e+07 | must fail | must fail |
| int_bias_add | affine1 | other layout | 1.38e+07 | 5.39e+07 | must fail | must fail |
| int_bias_add | affine2 | other layout | 1.2e+07 | 4.25e+07 | must fail | must fail |
