`uv run python -m tests.fp32_candidates --tolerances --seed 0 --seed 1 --seed 2 --seed 3 --seed 4`

Measured in (the fields of ref/dump.py's environment record that can change these figures):
- python: CPython 3.12.12
- numpy: 2.5.5
- numpy exp float32: X86_V3
- numpy exp float64: X86_V3
- numpy log float32: X86_V3
- numpy log float64: X86_V3
- blas: openblas libscipy_openblas 0.3.34.237.2 Haswell

Batch sizes [100, 128], seeds [0, 1, 2, 3, 4].

The tolerance rule (tests/fp32_candidates.py, "Tolerances"), from the must-pass computations only. Per op and output, against the file the op is judged by (ref; fp64 for BatchNorm): s, the largest elementwise measure of a must-pass result, and where; r0 = max(s, u), u = 2**-24; a0, the smallest atol with which isclose(r0, atol) passes every must-pass result; rule: EQUAL if s = 0 against fp32, else isclose(ceil2(3 r0), ceil2(3 a0)), rounded up to two significant digits. s, r0 and a0 are exact (repr). tests/tolerances.py: the key's entry now. ratio: max |a - e| / bound at that entry (x / 0 = inf, 0 / 0 = 0; inf for a non-finite result), the largest over a computation's outputs; a ratio above 1 fails. d: max |a - e| against the fp32 and the fp64 file. A must-fail instance counts at the output of its largest ratio ("caught here").

## Per output (key fake/fp32/det)

| op | output | ref | abs(e), nonzero min .. max | s | s from (case, seed, computation) | r0 | a0 | rule | tests/tolerances.py | must-pass max d (fp32 / fp64) | must-pass max ratio | must-fail caught here | smallest must-fail ratio there (computation, case, seed) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| op00_saxpy | y | fp32 | 4.02e-07 .. 14.7 | 1.1722864481593165e-07 | n4x, seed 4, fused multiply-add | 1.1722864481593165e-07 | 3.1564264625069084e-07 | fp32 isclose(rtol=3.6e-07, atol=9.5e-07) | fp32 isclose(rtol=3.6e-07, atol=9.5e-07) | 9.54e-07 / 9.54e-07 | 0.328 | 8 | 7.98e+05 (a read as an integer, n1x, seed 3) |
| op01_relu_fwd | out | fp32 | 8.73e-08 .. 5.47 | 0.0 | relu1_b100, seed 0, x where x > 0, else 0 | - | - | EQUAL | EQUAL | 0 / 0 | 0 | 0 | - |
| op01_relu_bwd | dx | fp32 | 6.55e-08 .. 5.33 | 0.0 | relu1_b100, seed 0, dout where x > 0, else 0 | - | - | EQUAL | EQUAL | 0 / 0 | 0 | 4 | inf (mask x < 0, relu1_b100, seed 0) |
| op01_adam | p | fp32 | 1.59e-06 .. 5.09 | 5.919572755654691e-08 | W2, seed 0, textbook moment updates | 5.960464477539063e-08 | 5.876643882629651e-08 | fp32 isclose(rtol=1.8e-07, atol=1.8e-07) | fp32 isclose(rtol=1.8e-07, atol=1.8e-07) | 1.19e-07 / 2.35e-07 | 0.329 | 49 | 77.8 (p updated with the old v, W2, seed 1) |
| op01_adam | m | fp32 | 2.67e-14 .. 4.58 | 1.3155361759519716e-07 | W2, seed 2, textbook moment updates | 1.3155361759519716e-07 | 9.246684376908926e-08 | fp32 isclose(rtol=4e-07, atol=2.8e-07) | fp32 isclose(rtol=4e-07, atol=2.8e-07) | 4.77e-07 / 3.10e-07 | 0.329 | 0 | - |
| op01_adam | v | fp32 | 3.49e-19 .. 1.51 | 6.775676806359021e-08 | gamma1, seed 1, textbook moment updates | 6.775676806359021e-08 | 5.145246494653775e-08 | fp32 isclose(rtol=2.1e-07, atol=1.6e-07) | fp32 isclose(rtol=2.1e-07, atol=1.6e-07) | 1.19e-07 / 1.38e-07 | 0.322 | 0 | - |
| op02_softmax_ce | loss | fp32 | 2.66 .. 2.84 | 1.7156572597179116e-07 | model_b100, seed 3, row max, sequential sums | 1.7156572597179116e-07 | 4.76837158203125e-07 | fp32 isclose(rtol=5.2e-07, atol=1.5e-06) | fp32 isclose(rtol=5.2e-07, atol=1.5e-06) | 9.54e-07 / 9.78e-07 | 0.324 | 3 | 9.19e+07 (loss summed, not averaged, model_b100, seed 0) |
| op02_softmax_ce | dx | fp32 | 1.31e-05 .. 9.98e-03 | 1.6613738973517815e-07 | model_b100, seed 3, row max, sequential sums | 1.6613738973517815e-07 | 5.258750683089531e-10 | fp32 isclose(rtol=5e-07, atol=1.6e-09) | fp32 isclose(rtol=5e-07, atol=1.6e-09) | 1.40e-09 / 1.43e-09 | 0.331 | 1 | 1.5e+08 (dx not divided by the batch size, model_b100, seed 4) |
| op03_bn_fwd | out | fp64 | 1.54e-04 .. 8.05 | 2.2026873442872817e-07 | benign_b128, seed 1, two-pass, sequential sums | 2.2026873442872817e-07 | 3.1972129393101747e-07 | fp64 isclose(rtol=6.7e-07, atol=9.6e-07) | fp64 isclose(rtol=6.7e-07, atol=9.6e-07) | 0 / 9.00e-07 | 0.332 | 10 | 10.7 (epsilon 0, stress_b128, seed 0) |
| op03_bn_fwd | mean | fp64 | 2.44e-04 .. 22.5 | 0.0 | benign_b100, seed 0, two-pass, sequential sums | 5.960464477539063e-08 | 0.0 | fp64 isclose(rtol=1.8e-07, atol=0.0) | fp64 isclose(rtol=1.8e-07, atol=0.0) | 0 / 0 | 0 | 4 | inf (statistics over all channels, benign_b100, seed 0) |
| op03_bn_fwd | var | fp64 | 3.77e-06 .. 16.4 | 3.9925539021950725e-08 | stress_b100, seed 4, two-pass, sequential sums | 5.960464477539063e-08 | 0.0 | fp64 isclose(rtol=1.8e-07, atol=0.0) | fp64 isclose(rtol=1.8e-07, atol=0.0) | 0 / 8.99e-07 | 0.328 | 4 | 75.5 (unbiased variance, benign_b128, seed 1) |
| op03_bn_bwd | dx | fp64 | 4.97e-09 .. 3.4e+03 | 8.454968069231289e-07 | benign_b128, seed 2, given statistics, sequential sums | 8.454968069231289e-07 | 0.00015700838480032844 | fp64 isclose(rtol=2.6e-06, atol=0.00048) | fp64 isclose(rtol=2.6e-06, atol=0.00048) | 4.88e-04 / 3.99e-04 | 0.327 | 7 | 24.2 (mean term dropped, stress_b128, seed 4) |
| op03_bn_bwd | dgamma | fp64 | 0.0589 .. 839 | 1.0496868734087709e-05 | benign_b128, seed 3, given statistics, sequential sums | 1.0496868734087709e-05 | 0.0034014018199638985 | fp64 isclose(rtol=3.2e-05, atol=0.011) | fp64 isclose(rtol=3.2e-05, atol=0.011) | 9.22e-03 / 9.18e-03 | 0.314 | 4 | 9.04e+03 (dgamma from xc, stress_b100, seed 2) |
| op03_bn_bwd | dbeta | fp64 | 0.417 .. 686 | 1.2916023323925553e-05 | stress_b128, seed 3, given statistics, sequential sums | 1.2916023323925553e-05 | 0.0037290621069896225 | fp64 isclose(rtol=3.9e-05, atol=0.012) | fp64 isclose(rtol=3.9e-05, atol=0.012) | 6.59e-03 / 6.58e-03 | 0.314 | 1 | 1.64e+04 (dgamma and dbeta averaged, stress_b100, seed 4) |
| op03_bias_grad | db | fp32 | 9.93e-03 .. 987 | 8.754829518894622e-06 | conv1_b128, seed 1, pairwise sum over the rows | 8.754829518894622e-06 | 0.0028478350652576395 | fp32 isclose(rtol=2.7e-05, atol=0.0086) | fp32 isclose(rtol=2.7e-05, atol=0.0086) | 7.11e-03 / 7.12e-03 | 0.327 | 6 | 1.64e+03 (mean instead of sum, affine2_b100, seed 3) |
| op04_gemm_tn | c | fp32 | 8.90e-07 .. 1.13e+03 | 1.5858629764514307e-05 | conv1_b128, seed 0, sequential over k | 1.5858629764514307e-05 | 0.004232203200595101 | fp32 isclose(rtol=4.8e-05, atol=0.013) | fp32 isclose(rtol=4.8e-05, atol=0.013) | 0.0107 / 0.0105 | 0.326 | 6 | 149 (last k skipped, conv1_b128, seed 1) |
| op04_gemm_nt | c | fp32 | 1.37e-07 .. 58 | 1.1292624495102926e-06 | affine1_b128, seed 4, pairwise over k | 1.1292624495102926e-06 | 1.1297523104038734e-05 | fp32 isclose(rtol=3.4e-06, atol=3.4e-05) | fp32 isclose(rtol=3.4e-06, atol=3.4e-05) | 2.29e-05 / 2.51e-05 | 0.332 | 6 | 1.3e+05 (last k skipped, affine2_b100, seed 4) |
| op05_im2col | col | fp32 | 9.33e-08 .. 5.14 | 0.0 | model_b100, seed 0, gather from a window view | - | - | EQUAL | EQUAL | 0 / 0 | 0 | 2 | inf (window transposed, model_b100, seed 0) |
| op05_col2im | dx | fp32 | 8.30e-08 .. 23.6 | 5.220483515938532e-07 | conv1_b100, seed 2, scatter-add, offsets reversed | 5.220483515938532e-07 | 2.2430047968723465e-06 | fp32 isclose(rtol=1.6e-06, atol=6.8e-06) | fp32 isclose(rtol=1.6e-06, atol=6.8e-06) | 7.63e-06 / 5.67e-06 | 0.33 | 3 | 5.85e+05 (overwrite instead of add, conv1_b100, seed 3) |
| int_gemm_nn | c | fp32 | 7.83e-08 .. 306 | 5.5029254854705025e-06 | affine1_b100, seed 4, sequential over k | 5.5029254854705025e-06 | 0.0003602783482728596 | fp32 isclose(rtol=1.7e-05, atol=0.0011) | fp32 isclose(rtol=1.7e-05, atol=0.0011) | 8.09e-04 / 8.01e-04 | 0.326 | 9 | 3.13e+03 (last k skipped, affine2_b100, seed 0) |
| int_maxpool_fwd | out | fp32 | 4.77e-07 .. 0.824 | 0.0 | model_b100, seed 0, max over each window | - | - | EQUAL | EQUAL | 0 / 0 | 0 | 1 | inf (output rows and columns swapped, model_b100, seed 0) |
| int_maxpool_bwd | dx | fp32 | 4.33e-07 .. 5.46 | 0.0 | model_b100, seed 0, to the first maximum | - | - | EQUAL | EQUAL | 0 / 0 | 0 | 3 | inf (split among tied maxima, model_b100, seed 0) |
| int_bias_add | out | fp32 | 1.15e-07 .. 7.38 | 0.0 | conv1_b100, seed 0, x + b per row | - | - | EQUAL | EQUAL | 0 / 2.38e-07 | 0 | 3 | inf (other layout, conv1_b100, seed 0) |

## Per op

| op | must-pass max ratio (computation, case, seed) | must-fail min ratio (computation, case, seed) | must-fail combinations | not caught |
| --- | --- | --- | --- | --- |
| op00_saxpy | 0.328 (fused multiply-add, n4x, seed 4) | 7.98e+05 (a read as an integer, n1x, seed 3) | 8 | 0 |
| op01_relu_fwd | 0 (x where x > 0, else 0, relu1_b100, seed 0) | none | 0 | 0 |
| op01_relu_bwd | 0 (dout where x > 0, else 0, relu1_b100, seed 0) | inf (mask x < 0, relu1_b100, seed 0) | 4 | 0 |
| op01_adam | 0.329 (textbook moment updates, W2, seed 2) | 77.8 (p updated with the old v, W2, seed 1) | 49 | 0 |
| op02_softmax_ce | 0.331 (row max, sequential sums, model_b100, seed 3) | 9.19e+07 (loss summed, not averaged, model_b100, seed 0) | 4 | 0 |
| op03_bn_fwd | 0.332 (two-pass, sequential sums, benign_b128, seed 1) | 10.7 (epsilon 0, stress_b128, seed 0) | 16 | 0 |
| op03_bn_bwd | 0.327 (given statistics, sequential sums, benign_b128, seed 2) | 24.2 (mean term dropped, stress_b128, seed 4) | 11 | 0 |
| op03_bias_grad | 0.327 (pairwise sum over the rows, conv1_b128, seed 1) | 1.64e+03 (mean instead of sum, affine2_b100, seed 3) | 6 | 0 |
| op04_gemm_tn | 0.326 (sequential over k, conv1_b128, seed 0) | 149 (last k skipped, conv1_b128, seed 1) | 6 | 0 |
| op04_gemm_nt | 0.332 (pairwise over k, affine1_b128, seed 4) | 1.3e+05 (last k skipped, affine2_b100, seed 4) | 6 | 0 |
| op05_im2col | 0 (gather from a window view, model_b100, seed 0) | inf (window transposed, model_b100, seed 0) | 2 | 0 |
| op05_col2im | 0.33 (scatter-add, offsets reversed, conv1_b100, seed 2) | 5.85e+05 (overwrite instead of add, conv1_b100, seed 3) | 3 | 0 |
| int_gemm_nn | 0.326 (sequential over k, affine1_b100, seed 4) | 3.13e+03 (last k skipped, affine2_b100, seed 0) | 9 | 0 |
| int_maxpool_fwd | 0 (max over each window, model_b100, seed 0) | inf (output rows and columns swapped, model_b100, seed 0) | 1 | 0 |
| int_maxpool_bwd | 0 (to the first maximum, model_b100, seed 0) | inf (split among tied maxima, model_b100, seed 0) | 3 | 0 |
| int_bias_add | 0 (x + b per row, conv1_b100, seed 0) | inf (other layout, conv1_b100, seed 0) | 3 | 0 |

## Must-fail computations not caught

none

## Not detectable, and correct other

Ratios at the table's values; not required either way.

| op | case label | computation | expected | smallest ratio | largest ratio |
| --- | --- | --- | --- | --- | --- |
| op00_saxpy | n1x | a rounded to bfloat16 | not detectable | 0 | 0 |
| op00_saxpy | n4x | a rounded to bfloat16 | not detectable | 0 | 0 |
| op01_relu_fwd | relu1 | mask x < 0 | not detectable | 0 | 0 |
| op01_relu_fwd | relu2 | mask x < 0 | not detectable | 0 | 0 |
| op01_adam | W1 | 1 - beta in float32 | not detectable | 0.315 | 0.603 |
| op01_adam | W1 | lr_t computed in float32 | not detectable | 0.277 | 0.411 |
| op01_adam | W1 | lr_t rounded the other way | not detectable | 0 | 0.0384 |
| op01_adam | W1 | p updated with the old v | not detectable | 7.52 | 16.5 |
| op01_adam | b1 | 1 - beta in float32 | not detectable | 0.256 | 0.328 |
| op01_adam | b1 | lr_t computed in float32 | not detectable | 0 | 0.182 |
| op01_adam | b1 | lr_t rounded the other way | not detectable | 0 | 0.037 |
| op01_adam | b1 | p updated with the old v | not detectable | 1.78 | 11 |
| op01_adam | gamma1 | 1 - beta in float32 | not detectable | 0.2 | 0.288 |
| op01_adam | gamma1 | lr_t computed in float32 | not detectable | 0.0676 | 0.33 |
| op01_adam | gamma1 | lr_t rounded the other way | not detectable | 0 | 0 |
| op01_adam | gamma1 | p updated with the old v | not detectable | 0.779 | 3.19 |
| op01_adam | beta1 | 1 - beta in float32 | not detectable | 0.164 | 0.309 |
| op01_adam | beta1 | lr_t computed in float32 | not detectable | 0.0371 | 0.217 |
| op01_adam | beta1 | lr_t rounded the other way | not detectable | 0 | 0 |
| op01_adam | beta1 | p updated with the old v | not detectable | 2.4 | 10.2 |
| op01_adam | W2 | 1 - beta in float32 | not detectable | 0.872 | 0.922 |
| op01_adam | W2 | lr_t computed in float32 | not detectable | 0.44 | 0.441 |
| op01_adam | W2 | lr_t rounded the other way | not detectable | 0.33 | 0.437 |
| op01_adam | b2 | 1 - beta in float32 | not detectable | 0.303 | 0.321 |
| op01_adam | b2 | lr_t computed in float32 | not detectable | 0.0665 | 0.322 |
| op01_adam | b2 | lr_t rounded the other way | not detectable | 0 | 3.23e-04 |
| op01_adam | b2 | p updated with the old v | not detectable | 1.88 | 22.7 |
| op01_adam | W3 | 1 - beta in float32 | not detectable | 0.371 | 0.432 |
| op01_adam | W3 | lr_t computed in float32 | not detectable | 0.232 | 0.42 |
| op01_adam | W3 | lr_t rounded the other way | not detectable | 0 | 0.0371 |
| op01_adam | W3 | p updated with the old v | not detectable | 7.28 | 35.5 |
| op01_adam | b3 | 1 - beta in float32 | not detectable | 0.0629 | 0.332 |
| op01_adam | b3 | lr_t computed in float32 | not detectable | 0 | 0.114 |
| op01_adam | b3 | lr_t rounded the other way | not detectable | 0 | 0 |
| op01_adam | b3 | p updated with the old v | not detectable | 0.585 | 25.9 |
| op02_softmax_ce | model | loss without +1e-7 | not detectable | 0.724 | 1.06 |
| op03_bn_fwd | benign | Welford, sequential | correct, other | inf | inf |
| op03_bn_fwd | benign | var output after epsilon | not detectable | 1.46e+06 | 1.48e+06 |
| op03_bn_fwd | benign | one-pass variance, sequential sums | not detectable | 0.289 | 0.332 |
| op03_bn_fwd | benign | one-pass variance, pairwise sums | not detectable | 0.289 | 0.332 |
| op03_bn_fwd | stress | Welford, sequential | correct, other | inf | inf |
| op03_bn_fwd | stress | var output after epsilon | not detectable | 88.2 | 89.8 |
| op03_bn_bwd | benign | statistics recomputed, sequential sums | not detectable | 0.121 | 0.327 |
| op03_bn_bwd | benign | statistics recomputed, pairwise sums | not detectable | 0.0523 | 0.0717 |
| op03_bn_bwd | stress | epsilon 1e-5 | not detectable | 2.51 | 3.57 |
| op03_bn_bwd | stress | statistics recomputed, sequential sums | not detectable | 0.104 | 0.314 |
| op03_bn_bwd | stress | statistics recomputed, pairwise sums | not detectable | 4.36e-03 | 6.85e-03 |
| op05_im2col | model | column order (filter row, filter column, channel) | not detectable | 0 | 0 |
| op05_col2im | pool1 | overwrite instead of add | not detectable | 0 | 0 |

## Margin: values fitted to some seeds (M = 1, not rounded), applied to the others

| fitted to seeds | held out | largest must-pass ratio on the held-out seeds (op, output, computation, case, seed) |
| --- | --- | --- |
| 1, 2, 3, 4 | 0 | 1.24 (op04_gemm_tn, c, sequential over k, conv1_b128, seed 0) |
| 0, 2, 3, 4 | 1 | 1.43 (op03_bias_grad, db, pairwise sum over the rows, conv1_b128, seed 1) |
| 0, 1, 3, 4 | 2 | 2.23 (op03_bn_bwd, dx, given statistics, sequential sums, benign_b128, seed 2) |
| 0, 1, 2, 4 | 3 | 1.67 (op03_bn_bwd, dbeta, given statistics, sequential sums, stress_b128, seed 3) |
| 0, 1, 2, 3 | 4 | 1.14 (int_gemm_nn, c, sequential over k, affine1_b100, seed 4) |
| 0 | 1, 2, 3, 4 | 5.28 (op03_bn_bwd, dx, given statistics, sequential sums, benign_b128, seed 2) |

## One isclose for every op and output (why the tables are per output)

Of 131 must-fail combinations (op, case label, computation); best rtol marked *.

| rtol | smallest atol passing every must-pass result | must-fail combinations passed | by op |
| --- | --- | --- | --- |
| 0 | 0.0107 | 41 | op01_adam 36, op03_bn_fwd 5 |
| 1.00e-09 | 0.0107 | 41 | op01_adam 36, op03_bn_fwd 5 |
| 1.00e-08 | 0.0107 | 41 | op01_adam 36, op03_bn_fwd 5 |
| 1.00e-07 | 0.0106 | 41 | op01_adam 36, op03_bn_fwd 5 |
| 1.00e-06 | 0.0101 | 40 | op01_adam 35, op03_bn_fwd 5 |
| 1.00e-05 | 4.76e-03 | 35 | op01_adam 30, op03_bn_fwd 5 |
| 1.00e-04 | 2.08e-03 | 30 | op01_adam 25, op03_bn_fwd 5 |
| 2.00e-04 * | 1.56e-03 | 26 | op01_adam 21, op03_bn_fwd 5 |
| 1.00e-03 | 1.30e-03 | 27 | op01_adam 22, op03_bn_fwd 5 |
| 0.01 | 1.15e-03 | 35 | op01_adam 30, op03_bn_fwd 5 |
| 0.1 | 1.79e-05 | 36 | op01_adam 31, op03_bn_fwd 5 |
| 1 | 1.08e-06 | 47 | op01_adam 36, op03_bn_fwd 5, op03_bn_bwd 2, op03_bias_grad 3, op04_gemm_tn 1 |
