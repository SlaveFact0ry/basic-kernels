`uv run python -m tests.fp32_candidates --tt-bf16 --tolerances --seed 0 --seed 1 --seed 2 --seed 3 --seed 4`

Measured in (the fields of ref/dump.py's environment record that can change these figures):
- python: CPython 3.12.12
- numpy: 2.5.5
- numpy exp float32: X86_V3
- numpy exp float64: X86_V3
- numpy log float32: X86_V3
- numpy log float64: X86_V3
- blas: openblas libscipy_openblas 0.3.34.237.2 Haswell

Batch sizes [100, 128], seeds [0, 1, 2, 3, 4].

Model: the Tenstorrent bfloat16 model (--tt-bf16). Every float32 input rounded to bfloat16 (ref/bf16_case.py, round_to_bf16; the labels as they are), both expected outputs recomputed from those inputs (ref/bf16_case.py, reference_outputs), every computation in float32 on them, and each of its outputs rounded to bfloat16 once. Every d, s and ratio below is against the recomputed expected outputs.

The tolerance rule (tests/fp32_candidates.py, "Tolerances"), from the must-pass computations only. Per op and output, against the file the op is judged by (ref; fp64 for BatchNorm): s, the largest elementwise measure of a must-pass result, and where; r0 = max(s, u), u = 2**-24; a0, the smallest atol with which isclose(r0, atol) passes every must-pass result; rule: EQUAL if s = 0 against fp32, else isclose(ceil2(3 r0), ceil2(3 a0)), rounded up to two significant digits. s, r0 and a0 are exact (repr). tests/tolerances.py: the key's entry now. ratio: max |a - e| / bound at that entry (x / 0 = inf, 0 / 0 = 0; inf for a non-finite result), the largest over a computation's outputs; a ratio above 1 fails. d: max |a - e| against the fp32 and the fp64 file. A must-fail instance counts at the output of its largest ratio ("caught here").

## Per output (key tt/bf16/det)

| op | output | ref | abs(e), nonzero min .. max | s | s from (case, seed, computation) | r0 | a0 | rule | tests/tolerances.py | must-pass max d (fp32 / fp64) | must-pass max ratio | must-fail caught here | smallest must-fail ratio there (computation, case, seed) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| op00_saxpy | y | fp32 | 3.10e-06 .. 14.7 | 0.0029151413825024594 | n1x, seed 4, a*x + y | 0.0029151413825024594 | 0.007837770771777122 | fp32 isclose(rtol=0.0088, atol=0.024) | fp32 isclose(rtol=0.0088, atol=0.024) | 0.0312 / 0.0312 | 0.33 | 8 | 31.6 (a read as an integer, n1x, seed 3) |
| op01_relu_fwd | out | fp32 | 8.71e-08 .. 5.47 | 0.0 | relu1_b100, seed 0, x where x > 0, else 0 | - | - | EQUAL | EQUAL | 0 / 0 | 0 | 0 | - |
| op01_relu_bwd | dx | fp32 | 6.57e-08 .. 5.34 | 0.0 | relu1_b100, seed 0, dout where x > 0, else 0 | - | - | EQUAL | EQUAL | 0 / 0 | 0 | 4 | inf (mask x < 0, relu1_b100, seed 0) |
| op01_adam | p | fp32 | 4.89e-07 .. 5.09 | 0.0011385491889873756 | W2, seed 4, CONTEXT §4 with the manifest's scalars | 0.0011385491889873756 | 0.001139736884265026 | fp32 isclose(rtol=0.0035, atol=0.0035) | fp32 isclose(rtol=0.0035, atol=0.0035) | 1.83e-03 / 1.83e-03 | 0.326 | 36 | 0.109 (eps inside the square root, b3, seed 3) |
| op01_adam | m | fp32 | 2.66e-14 .. 4.58 | 0.0031042717714945497 | W2, seed 2, CONTEXT §4 with the manifest's scalars | 0.0031042717714945497 | 0.002181907796508443 | fp32 isclose(rtol=0.0094, atol=0.0066) | fp32 isclose(rtol=0.0094, atol=0.0066) | 0.0148 / 0.0148 | 0.33 | 13 | 0.118 (eps inside the square root, beta1, seed 2) |
| op01_adam | v | fp32 | 3.49e-19 .. 1.52 | 0.0021489170295512987 | W2, seed 3, CONTEXT §4 with the manifest's scalars | 0.0021489170295512987 | 0.0017323330643031947 | fp32 isclose(rtol=0.0065, atol=0.0052) | fp32 isclose(rtol=0.0065, atol=0.0052) | 3.91e-03 / 3.91e-03 | 0.332 | 19 | 0.176 (eps inside the square root, beta1, seed 3) |
| op02_softmax_ce | loss | fp32 | 2.7 .. 2.86 | 0.0012726449008890275 | model_b100, seed 3, row max, sequential sums | 0.0012726449008890275 | 0.003609895706176758 | fp32 isclose(rtol=0.0039, atol=0.011) | fp32 isclose(rtol=0.0039, atol=0.011) | 7.22e-03 / 7.22e-03 | 0.327 | 3 | 1.24e+04 (loss summed, not averaged, model_b100, seed 2) |
| op02_softmax_ce | dx | fp32 | 9.54e-06 .. 9.98e-03 | 0.002476053124930641 | model_b100, seed 1, row max, sequential sums | 0.002476053124930641 | 7.900006367895695e-06 | fp32 isclose(rtol=0.0075, atol=2.4e-05) | fp32 isclose(rtol=0.0075, atol=2.4e-05) | 3.05e-05 / 3.05e-05 | 0.33 | 1 | 9.98e+03 (dx not divided by the batch size, model_b100, seed 2) |
| op03_bn_fwd | out | fp64 | 4.98e-05 .. 8.05 | 0.002862761141025761 | benign_b128, seed 4, two-pass, sequential sums | 0.002862761141025761 | 0.003985523279199281 | fp64 isclose(rtol=0.0086, atol=0.012) | fp64 isclose(rtol=0.0086, atol=0.012) | 0.0236 / 0.0236 | 0.333 | 14 | 0.302 (unbiased variance, stress_b100, seed 4) |
| op03_bn_fwd | mean | fp64 | 2.44e-04 .. 22.5 | 0.0 | benign_b100, seed 0, two-pass, sequential sums | 5.960464477539063e-08 | 0.0 | fp64 isclose(rtol=1.8e-07, atol=0.0) | fp64 isclose(rtol=1.8e-07, atol=0.0) | 0 / 0 | 0 | 4 | inf (statistics over all channels, benign_b100, seed 0) |
| op03_bn_fwd | var | fp64 | 3.77e-06 .. 16.4 | 0.002699488541238615 | benign_b128, seed 4, two-pass, sequential sums | 0.002699488541238615 | 0.01774017905763596 | fp64 isclose(rtol=0.0081, atol=0.054) | fp64 isclose(rtol=0.0081, atol=0.054) | 0.0614 / 0.0614 | 0.332 | 1 | 0.332 (unbiased variance, benign_b128, seed 4) |
| op03_bn_bwd | dx | fp64 | 6.25e-09 .. 3.41e+03 | 0.0034838174279451105 | benign_b128, seed 0, given statistics, sequential sums | 0.0034838174279451105 | 0.7278755200746101 | fp64 isclose(rtol=0.011, atol=2.2) | fp64 isclose(rtol=0.011, atol=2.2) | 8 / 8 | 0.318 | 4 | 0.336 (mean term dropped, benign_b128, seed 2) |
| op03_bn_bwd | dgamma | fp64 | 0.659 .. 840 | 0.002291446474981218 | benign_b100, seed 2, given statistics, sequential sums | 0.002291446474981218 | 0.7123900825619944 | fp64 isclose(rtol=0.0069, atol=2.2) | fp64 isclose(rtol=0.0069, atol=2.2) | 1.89 / 1.89 | 0.329 | 8 | 0.236 (mean term dropped, stress_b100, seed 1) |
| op03_bn_bwd | dbeta | fp64 | 0.917 .. 686 | 0.0024078671572451494 | benign_b128, seed 0, given statistics, sequential sums | 0.0024078671572451494 | 0.6573253080263513 | fp64 isclose(rtol=0.0073, atol=2.0) | fp64 isclose(rtol=0.0073, atol=2.0) | 1.97 / 1.97 | 0.329 | 5 | 0.207 (mean term dropped, stress_b100, seed 3) |
| op03_bias_grad | db | fp32 | 1.46e-03 .. 986 | 0.00275807090914079 | affine1_b100, seed 1, sequential sum over the rows | 0.00275807090914079 | 0.48773094859851307 | fp32 isclose(rtol=0.0083, atol=1.5) | fp32 isclose(rtol=0.0083, atol=1.5) | 1.91 / 1.91 | 0.33 | 6 | 9.09 (mean instead of sum, affine2_b100, seed 3) |
| op04_gemm_tn | c | fp32 | 2.74e-06 .. 1.13e+03 | 0.0029606300518399244 | affine1_b100, seed 3, BLAS | 0.0029606300518399244 | 0.44377712179642437 | fp32 isclose(rtol=0.0089, atol=1.4) | fp32 isclose(rtol=0.0089, atol=1.4) | 2 / 2 | 0.329 | 6 | 1.25 (last k skipped, conv1_b128, seed 1) |
| op04_gemm_nt | c | fp32 | 3.10e-06 .. 57.9 | 0.0029601718917820923 | affine1_b100, seed 2, BLAS | 0.0029601718917820923 | 0.029486103414839884 | fp32 isclose(rtol=0.0089, atol=0.089) | fp32 isclose(rtol=0.0089, atol=0.089) | 0.125 / 0.125 | 0.332 | 6 | 49.9 (last k skipped, affine2_b100, seed 4) |
| op05_im2col | col | fp32 | 9.31e-08 .. 5.12 | 0.0 | model_b100, seed 0, gather from a window view | - | - | EQUAL | EQUAL | 0 / 0 | 0 | 2 | inf (window transposed, model_b100, seed 0) |
| op05_col2im | dx | fp32 | 8.29e-08 .. 23.6 | 0.0030449296301980544 | conv1_b100, seed 4, scatter-add, offsets in order | 0.0030449296301980544 | 0.013088502994180497 | fp32 isclose(rtol=0.0092, atol=0.04) | fp32 isclose(rtol=0.0092, atol=0.04) | 0.0624 / 0.0624 | 0.33 | 3 | 101 (overwrite instead of add, conv1_b100, seed 3) |
| int_gemm_nn | c | fp32 | 1.19e-07 .. 306 | 0.002986636950664097 | conv1_b128, seed 3, BLAS | 0.002986636950664097 | 0.11501530772832175 | fp32 isclose(rtol=0.009, atol=0.35) | fp32 isclose(rtol=0.009, atol=0.35) | 0.631 / 0.631 | 0.331 | 9 | 9.62 (last k skipped, affine2_b100, seed 0) |
| int_maxpool_fwd | out | fp32 | 4.77e-07 .. 0.824 | 0.0 | model_b100, seed 0, max over each window | - | - | EQUAL | EQUAL | 0 / 0 | 0 | 1 | inf (output rows and columns swapped, model_b100, seed 0) |
| int_maxpool_bwd | dx | fp32 | 4.32e-07 .. 5.47 | 0.0 | model_b100, seed 0, to the first maximum | - | - | EQUAL | EQUAL | 0 / 0 | 0 | 3 | inf (split among tied maxima, model_b100, seed 0) |
| int_bias_add | out | fp32 | 3.05e-05 .. 7.38 | 0.0029642589399198676 | conv1_b100, seed 1, x + b per row | 0.0029642589399198676 | 0.0037216476943842808 | fp32 isclose(rtol=0.0089, atol=0.012) | fp32 isclose(rtol=0.0089, atol=0.012) | 0.0156 / 0.0156 | 0.327 | 3 | 200 (other layout, affine2_b100, seed 4) |

## Per op

| op | must-pass max ratio (computation, case, seed) | must-fail min ratio (computation, case, seed) | must-fail combinations | not caught |
| --- | --- | --- | --- | --- |
| op00_saxpy | 0.33 (a*x + y, n1x, seed 0) | 31.6 (a read as an integer, n1x, seed 3) | 8 | 0 |
| op01_relu_fwd | 0 (x where x > 0, else 0, relu1_b100, seed 0) | none | 0 | 0 |
| op01_relu_bwd | 0 (dout where x > 0, else 0, relu1_b100, seed 0) | inf (mask x < 0, relu1_b100, seed 0) | 4 | 0 |
| op01_adam | 0.332 (CONTEXT §4 with the manifest's scalars, W2, seed 0) | 0.109 (eps inside the square root, b3, seed 3) | 49 | 31 |
| op02_softmax_ce | 0.33 (row max, sequential sums, model_b100, seed 1) | 9.98e+03 (dx not divided by the batch size, model_b100, seed 2) | 4 | 0 |
| op03_bn_fwd | 0.333 (two-pass, sequential sums, stress_b100, seed 3) | 0.302 (unbiased variance, stress_b100, seed 4) | 16 | 5 |
| op03_bn_bwd | 0.329 (given statistics, sequential sums, benign_b128, seed 0) | 0.207 (mean term dropped, stress_b100, seed 3) | 11 | 4 |
| op03_bias_grad | 0.33 (sequential sum over the rows, conv1_b128, seed 0) | 9.09 (mean instead of sum, affine2_b100, seed 3) | 6 | 0 |
| op04_gemm_tn | 0.329 (BLAS, conv1_b128, seed 2) | 1.25 (last k skipped, conv1_b128, seed 1) | 6 | 0 |
| op04_gemm_nt | 0.332 (BLAS, affine1_b100, seed 2) | 49.9 (last k skipped, affine2_b100, seed 4) | 6 | 0 |
| op05_im2col | 0 (gather from a window view, model_b100, seed 0) | inf (window transposed, model_b100, seed 0) | 2 | 0 |
| op05_col2im | 0.33 (scatter-add, offsets in order, conv1_b100, seed 4) | 101 (overwrite instead of add, conv1_b100, seed 3) | 3 | 0 |
| int_gemm_nn | 0.331 (BLAS, affine1_b128, seed 0) | 9.62 (last k skipped, affine2_b100, seed 0) | 9 | 0 |
| int_maxpool_fwd | 0 (max over each window, model_b100, seed 0) | inf (output rows and columns swapped, model_b100, seed 0) | 1 | 0 |
| int_maxpool_bwd | 0 (to the first maximum, model_b100, seed 0) | inf (split among tied maxima, model_b100, seed 0) | 3 | 0 |
| int_bias_add | 0.327 (x + b per row, conv1_b100, seed 0) | 200 (other layout, affine2_b100, seed 4) | 3 | 0 |

## Must-fail computations not caught

| op | case label | computation | instances not caught | largest ratio among them |
| --- | --- | --- | --- | --- |
| op01_adam | W1 | eps inside the square root | 5 of 5 | 0.319 (W1, seed 4) |
| op01_adam | W1 | no bias correction | 5 of 5 | 0.636 (W1, seed 1) |
| op01_adam | W1 | p updated with the old m | 5 of 5 | 0.319 (W1, seed 4) |
| op01_adam | b1 | eps 1e-8 | 3 of 5 | 0.695 (b1, seed 4) |
| op01_adam | b1 | eps inside the square root | 5 of 5 | 0.316 (b1, seed 2) |
| op01_adam | b1 | no bias correction | 5 of 5 | 0.677 (b1, seed 1) |
| op01_adam | b1 | p updated with the old m | 5 of 5 | 0.316 (b1, seed 2) |
| op01_adam | gamma1 | eps 1e-8 | 3 of 5 | 0.751 (gamma1, seed 1) |
| op01_adam | gamma1 | eps inside the square root | 5 of 5 | 0.287 (gamma1, seed 1) |
| op01_adam | gamma1 | no bias correction | 5 of 5 | 0.508 (gamma1, seed 4) |
| op01_adam | gamma1 | p updated with the old m | 5 of 5 | 0.287 (gamma1, seed 1) |
| op01_adam | beta1 | eps 1e-8 | 3 of 5 | 0.636 (beta1, seed 0) |
| op01_adam | beta1 | eps inside the square root | 5 of 5 | 0.287 (beta1, seed 0) |
| op01_adam | beta1 | no bias correction | 5 of 5 | 0.558 (beta1, seed 4) |
| op01_adam | beta1 | p updated with the old m | 5 of 5 | 0.287 (beta1, seed 0) |
| op01_adam | W2 | eps inside the square root | 5 of 5 | 0.332 (W2, seed 0) |
| op01_adam | W2 | no bias correction | 5 of 5 | 0.926 (W2, seed 1) |
| op01_adam | W2 | p updated with the old m | 5 of 5 | 0.332 (W2, seed 0) |
| op01_adam | W2 | p updated with the old v | 5 of 5 | 0.332 (W2, seed 0) |
| op01_adam | b2 | eps 1e-8 | 2 of 5 | 0.969 (b2, seed 3) |
| op01_adam | b2 | eps inside the square root | 5 of 5 | 0.284 (b2, seed 4) |
| op01_adam | b2 | no bias correction | 5 of 5 | 0.84 (b2, seed 1) |
| op01_adam | b2 | p updated with the old m | 5 of 5 | 0.284 (b2, seed 4) |
| op01_adam | W3 | eps inside the square root | 5 of 5 | 0.321 (W3, seed 1) |
| op01_adam | W3 | no bias correction | 5 of 5 | 0.61 (W3, seed 1) |
| op01_adam | W3 | p updated with the old m | 5 of 5 | 0.321 (W3, seed 1) |
| op01_adam | b3 | eps 1e-8 | 4 of 5 | 0.781 (b3, seed 4) |
| op01_adam | b3 | eps inside the square root | 5 of 5 | 0.23 (b3, seed 0) |
| op01_adam | b3 | no bias correction | 5 of 5 | 0.478 (b3, seed 4) |
| op01_adam | b3 | textbook bias correction | 1 of 5 | 0.927 (b3, seed 1) |
| op01_adam | b3 | p updated with the old m | 5 of 5 | 0.23 (b3, seed 0) |
| op03_bn_fwd | benign | unbiased variance | 10 of 10 | 0.332 (benign_b128, seed 4) |
| op03_bn_fwd | stress | unbiased variance | 10 of 10 | 0.333 (stress_b100, seed 3) |
| op03_bn_fwd | stress | epsilon 1e-5 | 10 of 10 | 0.333 (stress_b100, seed 3) |
| op03_bn_fwd | stress | epsilon 0 | 10 of 10 | 0.333 (stress_b100, seed 3) |
| op03_bn_fwd | stress | one-pass variance, pairwise sums | 10 of 10 | 0.333 (stress_b100, seed 3) |
| op03_bn_bwd | benign | mean term dropped | 3 of 10 | 0.777 (benign_b128, seed 4) |
| op03_bn_bwd | stress | mean term dropped | 10 of 10 | 0.329 (stress_b128, seed 1) |
| op03_bn_bwd | stress | variance term dropped | 10 of 10 | 0.329 (stress_b128, seed 1) |
| op03_bn_bwd | stress | statistics treated as constants | 10 of 10 | 0.329 (stress_b128, seed 1) |

## Not detectable, and correct other

Ratios at the table's values; not required either way.

| op | case label | computation | expected | smallest ratio | largest ratio |
| --- | --- | --- | --- | --- | --- |
| op00_saxpy | n1x | a rounded to bfloat16 | not detectable | 0.33 | 0.33 |
| op00_saxpy | n4x | a rounded to bfloat16 | not detectable | 0.33 | 0.33 |
| op01_relu_fwd | relu1 | mask x < 0 | not detectable | 0 | 0 |
| op01_relu_fwd | relu2 | mask x < 0 | not detectable | 0 | 0 |
| op01_adam | W1 | 1 - beta in float32 | not detectable | 0.289 | 0.319 |
| op01_adam | W1 | lr_t computed in float32 | not detectable | 0.289 | 0.319 |
| op01_adam | W1 | lr_t rounded the other way | not detectable | 0.289 | 0.319 |
| op01_adam | W1 | p updated with the old v | not detectable | 0.289 | 0.319 |
| op01_adam | b1 | 1 - beta in float32 | not detectable | 0.161 | 0.316 |
| op01_adam | b1 | lr_t computed in float32 | not detectable | 0.161 | 0.316 |
| op01_adam | b1 | lr_t rounded the other way | not detectable | 0.161 | 0.316 |
| op01_adam | b1 | p updated with the old v | not detectable | 0.161 | 0.316 |
| op01_adam | gamma1 | 1 - beta in float32 | not detectable | 0.155 | 0.287 |
| op01_adam | gamma1 | lr_t computed in float32 | not detectable | 0.155 | 0.287 |
| op01_adam | gamma1 | lr_t rounded the other way | not detectable | 0.155 | 0.287 |
| op01_adam | gamma1 | p updated with the old v | not detectable | 0.155 | 0.287 |
| op01_adam | beta1 | 1 - beta in float32 | not detectable | 0.118 | 0.287 |
| op01_adam | beta1 | lr_t computed in float32 | not detectable | 0.118 | 0.287 |
| op01_adam | beta1 | lr_t rounded the other way | not detectable | 0.118 | 0.287 |
| op01_adam | beta1 | p updated with the old v | not detectable | 0.118 | 0.287 |
| op01_adam | W2 | 1 - beta in float32 | not detectable | 0.331 | 0.332 |
| op01_adam | W2 | lr_t computed in float32 | not detectable | 0.331 | 0.332 |
| op01_adam | W2 | lr_t rounded the other way | not detectable | 0.331 | 0.332 |
| op01_adam | b2 | 1 - beta in float32 | not detectable | 0.175 | 0.284 |
| op01_adam | b2 | lr_t computed in float32 | not detectable | 0.175 | 0.284 |
| op01_adam | b2 | lr_t rounded the other way | not detectable | 0.175 | 0.284 |
| op01_adam | b2 | p updated with the old v | not detectable | 0.175 | 0.284 |
| op01_adam | W3 | 1 - beta in float32 | not detectable | 0.288 | 0.321 |
| op01_adam | W3 | lr_t computed in float32 | not detectable | 0.288 | 0.321 |
| op01_adam | W3 | lr_t rounded the other way | not detectable | 0.288 | 0.321 |
| op01_adam | W3 | p updated with the old v | not detectable | 0.288 | 0.321 |
| op01_adam | b3 | 1 - beta in float32 | not detectable | 0.109 | 0.23 |
| op01_adam | b3 | lr_t computed in float32 | not detectable | 0.109 | 0.23 |
| op01_adam | b3 | lr_t rounded the other way | not detectable | 0.109 | 0.23 |
| op01_adam | b3 | p updated with the old v | not detectable | 0.109 | 0.23 |
| op02_softmax_ce | model | loss without +1e-7 | not detectable | 0.237 | 0.33 |
| op03_bn_fwd | benign | Welford, sequential | correct, other | inf | inf |
| op03_bn_fwd | benign | var output after epsilon | not detectable | 0.313 | 0.332 |
| op03_bn_fwd | benign | one-pass variance, sequential sums | not detectable | 0.313 | 0.332 |
| op03_bn_fwd | benign | one-pass variance, pairwise sums | not detectable | 0.313 | 0.332 |
| op03_bn_fwd | stress | Welford, sequential | correct, other | inf | inf |
| op03_bn_fwd | stress | var output after epsilon | not detectable | 0.302 | 0.333 |
| op03_bn_bwd | benign | statistics recomputed, sequential sums | not detectable | 0.335 | 0.43 |
| op03_bn_bwd | benign | statistics recomputed, pairwise sums | not detectable | 0.335 | 0.43 |
| op03_bn_bwd | stress | epsilon 1e-5 | not detectable | 0.207 | 0.329 |
| op03_bn_bwd | stress | statistics recomputed, sequential sums | not detectable | 0.207 | 0.442 |
| op03_bn_bwd | stress | statistics recomputed, pairwise sums | not detectable | 0.207 | 0.442 |
| op05_im2col | model | column order (filter row, filter column, channel) | not detectable | 0 | 0 |
| op05_col2im | pool1 | overwrite instead of add | not detectable | 0 | 0 |

## Margin: values fitted to some seeds (M = 1, not rounded), applied to the others

| fitted to seeds | held out | largest must-pass ratio on the held-out seeds (op, output, computation, case, seed) |
| --- | --- | --- |
| 1, 2, 3, 4 | 0 | 1.22 (op03_bias_grad, db, sequential sum over the rows, conv1_b128, seed 0) |
| 0, 2, 3, 4 | 1 | 1.14 (op03_bn_bwd, dgamma, given statistics, sequential sums, stress_b128, seed 1) |
| 0, 1, 3, 4 | 2 | 1.08 (op01_adam, m, CONTEXT §4 with the manifest's scalars, W2, seed 2) |
| 0, 1, 2, 4 | 3 | 1.07 (op02_softmax_ce, loss, row max, sequential sums, model_b100, seed 3) |
| 0, 1, 2, 3 | 4 | 1.19 (op01_adam, p, CONTEXT §4 with the manifest's scalars, W2, seed 4) |
| 0 | 1, 2, 3, 4 | 1.35 (op03_bn_bwd, dgamma, given statistics, sequential sums, stress_b128, seed 1) |

## One isclose for every op and output (why the tables are per output)

Of 131 must-fail combinations (op, case label, computation); best rtol marked *.

| rtol | smallest atol passing every must-pass result | must-fail combinations passed | by op |
| --- | --- | --- | --- |
| 0 | 8 | 80 | op00_saxpy 2, op01_relu_bwd 4, op01_adam 41, op02_softmax_ce 1, op03_bn_fwd 13, op03_bn_bwd 4, op04_gemm_tn 1, op04_gemm_nt 1, op05_im2col 2, op05_col2im 1, int_gemm_nn 3, int_maxpool_fwd 1, int_maxpool_bwd 3, int_bias_add 3 |
| 1.00e-09 | 8 | 80 | op00_saxpy 2, op01_relu_bwd 4, op01_adam 41, op02_softmax_ce 1, op03_bn_fwd 13, op03_bn_bwd 4, op04_gemm_tn 1, op04_gemm_nt 1, op05_im2col 2, op05_col2im 1, int_gemm_nn 3, int_maxpool_fwd 1, int_maxpool_bwd 3, int_bias_add 3 |
| 1.00e-08 | 8 | 80 | op00_saxpy 2, op01_relu_bwd 4, op01_adam 41, op02_softmax_ce 1, op03_bn_fwd 13, op03_bn_bwd 4, op04_gemm_tn 1, op04_gemm_nt 1, op05_im2col 2, op05_col2im 1, int_gemm_nn 3, int_maxpool_fwd 1, int_maxpool_bwd 3, int_bias_add 3 |
| 1.00e-07 | 8 | 80 | op00_saxpy 2, op01_relu_bwd 4, op01_adam 41, op02_softmax_ce 1, op03_bn_fwd 13, op03_bn_bwd 4, op04_gemm_tn 1, op04_gemm_nt 1, op05_im2col 2, op05_col2im 1, int_gemm_nn 3, int_maxpool_fwd 1, int_maxpool_bwd 3, int_bias_add 3 |
| 1.00e-06 | 8 | 80 | op00_saxpy 2, op01_relu_bwd 4, op01_adam 41, op02_softmax_ce 1, op03_bn_fwd 13, op03_bn_bwd 4, op04_gemm_tn 1, op04_gemm_nt 1, op05_im2col 2, op05_col2im 1, int_gemm_nn 3, int_maxpool_fwd 1, int_maxpool_bwd 3, int_bias_add 3 |
| 1.00e-05 | 7.98 | 80 | op00_saxpy 2, op01_relu_bwd 4, op01_adam 41, op02_softmax_ce 1, op03_bn_fwd 13, op03_bn_bwd 4, op04_gemm_tn 1, op04_gemm_nt 1, op05_im2col 2, op05_col2im 1, int_gemm_nn 3, int_maxpool_fwd 1, int_maxpool_bwd 3, int_bias_add 3 |
| 1.00e-04 | 7.79 | 80 | op00_saxpy 2, op01_relu_bwd 4, op01_adam 41, op02_softmax_ce 1, op03_bn_fwd 13, op03_bn_bwd 4, op04_gemm_tn 1, op04_gemm_nt 1, op05_im2col 2, op05_col2im 1, int_gemm_nn 3, int_maxpool_fwd 1, int_maxpool_bwd 3, int_bias_add 3 |
| 1.00e-03 | 5.89 | 76 | op00_saxpy 2, op01_relu_bwd 4, op01_adam 41, op02_softmax_ce 1, op03_bn_fwd 13, op03_bn_bwd 4, op04_gemm_tn 1, op04_gemm_nt 1, int_gemm_nn 2, int_maxpool_fwd 1, int_maxpool_bwd 3, int_bias_add 3 |
| 3.98e-03 * | 5.02e-04 | 26 | op01_adam 21, op03_bn_fwd 5 |
| 0.01 | 2.22e-04 | 29 | op01_adam 24, op03_bn_fwd 5 |
| 0.1 | 5.34e-06 | 36 | op01_adam 31, op03_bn_fwd 5 |
| 1 | 1.49e-08 | 47 | op01_adam 36, op03_bn_fwd 5, op03_bn_bwd 2, op03_bias_grad 3, op04_gemm_tn 1 |
