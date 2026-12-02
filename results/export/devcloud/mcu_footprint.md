# Quantization × microcontroller: footprint, time and the accuracy record

## Time per inference: cycles / ms (plain CPU path, one inference of the per-step network cell)

| board | core | clock [MHz] | float32 (deployed cell) | int8, every tensor | int8, head in float | 16-bit activations, int8 weights | 16-bit weights and activations |
|---|---|---:|---|---|---|---|---|
| NUCLEO-F401RE | Cortex-M4 | 84 | 23,041 / 0.2743 | 18,406 / 0.2191 | 19,676 / 0.2342 | 33,414 / 0.3978 | 33,414 / 0.3978 |
| NUCLEO-U3C5ZI-Q | Cortex-M33 | 96 | 24,856 / 0.2589 | 20,802 / 0.2167 | 21,231 / 0.2212 | 36,315 / 0.3783 | 36,313 / 0.3783 |
| STM32L4R9I-DISCO | Cortex-M4 | 120 | 28,939 / 0.2412 | 25,052 / 0.2088 | 25,676 / 0.2140 | 41,213 / 0.3434 | 41,213 / 0.3434 |
| NUCLEO-C5A3ZG | Cortex-M33 | 144 | 22,497 / 0.1562 | 18,532 / 0.1287 | 19,347 / 0.1344 | 33,167 / 0.2303 | 33,167 / 0.2303 |
| B-U585I-IOT02A | Cortex-M33 | 160 | 22,710 / 0.1419 | 18,681 / 0.1168 | 19,485 / 0.1218 | 33,228 / 0.2077 | 33,228 / 0.2077 |
| NUCLEO-G474RE | Cortex-M4 | 170 | 27,679 / 0.1628 | 23,691 / 0.1394 | 24,597 / 0.1447 | 39,907 / 0.2348 | 39,839 / 0.2343 |
| STM32F769I-DISCO | Cortex-M7 | 216 | 20,380 / 0.0944 | 16,852 / 0.0780 | 17,856 / 0.0827 | 32,522 / 0.1506 | 32,574 / 0.1508 |
| STM32H573I-DK | Cortex-M33 | 250 | 24,935 / 0.0997 | 20,921 / 0.0837 | 21,824 / 0.0873 | 36,367 / 0.1455 | 36,410 / 0.1456 |
| STM32H7B3I-DK | Cortex-M7 | 280 | 21,074 / 0.0753 | 18,607 / 0.0665 | 19,537 / 0.0698 | 34,116 / 0.1218 | 34,109 / 0.1218 |
| SR5E1-EVBE3000D | Stellar E (Cortex-M7) | 300 | 23,599 / 0.0787 | 21,375 / 0.0713 | 21,533 / 0.0718 | 39,287 / 0.1310 | 39,307 / 0.1310 |
| NUCLEO-H743ZI2 | Cortex-M7 | 480 | 21,113 / 0.0440 | 18,380 / 0.0383 | 19,021 / 0.0396 | 33,728 / 0.0703 | 33,624 / 0.0701 |
| STM32H7P5I-DK | Cortex-M7 | 520 | 20,536 / 0.0395 | 16,962 / 0.0326 | 18,928 / 0.0364 | 32,121 / 0.0618 | 32,126 / 0.0618 |
| STM32H735G-DK | Cortex-M7 | 550 | 19,428 / 0.0353 | 15,299 / 0.0278 | 17,074 / 0.0310 | 30,894 / 0.0562 | 30,880 / 0.0561 |
| STM32H7S78-DK | Cortex-M7 | 600 | 38,014 / 0.0634 | 67,631 / 0.1127 | 56,793 / 0.0947 | 51,641 / 0.0861 | 52,719 / 0.0879 |
| STM32N6570-DK | Cortex-M55 | 800 | 47,602 / 0.0595 | 92,946 / 0.1162 | 81,776 / 0.1022 | 63,111 / 0.0789 | 62,610 / 0.0783 |
| STM32MP257F-EV1 | MPU (Cortex-A35, ONNX Runtime) | – | 0.091 ms | 0.237 ms | 0.170 ms | 0.410 ms | 0.414 ms |

## Footprint per build (bytes; min–max over the 15 MCU boards)

| build | ROM total | weights | kernels | toolchain | RAM total | activations | kernel RAM | X-cross relative L2 error, max |
|---|---|---|---|---|---|---|---|---|
| float32 (deployed cell) | 12,056–12,340 | 4,880 | 5,628–5,828 | 1,548–1,636 | 652 | 320 | 332 | 1.57e-07 |
| int8, every tensor | 18,897–22,977 | 1,384 | 17,409–19,477 | 104–2,116 | 4,376–4,460 | 336–420 | 4,040 | 0.00e+00 |
| int8, head in float | 16,780–18,142 | 3,632 | 11,600–12,854 | 1,548–1,656 | 2,536–2,620 | 320–404 | 2,216 | 8.81e-08 |
| 16-bit activations, int8 weights | 14,740–15,024 | 4,880 | 8,312–8,526 | 1,548–1,636 | 724 | 392 | 332 | 0.00e+00 |
| 16-bit weights and activations | 14,740–15,024 | 4,880 | 8,312–8,526 | 1,548–1,636 | 724 | 392 | 332 | 0.00e+00 |

## Accuracy record per build (not measured here; step 7b/7c/17 reads, the gate unchanged)

| build | configuration | gate: worst ΔL∞ / deviation / trend [K] over the seeds read | seeds passing | label parity on test G, seed 0 (Δ pooled MSE oracle / cold, K²) |
|---|---|---|---|---|
| float32 (deployed cell) | float32 weights and activations; the reference | reference (reproduces the trained model to 6.1e-6 K) | reference | reference: 0.833 / 7.691 |
| int8, every tensor | int8 per-channel symmetric weights (max abs(W) / 127), int8 asymmetric activations, MinMax on 4,096 real rows, onnxruntime QDQ | 0.662 / 1.123 / 0.609 | 0 of 3 | +0.008 / +0.070 |
| int8, head in float | as int8_full, the correction head (fc_tok, fc_phi, Add, Tanh, out_rho, out_mu) in float32 | 0.195 / 0.526 / 0.397 | 0 of 3 | +0.020 / -0.042 |
| 16-bit activations, int8 weights | int16 asymmetric activations, int8 per-channel weights, int32 biases, MinMax, onnxruntime QDQ | 0.168 / 0.281 / 0.118 | 1 of 3 | not computed for the 16-bit PTQ builds |
| 16-bit weights and activations | int16 per-tensor weights and int16 activations, MinMax, onnxruntime QDQ; AMD Quark INT16 gives the same verdict | 0.001 / 0.245 / 0.003 | 3 of 3 | not computed for the 16-bit PTQ builds |

Gate: per profile, 14 stateful replays (fold-C test G + 58 + 71, lsq and cold): ΔL∞ ≤ 0.2 K, ‖ŷ_q − ŷ_fp32‖∞ ≤ 0.3 K, |OLS trend × duration| ≤ 0.1 K.
