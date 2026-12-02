# Numbers of the accelerator measurement on the NUCLEO-N657X0-Q as quoted in the article

Computed by `firmware/npu_nucleo/paper_numbers.py` from `npu_results.json` and the board-farm records.

- Clocks reported by the firmware: processor 600 MHz, bus 400 MHz, accelerator 800 MHz, accelerator RAMs 800 MHz.
- Dithered int8, graph A, 10 inputs: 17,837 cycles, 0.030 ms. 100 inputs: 17,416 cycles, 0.029 ms (second run 17,457).
- Dithered int8, graph B, 10 inputs: 10,842 cycles, 0.018 ms. 100 inputs: 10,478 cycles, 0.017 ms (second run 10,513).
- The two graphs together, 10 inputs: 28,679 cycles, 0.048 ms. 100 inputs: 27,894 cycles.
- float32, 10 inputs: 84,620 cycles, 0.141 ms. 100 inputs: 83,771 cycles, 0.140 ms.
- Farm counts of the same builds: 69,683, 51,970 and 219,631 cycles. Share of the farm's count: graph A 26%, graph B 21%, float32 39%.
- Agreement, dithered graphs, 100 inputs per graph: 8 of 4,800 and 4 of 1,000 output values differ, together 12 of 5,800, largest difference 1 quantization step. 10 inputs: 1 of 480 and 1 of 100.
- Repeat: 5,800 output values of the two graphs identical between two loads (0 different).
- Agreement, float32: relative L2 error at most 1.7e-07 (10 and 100 inputs).
- By block, 100 inputs, graph A: 2,775, 5,107, 2,488, 2,331, 2,331, 2,384 cycles. Farm: 16,814, 30,430, 7,827, 5,056, 4,842, 4,712.
- By block, 100 inputs, graph B: 2,547, 3,150, 2,416, 2,365 cycles. Farm: 17,418, 19,495, 9,961, 5,093.
- Accelerator blobs alone, 100 inputs: 5,107 and 3,150 cycles.
- int8 with the correction head in float32: ran. 10 inputs: 0 of its quantized output values differ. 100 inputs: 3 of 1,300 quantized output values differ, by 1, 2, 3 quantization steps. Outside the agreement rule, no time quoted.
- For comparison on the same board: the cell in plain C 17,553 cycles. The float32 library build on the farm's board: 47,602 cycles.
