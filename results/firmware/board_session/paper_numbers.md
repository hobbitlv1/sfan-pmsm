# Board session: the numbers as the manuscript quotes them

Source: `replay_dp_f64_nucleo/board_replay.json` and `report_nucleo/board_report.json` of this folder. Written by a script from these two records, nothing typed by hand.

- Clock: 600,000,000 Hz (600 MHz). Replays: 14, steps: 363,244, frames sent again: 0.
- Largest difference from the reference over all outputs: 1.88e-06 K, quoted as 1.9e-6 K (1.9 x 10^-6 K). Tolerance 0.001 K.

| stage | min | median | 99th percentile | max | median [ms] | 99th percentile [ms] | max [ms] | median [us] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| front_end | 1,191 | 1,201 | 1,235 | 1,441 | 0.002 | 0.002 | 0.002 | 2.0 |
| tokens | 863 | 863 | 863 | 863 | 0.001 | 0.001 | 0.001 | 1.4 |
| cell | 17,144 | 17,553 | 19,488 | 20,801 | 0.029 | 0.032 | 0.035 | 29.3 |
| poles | 5,809 | 5,809 | 6,043 | 6,517 | 0.010 | 0.010 | 0.011 | 9.7 |
| update | 4,002 | 4,002 | 4,035 | 4,070 | 0.007 | 0.007 | 0.007 | 6.7 |
| readout | 9,847 | 9,847 | 10,119 | 10,561 | 0.016 | 0.017 | 0.018 | 16.4 |
| step | 38,964 | 39,370 | 42,182 | 43,692 | 0.066 | 0.070 | 0.073 | 65.6 |

- Whole step: 39,370 cycles at the median, 0.066 ms, 99th percentile 0.070 ms, maximum 0.073 ms.
- Share of the sampling period of 0.5 s: 0.013% at the median, 0.015% at the maximum.
- Conversion, the median count held as measured and divided by 800 MHz: 0.049 ms (49.2 us). Not a measurement at 800 MHz.
- Share of the stages in the median step: cell 45%, readout 25%, poles 15%, update 10%, front_end 3%, tokens 2%.

- Estimator on the target: {"image_bytes": 13458, "code_bytes": 5048, "constant_bytes": 8410, "ram_bytes": 0}
- Groups: estimator: {"image_bytes": 2596, "code_bytes": 1596, "constant_bytes": 1000, "ram_bytes": 0}; cell: {"image_bytes": 5782, "code_bytes": 872, "constant_bytes": 4910, "ram_bytes": 0}; math library: {"image_bytes": 5080, "code_bytes": 2580, "constant_bytes": 2500, "ram_bytes": 0}
- Whole image 42,920 B, data and bss 1,848 B. State 608 B.
- Stack frames [B]: step 488, cell 232, front end 136, update 224, poles 40, readout 32.
- Counts per second of the PC's clock in the timing runs of 10,000 steps: 5.941e+08 to 5.946e+08.
