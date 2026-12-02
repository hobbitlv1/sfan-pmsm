# Board session: summary

Model `v3d_rpos_s0`, sessions [16, 20, 48, 53, 60, 58, 71], starts ['lsq', 'cold']. Complete: True. Error: None.

Device at the start: `O2 fpdp=2 mvfr0=0x10110221 cyc100ms=59999923 stack=5604 dp-f64`, compiler `13.3.1 20240614`, cell `plain-C float32 (sfan_cell_ref.c)`, clock 600000000 Hz, fingerprint 0x36B89918. At the end: `O2 fpdp=2 mvfr0=0x10110221 cyc100ms=59999923 stack=5604 dp-f64`.

14 replays, 363244 steps. Largest difference from the reference: pm 1.88e-06 K, stator_winding 1.87e-06 K, stator_tooth 1.29e-06 K, stator_yoke 1.08e-06 K. Final state 2.4e-06. All within 0.001 K: True. Frames sent again: 0.

Counts per step over all steps (CPU cycles):

| stage | min | median | mean | p99 | max | median [us] | p99 [us] | max [us] |
|---|---|---|---|---|---|---|---|---|
| front_end | 1191 | 1201 | 1202.1 | 1235 | 1441 | 2.00 | 2.06 | 2.40 |
| tokens | 863 | 863 | 863.0 | 863 | 863 | 1.44 | 1.44 | 1.44 |
| cell | 17144 | 17553 | 17567.4 | 19488 | 20801 | 29.25 | 32.48 | 34.67 |
| poles | 5809 | 5809 | 5817.2 | 6043 | 6517 | 9.68 | 10.07 | 10.86 |
| update | 4002 | 4002 | 4002.6 | 4035 | 4070 | 6.67 | 6.72 | 6.78 |
| readout | 9847 | 9847 | 9851.9 | 10119 | 10561 | 16.41 | 16.86 | 17.60 |
| step | 38964 | 39370 | 39394.1 | 42182 | 43692 | 65.62 | 70.30 | 72.82 |

- BENCH on session 16: 10000 steps, mean 39120, min 39116, max 42860 counts, 5.943e+08 counts per second of the PC's clock
- BENCH on session 20: 10000 steps, mean 39220, min 39137, max 43619 counts, 5.943e+08 counts per second of the PC's clock
- BENCH on session 48: 10000 steps, mean 39224, min 39195, max 43459 counts, 5.943e+08 counts per second of the PC's clock
- BENCH on session 53: 10000 steps, mean 39059, min 39011, max 43158 counts, 5.941e+08 counts per second of the PC's clock
- BENCH on session 60: 10000 steps, mean 39176, min 39097, max 43264 counts, 5.941e+08 counts per second of the PC's clock
- BENCH on session 58: 10000 steps, mean 39206, min 39168, max 43771 counts, 5.942e+08 counts per second of the PC's clock
- BENCH on session 71: 10000 steps, mean 39173, min 39139, max 43123 counts, 5.946e+08 counts per second of the PC's clock

Bytes by group (image = code, constants and initial values, RAM = data and bss):

| group | code | constants | image | RAM |
|---|---|---|---|---|
| estimator | 1596 | 1000 | 2596 | 0 |
| cell | 872 | 4910 | 5782 | 0 |
| math library | 2580 | 2500 | 5080 | 0 |
| replay server | 2816 | 16 | 2832 | 0 |
| board code | 3260 | 147 | 3407 | 1396 |
| C library and runtime | 1114 | 0 | 1210 | 417 |
| vendor code | 21106 | 40 | 21999 | 13 |
| fill | 36 | 17 | 56 | 22 |

The estimator on the target (estimator + cell + math library): 13458 B of image (5048 B code, 8410 B constants), 0 B of data and bss.
Whole image: 42920 B, data and bss 1848 B. Bytes of the map not assigned to a file: {'.isr_vector': 0, '.text': 0, '.rodata': -66, '.ARM.extab': 0, '.ARM': 0, '.init_array': 0, '.fini_array': 0, '.data': 0, '.gnu.sgstubs': 24, '.bss': 0}.
Members of the math library pulled in by another file than the estimator's: none.

Stack frames by the compiler's stack-usage files [B]: sfan_step 488, sfan_cell_run 232, sfan_front_end 136, sfan_update 224, sfan_poles 40, sfan_readout 32, sfan_tokens 4, sfan_replay_serve 4776.

