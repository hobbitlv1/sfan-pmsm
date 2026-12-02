# The cell's builds on the Neural-ART accelerator of the NUCLEO-N657X0-Q: runs as measured

Processor cycles of one inference as ST's validation tool reports them from the board (sum of its three counters). Farm: the same build on ST's board farm (STM32N6570-DK, processor 800 MHz, accelerator 1 GHz, weights in the external Flash).

| build | run | clocks (processor / accelerator) [MHz] | inputs | cycles | time [ms] | blocks (software / accelerator) | farm cycles | agreement with the reference |
|---|---|---|---:|---:|---:|---|---:|---|
| dithered int8, graph A | b10 | 600 / 800 | 10 | 17,837 | 0.0297 | 5 / 1 | 69,683 | inside the rule: 1 of 480 values differ, largest 1 steps, relative L2 at most 0.0019 |
| dithered int8, graph A | b100 | 600 / 800 | 100 | 17,416 | 0.0290 | 5 / 1 | 69,683 | inside the rule: 8 of 4800 values differ, largest 1 steps, relative L2 at most 0.0015 |
| dithered int8, graph A | b100r | 600 / 800 | 100 | 17,457 | 0.0291 | 5 / 1 | 69,683 | inside the rule: 8 of 4800 values differ, largest 1 steps, relative L2 at most 0.0015 |
| dithered int8, graph B | b10 | 600 / 800 | 10 | 10,842 | 0.0181 | 3 / 1 | 51,970 | inside the rule: 1 of 100 values differ, largest 1 steps, relative L2 at most 0.0045 |
| dithered int8, graph B | b100 | 600 / 800 | 100 | 10,478 | 0.0175 | 3 / 1 | 51,970 | inside the rule: 4 of 1000 values differ, largest 1 steps, relative L2 at most 0.0024 |
| dithered int8, graph B | b100r | 600 / 800 | 100 | 10,513 | 0.0175 | 3 / 1 | 51,970 | inside the rule: 4 of 1000 values differ, largest 1 steps, relative L2 at most 0.0024 |
| int8, correction head in float32 | b10 | 600 / 800 | 10 | 63,679 | 0.1061 | 16 / 3 | 195,901 | inside the rule: 32 of 180 values differ, largest 0 steps, relative L2 at most 1.4e-07 |
| int8, correction head in float32 | b100 | 600 / 800 | 100 | 62,569 | 0.1043 | 16 / 3 | 195,901 | OUTSIDE the rule: 322 of 1800 values differ, largest 3 steps, relative L2 at most 0.0015 |
| int8, correction head in float32 | b100r | 600 / 800 | 100 | 62,669 | 0.1045 | 16 / 3 | 195,901 | OUTSIDE the rule: 322 of 1800 values differ, largest 3 steps, relative L2 at most 0.0015 |
| float32 | b10 | 600 / 800 | 10 | 84,620 | 0.1410 | 21 / 2 | 219,631 | inside the rule: 115 of 180 values differ, largest 0 steps, relative L2 at most 1.5e-07 |
| float32 | b100 | 600 / 800 | 100 | 83,771 | 0.1396 | 21 / 2 | 219,631 | inside the rule: 1129 of 1800 values differ, largest 0 steps, relative L2 at most 1.7e-07 |
