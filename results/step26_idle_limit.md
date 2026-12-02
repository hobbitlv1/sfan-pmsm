# Step 26: the stored state after a long standstill (the estimator's own steady state at standstill)

Written by `scripts/26_standstill_idle_limit.py`. No dataset is opened, nothing is fitted. The three checkpoints are those of the scenario study (the SHA-256 of each `model.pt` equals the one in `reports/step26_standstill_scenarios.json`).

A cold state (loss states and corrections zero, boundary states at the boundary temperature) is held with idle inputs and constant coolant and ambient temperatures by the chained closed-form hold of the stored-state restart. The cold state's output is the boundary temperature for all four targets. The output after 48 hours is the steady state at standstill: it is where every stored state ends, whatever it was at key-off.

| seed | coolant | ambient | boundary temperature | steady state minus boundary temperature: rotor | winding | tooth | yoke | largest loss state there |
|---|---|---|---|---|---|---|---|---|
| 0 | 20 | 25 | 20.95 | 3.48 | -0.34 | -0.77 | -0.84 | 0.079 |
| 0 | 40 | 25 | 37.16 | 0.87 | 2.28 | 1.48 | 1.63 | 0.073 |
| 0 | 60 | 25 | 53.37 | -1.48 | 5.17 | 3.91 | 4.13 | 0.068 |
| 0 | 80 | 25 | 69.59 | -3.37 | 7.67 | 6.10 | 6.26 | 0.064 |
| 0 | 25 | 25 | 25.00 | 2.82 | 0.26 | -0.25 | -0.25 | 0.077 |
| 1 | 20 | 25 | 20.95 | 3.66 | -0.37 | -0.70 | -1.03 | 0.069 |
| 1 | 40 | 25 | 37.16 | 0.46 | 2.65 | 1.56 | 1.68 | 0.067 |
| 1 | 60 | 25 | 53.38 | -2.34 | 5.82 | 3.92 | 4.36 | 0.066 |
| 1 | 80 | 25 | 69.59 | -4.39 | 8.36 | 6.04 | 6.57 | 0.065 |
| 1 | 25 | 25 | 25.00 | 2.85 | 0.33 | -0.16 | -0.38 | 0.068 |
| 2 | 20 | 25 | 20.94 | 3.97 | -0.28 | -0.82 | -0.80 | 0.068 |
| 2 | 40 | 25 | 37.17 | 1.13 | 2.74 | 1.64 | 1.86 | 0.067 |
| 2 | 60 | 25 | 53.40 | -1.25 | 5.69 | 4.14 | 4.41 | 0.067 |
| 2 | 80 | 25 | 69.62 | -3.00 | 8.08 | 6.29 | 6.46 | 0.067 |
| 2 | 25 | 25 | 25.00 | 3.23 | 0.45 | -0.24 | -0.15 | 0.068 |

Read from the table:

- Coolant 20 to 80 degrees with the ambient at 25 degrees, three seeds: the rotor output of the steady state lies between 4.4 K below and 4.0 K above the boundary temperature (-4.39 to 3.97 K). Over all four outputs: -4.39 to 8.36 K (4.4 K below to 8.4 K above).
- Coolant and ambient both at 25 degrees, where a machine at rest is at 25 degrees: the rotor output of the steady state is 2.82 to 3.23 K above it (2.8 to 3.2 K). The three stator outputs: -0.38 to 0.45 K.
- The loss states at the steady state are not zero: the largest is 0.079 (on a scale from 0 to 1), the smallest 0.000.
- Settled: the largest change of any output between 12 and 48 hours is 0.0002 K, between 24 and 48 hours 0.0000 K.

So the restart after a long standstill does not equal a cold start. It equals this steady state, which the learned loss channels and the correction, both not zero at standstill, place away from the boundary temperature.
