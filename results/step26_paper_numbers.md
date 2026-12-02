# Numbers of the standstill scenario study (step 26) as quoted in the article and in its supplement

Computed by `scripts/26_standstill_paper_numbers.py` from `reports/step26_standstill_scenarios.json` (run at commit 7395483). Nothing was run again. The summary of the record was reproduced from its per-moment outputs before any number below was written.

Conventions. Over all 63 moments of a kind: per seed over the moments, then the mean of the three seeds (the record's own summary). Over a subset of the moments: on the output averaged over the three seeds.

## Sessions, moments, grid

- Fold C: 62 training sessions and 1 validation session, 63 sessions. Test sessions never loaded: 5.
- Key-off moments: 63 moments H (hottest measured rotor) and 63 moments D (largest measured winding-minus-rotor difference), after the first 10 min of each session, 126 in all. Three seeds.
- Factors c: 2, 3, 4, 8. Off-times: 5, 15, 30, 60, 120, 240, 480, 720 min (12 h). Conservative rule: the stored state advanced over T / 8. Hold lengths recorded: 24, from 0 to 12 h.
- Moments D with the measured rotor below the coolant temperature: 17 of 63 (coolant 65.6 to 91.6 degrees, rounded 66 to 92). Below the ambient temperature: 0. Rotor above both: 46.
- Moments H with the measured rotor below the coolant temperature: 3 of 63 (coolant 91.1 to 91.4 degrees, rounded 91 to 91). Below the ambient temperature: 0. Rotor above both: 60.

## The restart of the article (the stored state advanced over T) against the scenario, rotor

- Moments H, c = 2: largest mean under-estimate 8.41 K (8.4, whole kelvin 8) at 30 min. Largest under-estimate 18.49 K (18.5, whole kelvin 18) at 60 min.
- Moments H, c = 3: largest mean under-estimate 12.77 K (12.8, whole kelvin 13) at 60 min. Largest under-estimate 29.70 K (29.7, whole kelvin 30) at 60 min.
- Moments H, c = 4: largest mean under-estimate 16.15 K (16.1, whole kelvin 16) at 60 min. Largest under-estimate 36.95 K (36.9, whole kelvin 37) at 60 min.
- Moments H, c = 8: largest mean under-estimate 22.75 K (22.8, whole kelvin 23) at 60 min. Largest under-estimate 51.49 K (51.5, whole kelvin 51) at 60 min.
- Moments D, c = 2: largest mean under-estimate 4.79 K (4.8, whole kelvin 5) at 30 min. Largest under-estimate 11.06 K (11.1, whole kelvin 11) at 30 min.
- Moments D, c = 3: largest mean under-estimate 7.23 K (7.2, whole kelvin 7) at 30 min. Largest under-estimate 16.80 K (16.8, whole kelvin 17) at 60 min.
- Moments D, c = 4: largest mean under-estimate 8.88 K (8.9, whole kelvin 9) at 60 min. Largest under-estimate 21.23 K (21.2, whole kelvin 21) at 60 min.
- Moments D, c = 8: largest mean under-estimate 12.71 K (12.7, whole kelvin 13) at 60 min. Largest under-estimate 30.37 K (30.4, whole kelvin 30) at 60 min.

After 12 hours (720 min):

- c = 2: moments H mean -0.02, most negative -0.09, most positive 0.05 K. Moments D mean 0.01, most negative -0.07, most positive 0.10 K. Largest size over both kinds 0.10 K (0.1).
- c = 3: moments H mean -0.12, most negative -0.47, most positive 0.19 K. Moments D mean 0.01, most negative -0.36, most positive 0.43 K. Largest size over both kinds 0.47 K (0.5).
- c = 4: moments H mean -0.35, most negative -1.17, most positive 0.35 K. Moments D mean -0.03, most negative -0.89, most positive 0.89 K. Largest size over both kinds 1.17 K (1.2).
- c = 8: moments H mean -2.59, most negative -7.18, most positive 0.67 K. Moments D mean -0.94, most negative -4.77, most positive 2.90 K. Largest size over both kinds 7.18 K (7.2).

## Errors of the other sign (the restart above the scenario), by subset, output averaged over the seeds

- Traces at moments D that end above their key-off value after 12 h: 5 (sessions 42, 69, 71, 72, 80), all with the rotor below the coolant: True. At moments H: 0.
- Their first fall below the key-off value: 0.2 to 1.8 K.
- Largest error of the other sign: 7.20 K (7.2) at c = 8, 120 min, session 71 (measured rotor 63.8, coolant 91.6, winding 103.2 degrees). Its trace: 65.07 at key-off, 64.11 at 5 min, 65.01 at 15 min, 72.21 at 120 min, 74.12 at 12 h.
- Largest error of the other sign at the other moments D (traces that end below their key-off value): 1.98 K (2.0) at c = 8, 480 min.
- Moments D, rotor below the coolant (n = 17): largest error of the other sign 7.20 K (7.2) at c = 8, 120 min.
- Moments D, rotor above both boundary temperatures (n = 46): largest error of the other sign 1.36 K (1.4) at c = 8, 5 min.
- Moments H, rotor below the coolant (n = 3): largest error of the other sign 0.67 K (0.7) at c = 8, 720 min.
- Moments H, rotor above both boundary temperatures (n = 60): largest error of the other sign 0.56 K (0.6) at c = 8, 720 min.

## The conservative rule (the stored state advanced over T / 8), rotor

- Against a machine that cools as assumed (c = 1), moments H: largest mean over-estimate 22.75 K (22.8, whole kelvin 23) at 60 min, largest over-estimate 51.49 K (51.5, whole kelvin 51) at 60 min. It is the error of the restart at c = 8 with the sign turned.
- Against a machine that cools as assumed (c = 1), moments D: largest mean over-estimate 12.71 K (12.7, whole kelvin 13) at 60 min, largest over-estimate 30.37 K (30.4, whole kelvin 30) at 60 min. It is the error of the restart at c = 8 with the sign turned.
- Largest under-estimate, moments D, rotor below the coolant: 7.20 K (7.2) at c = 1, 120 min.
- Largest under-estimate, moments D, rotor above both boundary temperatures: 1.36 K (1.4) at c = 1, 5 min.
- Largest under-estimate, moments H, rotor below the coolant: 0.67 K (0.7) at c = 1, 720 min.
- Largest under-estimate, moments H, rotor above both boundary temperatures: 0.56 K (0.6) at c = 1, 720 min.
- Largest under-estimate at the moments D for c = 1: 7.20 K at 120 min.
- Largest under-estimate at the moments D for c = 2: 5.35 K at 240 min.
- Largest under-estimate at the moments D for c = 3: 3.92 K at 240 min.
- Largest under-estimate at the moments D for c = 4: 2.75 K at 240 min.

## The estimator's own zero-input rotor output after key-off

- Moments D with the rotor above both boundary temperatures (n = 46): largest rise above the key-off value, mean over the seeds of each seed's largest rise over the 24 hold lengths, at most 1.50 K (1.5), above 0.1 K in 11 moments, mean 0.10 K. Worst seed 1.83 K (1.8). Time of the largest rise of the mean output at that moment: 5 min.
- Moments H with the rotor above both boundary temperatures (n = 60): largest rise above the key-off value, mean over the seeds of each seed's largest rise over the 24 hold lengths, at most 0.35 K (0.4), above 0.1 K in 3 moments, mean 0.02 K. Worst seed 0.78 K (0.8). Time of the largest rise of the mean output at that moment: 3.75 min.

## Measured temperatures at the key-off moments

- Moments D: hottest of the four measured temperatures minus the rotor, median 40.9 K (whole kelvin 41), at most 98.9 K (whole kelvin 99). Coolant or ambient above the hottest of the four: 0 moments (the nearest is 11.6 K below).
- Moments H: hottest of the four measured temperatures minus the rotor, median 19.5 K (whole kelvin 19), at most 60.8 K (whole kelvin 61). Coolant or ambient above the hottest of the four: 0 moments (the nearest is 13.7 K below).

## The check of the four-node network as a scenario machine (part B, not used)

- 35 bench standstills. Mean absolute rotor error per standstill, averaged over the standstills: 3.01, 3.07, 2.61 K for the three seeds, mean 2.90 K against the gate of 2.0 K. Passed: False.
- Largest absolute errors 10.2, 10.1, 8.9 K.
- the check of the scenario machine FAILED its gate: part B's numbers are not to be used, no soak-back number goes into the paper.

## Worst of the four outputs (the record's summary), restart of the article

- Moments H, c = 2, 5 min: mean -12.76, most negative -23.39 K (size 23.39, whole kelvin 23).
- Moments H, c = 8, 5 min: mean -31.57, most negative -56.81 K (size 56.81, whole kelvin 57).
- Moments D, c = 2, 5 min: mean -13.23, most negative -25.29 K (size 25.29, whole kelvin 25).
- Moments D, c = 8, 5 min: mean -33.77, most negative -62.03 K (size 62.03, whole kelvin 62).

## One lag (analytic)

- c = 2: largest size of the error 0.250 of the excess at key-off, at T = 1.39 time constants.
- c = 3: largest size of the error 0.385 of the excess at key-off, at T = 1.65 time constants.
- c = 4: largest size of the error 0.472 of the excess at key-off, at T = 1.85 time constants.
- c = 8: largest size of the error 0.650 of the excess at key-off, at T = 2.38 time constants.
