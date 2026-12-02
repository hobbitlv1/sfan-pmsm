# Step 21: the decision rule under no true difference

Rule: better / worse only when |difference of the two three-seed means| > the larger of the two seed sds (ddof 0); against a number without spread: > the seed sd of this work.

A property of the rule alone; no model, no data, no test read. Three seeds per arm; arm a has true mean 0 and sd 1, arm b true mean = the stated difference and sd = the stated ratio.

## Closed form (equal true means, normal seed noise, equal variances)

- two arms: 1 - 2/sqrt(3) + 1/sqrt(5) = 0.2925 (29.3%); 14.6% in each direction
- one arm against a constant: 1 - 1/sqrt(2) = 0.2929 (29.3%)

## Simulation (4,000,000 comparisons per case)

| case | declared, any direction | a lower | a higher | standard error |
| --- | ---: | ---: | ---: | ---: |
| two arms, equal means, normal noise, equal variances | 29.3% | 14.6% | 14.6% | 0.02% |
| one arm against a constant equal to its true mean, normal noise | 29.3% | 14.6% | 14.6% | 0.02% |
| two arms, equal means, normal noise, sd ratio 2 | 29.7% | 14.8% | 14.8% | 0.02% |
| two arms, equal means, normal noise, sd ratio 4 | 29.7% | 14.9% | 14.8% | 0.02% |
| two arms, equal means, Student-t noise (3 degrees of freedom), equal variances | 28.5% | 14.2% | 14.2% | 0.02% |
| two arms, true difference of 1 seed sd, normal noise, equal variances | 54.5% | 53.1% | 1.4% | 0.02% |
| two arms, true difference of 2 seed sd, normal noise, equal variances | 88.5% | 88.4% | 0.0% | 0.02% |
| two arms, true difference of 3 seed sd, normal noise, equal variances | 98.9% | 98.9% | 0.0% | 0.01% |

Reading. With no true difference the rule declares one in 29% of comparisons: it is a screen at roughly one seed sd, not a test at the 5% level. Unequal variances and heavy-tailed noise change the rate little (28.5% to 29.7% in the three cases above). A true difference of one seed sd is declared in its direction in 53% of comparisons, of two in 88%, of three in 99%. Seed noise in the manuscript's tables is neither independent across cells (the same runs feed several cells) nor known to be normal, so these rates describe the rule, not the tables.

## Verdict cells in the manuscript's tables

115 cells in 5 tables carry 141 single verdicts (a cell such as 'better / worse' carries two). No correction for the number of comparisons is applied in the manuscript.

| table | cells | verdicts |
| --- | ---: | ---: |
| tab:foldD | 10 | 10 |
| tab:oof | 3 | 5 |
| tab:retrained | 78 | 78 |
| tab:size | 12 | 24 |
| tab:transferretrained | 12 | 24 |
