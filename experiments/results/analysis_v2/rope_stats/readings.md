Pre-registration: `docs/design/rope-stats.md` at commit 46725912bdf1873ccac8dd9d9ac101f745eedecb.

# RoPE stats runs: readings

Written by `scripts/analysis/rope_stats.py` at code commit f4c269dd87fa57e15bcee7485064059c26ab670c. Differences are in points (1 point is 10 of 1,000 items). Intervals are 95% paired item bootstraps (10000 resamples, seed 12345). p is the exact two-sided McNemar test unless the column says binomial.

## Sources

The Source column names the files a row's vectors come from. Every derived number is also in `experiments/results/analysis_v2/rope_stats/rope_stats.json` (J).

| Key | File |
|---|---|
| L | `results_v2/all_splits_per_example.json`, `lstm_study1_seed{k}` |
| S | `results_v2/all_splits_per_example.json`, `transformer_study1_seed{k}` |
| T | `results_v2/pos_sweep/sinusoidal_retrain/study1/seed{k}/test_results.json` |
| B | `results_v2/constant_output_baseline.json`, `study1` |
| P{k} | `experiments/results/analysis_v2/rope_stats/per_example/rope_seed{k}.json` |
| Q{k} | `experiments/results/analysis_v2/rope_stats/per_example/r2_seed{k}.json` |
| J | `experiments/results/analysis_v2/rope_stats/rope_stats.json` |

## Claims (primary arm only)

- Run 1: the LSTM beats RoPE in distribution (J: `run1.primary.decision`).
- Run 2, ops 4: above baseline on 0 of 3 seeds; within 1.70 points of the constant-answer baseline (95% upper bound). Seed-averaged RoPE minus constant answer, 95% interval [-0.03, +1.70]. (J: `run2.primary.splits.ood_ops4.json`)
- Run 2, ops 5: above baseline on 0 of 3 seeds; within 0.44 points of the constant-answer baseline (95% upper bound). Seed-averaged RoPE minus constant answer, 95% interval [-1.20, +0.43]. (J: `run2.primary.splits.ood_ops5.json`)
- Run 2, ops 6: above baseline on 0 of 3 seeds; within 0.07 points of the constant-answer baseline (95% upper bound). Seed-averaged RoPE minus constant answer, 95% interval [-1.47, +0.07]. (J: `run2.primary.splits.ood_ops6.json`)
- Run 2, ops 7: above baseline on 0 of 3 seeds; below the constant-answer baseline (95% CI -2.77 to -0.87 points). Seed-averaged RoPE minus constant answer, 95% interval [-2.77, -0.87]. (J: `run2.primary.splits.ood_ops7.json`)
- Controls: all passed (J: `controls`).

## Run 1: LSTM minus RoPE, primary arm (sweep RoPE)

| Split | Seed | LSTM % | RoPE % | Both | LSTM only | RoPE only | Neither | Diff | 95% CI | p | Holm p (ops4-7) | RoPE CPU minus recorded (items) | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test.json | 0 | 33.6 | 21.4 | 115 | 221 | 99 | 565 | +12.20 | [+8.90, +15.70] | 7.52e-12 | n/a | +0 | L, P0 |
| test.json | 1 | 35.5 | 18.0 | 117 | 238 | 63 | 582 | +17.50 | [+14.30, +20.80] | 4.36e-25 | n/a | +0 | L, P1 |
| test.json | 2 | 34.6 | 21.5 | 132 | 214 | 83 | 571 | +13.10 | [+9.80, +16.40] | 1.71e-14 | n/a | +0 | L, P2 |
| test.json | 3-seed mean | 34.57 | 20.30 |  |  |  |  | +14.27 | [+11.97, +16.60] |  |  | +0 / +0 / +0 | L, P0-2 |
| ood_ops4.json | 0 | 14.4 | 2.4 | 7 | 137 | 17 | 839 | +12.00 | [+9.70, +14.40] | 1.73e-24 | 6.91e-24 | +0 | L, P0 |
| ood_ops4.json | 1 | 16.4 | 1.9 | 4 | 160 | 15 | 821 | +14.50 | [+12.10, +17.00] | 8.39e-32 | 3.36e-31 | +0 | L, P1 |
| ood_ops4.json | 2 | 13.7 | 1.9 | 6 | 131 | 13 | 850 | +11.80 | [+9.60, +14.10] | 1.05e-25 | 4.18e-25 | +0 | L, P2 |
| ood_ops4.json | 3-seed mean | 14.83 | 2.07 |  |  |  |  | +12.77 | [+11.07, +14.57] |  |  | +0 / +0 / +0 | L, P0-2 |
| ood_ops5.json | 0 | 9.5 | 1.6 | 6 | 89 | 10 | 895 | +7.90 | [+6.00, +9.80] | 5.52e-17 | 1.66e-16 | +0 | L, P0 |
| ood_ops5.json | 1 | 7.7 | 1.0 | 3 | 74 | 7 | 916 | +6.70 | [+5.00, +8.50] | 3.17e-15 | 9.5e-15 | +0 | L, P1 |
| ood_ops5.json | 2 | 7.5 | 1.1 | 2 | 73 | 9 | 916 | +6.40 | [+4.70, +8.20] | 1.38e-13 | 4.13e-13 | +0 | L, P2 |
| ood_ops5.json | 3-seed mean | 8.23 | 1.23 |  |  |  |  | +7.00 | [+5.70, +8.37] |  |  | +0 / +0 / +0 | L, P0-2 |
| ood_ops6.json | 0 | 2.8 | 1.1 | 0 | 28 | 11 | 961 | +1.70 | [+0.50, +2.90] | 0.00948 | 0.00948 | +0 | L, P0 |
| ood_ops6.json | 1 | 2.8 | 0.8 | 0 | 28 | 8 | 964 | +2.00 | [+0.90, +3.20] | 0.00119 | 0.00119 | +0 | L, P1 |
| ood_ops6.json | 2 | 2.5 | 0.3 | 1 | 24 | 2 | 973 | +2.20 | [+1.30, +3.20] | 1.05e-05 | 2.1e-05 | +0 | L, P2 |
| ood_ops6.json | 3-seed mean | 2.70 | 0.73 |  |  |  |  | +1.97 | [+1.20, +2.77] |  |  | +0 / +0 / +0 | L, P0-2 |
| ood_ops7.json | 0 | 2.1 | 0.4 | 0 | 21 | 4 | 975 | +1.70 | [+0.80, +2.70] | 0.000911 | 0.00182 | +0 | L, P0 |
| ood_ops7.json | 1 | 2.5 | 0.6 | 1 | 24 | 5 | 970 | +1.90 | [+0.90, +3.00] | 0.000546 | 0.00109 | +0 | L, P1 |
| ood_ops7.json | 2 | 1.8 | 0.3 | 0 | 18 | 3 | 979 | +1.50 | [+0.70, +2.40] | 0.00149 | 0.00149 | +0 | L, P2 |
| ood_ops7.json | 3-seed mean | 2.13 | 0.43 |  |  |  |  | +1.70 | [+1.07, +2.40] |  |  | +0 / +0 / +0 | L, P0-2 |

The 3-seed mean rows are conditional on these three seeds.

Per-seed differences, descriptive only (n = 3, no interval):

| Split | Seed 0 | Seed 1 | Seed 2 | Mean | SD | Source |
|---|---|---|---|---|---|---|
| test.json | +12.20 | +17.50 | +13.10 | +14.27 | 2.84 | L, P0-2 |
| ood_ops4.json | +12.00 | +14.50 | +11.80 | +12.77 | 1.50 | L, P0-2 |
| ood_ops5.json | +7.90 | +6.70 | +6.40 | +7.00 | 0.79 | L, P0-2 |
| ood_ops6.json | +1.70 | +2.00 | +2.20 | +1.97 | 0.25 | L, P0-2 |
| ood_ops7.json | +1.70 | +1.90 | +1.50 | +1.70 | 0.20 | L, P0-2 |

All 9 LSTM-seed by RoPE-seed pairings on `test.json`: McNemar p from 4.36e-25 to 7.52e-12 (L, P0-2; J: `run1.primary.sensitivity_test`).

Decision: the LSTM beats RoPE in distribution.

## Run 1: LSTM minus RoPE, replication (tuning-control R2)

| Split | Seed | LSTM % | RoPE % | Both | LSTM only | RoPE only | Neither | Diff | 95% CI | p | Holm p (ops4-7) | RoPE CPU minus recorded (items) | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test.json | 0 | 33.6 | 19.6 | 128 | 208 | 68 | 596 | +14.00 | [+10.90, +17.10] | 1.13e-17 | n/a | +0 | L, Q0 |
| test.json | 1 | 35.5 | 19.7 | 128 | 227 | 69 | 576 | +15.80 | [+12.60, +19.10] | 7.83e-21 | n/a | +0 | L, Q1 |
| test.json | 2 | 34.6 | 19.5 | 125 | 221 | 70 | 584 | +15.10 | [+11.80, +18.30] | 2.12e-19 | n/a | +0 | L, Q2 |
| test.json | 3-seed mean | 34.57 | 19.60 |  |  |  |  | +14.97 | [+12.67, +17.30] |  |  | +0 / +0 / +0 | L, Q0-2 |
| ood_ops4.json | 0 | 14.4 | 2.0 | 7 | 137 | 13 | 843 | +12.40 | [+10.20, +14.70] | 2.83e-27 | 1.13e-26 | +0 | L, Q0 |
| ood_ops4.json | 1 | 16.4 | 1.8 | 7 | 157 | 11 | 825 | +14.60 | [+12.30, +17.00] | 3.1e-34 | 1.24e-33 | +0 | L, Q1 |
| ood_ops4.json | 2 | 13.7 | 1.1 | 5 | 132 | 6 | 857 | +12.60 | [+10.50, +14.80] | 5.16e-32 | 2.07e-31 | +0 | L, Q2 |
| ood_ops4.json | 3-seed mean | 14.83 | 1.63 |  |  |  |  | +13.20 | [+11.47, +14.97] |  |  | +0 / +0 / +0 | L, Q0-2 |
| ood_ops5.json | 0 | 9.5 | 0.7 | 4 | 91 | 3 | 902 | +8.80 | [+7.00, +10.70] | 1.4e-23 | 4.2e-23 | +0 | L, Q0 |
| ood_ops5.json | 1 | 7.7 | 1.0 | 2 | 75 | 8 | 915 | +6.70 | [+5.00, +8.50] | 9.1e-15 | 2.73e-14 | +0 | L, Q1 |
| ood_ops5.json | 2 | 7.5 | 0.9 | 2 | 73 | 7 | 918 | +6.60 | [+4.90, +8.30] | 5.8e-15 | 1.74e-14 | +0 | L, Q2 |
| ood_ops5.json | 3-seed mean | 8.23 | 0.87 |  |  |  |  | +7.37 | [+6.07, +8.70] |  |  | +0 / +0 / +0 | L, Q0-2 |
| ood_ops6.json | 0 | 2.8 | 0.5 | 1 | 27 | 4 | 968 | +2.30 | [+1.30, +3.40] | 3.4e-05 | 6.79e-05 | +0 | L, Q0 |
| ood_ops6.json | 1 | 2.8 | 0.5 | 0 | 28 | 5 | 967 | +2.30 | [+1.20, +3.40] | 6.62e-05 | 6.62e-05 | +0 | L, Q1 |
| ood_ops6.json | 2 | 2.5 | 0.2 | 0 | 25 | 2 | 973 | +2.30 | [+1.30, +3.40] | 5.65e-06 | 1.13e-05 | +0 | L, Q2 |
| ood_ops6.json | 3-seed mean | 2.70 | 0.40 |  |  |  |  | +2.30 | [+1.57, +3.07] |  |  | +0 / +0 / +0 | L, Q0-2 |
| ood_ops7.json | 0 | 2.1 | 0.4 | 0 | 21 | 4 | 975 | +1.70 | [+0.80, +2.70] | 0.000911 | 0.000911 | +0 | L, Q0 |
| ood_ops7.json | 1 | 2.5 | 0.3 | 1 | 24 | 2 | 973 | +2.20 | [+1.30, +3.20] | 1.05e-05 | 2.1e-05 | +0 | L, Q1 |
| ood_ops7.json | 2 | 1.8 | 0.7 | 0 | 18 | 7 | 975 | +1.10 | [+0.10, +2.10] | 0.0433 | 0.0433 | +0 | L, Q2 |
| ood_ops7.json | 3-seed mean | 2.13 | 0.47 |  |  |  |  | +1.67 | [+1.03, +2.37] |  |  | +0 / +0 / +0 | L, Q0-2 |

The 3-seed mean rows are conditional on these three seeds.

Per-seed differences, descriptive only (n = 3, no interval):

| Split | Seed 0 | Seed 1 | Seed 2 | Mean | SD | Source |
|---|---|---|---|---|---|---|
| test.json | +14.00 | +15.80 | +15.10 | +14.97 | 0.91 | L, Q0-2 |
| ood_ops4.json | +12.40 | +14.60 | +12.60 | +13.20 | 1.22 | L, Q0-2 |
| ood_ops5.json | +8.80 | +6.70 | +6.60 | +7.37 | 1.24 | L, Q0-2 |
| ood_ops6.json | +2.30 | +2.30 | +2.30 | +2.30 | 0.00 | L, Q0-2 |
| ood_ops7.json | +1.70 | +2.20 | +1.10 | +1.67 | 0.55 | L, Q0-2 |

All 9 LSTM-seed by RoPE-seed pairings on `test.json`: McNemar p from 7.83e-21 to 5.36e-16 (L, Q0-2; J: `run1.replication_r2.sensitivity_test`).

Same run-1 criteria on R2 (not a claim): met, 3 of 3 seeds meet them.

## Run 2: RoPE minus the constant answer, primary arm (sweep RoPE)

| Split | Seed | RoPE % | Constant % | RoPE only | Constant only | Diff | 95% CI | p | Holm p | Count | p0 | Binomial p (one-sided) | Holm binomial p | RoPE CPU minus recorded (items) | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ood_ops4.json | 0 | 2.4 | 1.2 | 23 | 11 | +1.20 | [+0.10, +2.30] | 0.0576 | 0.173 | 24 of 1000 | 0.012 | 0.00137 | 0.00548 | +0 | P0, B |
| ood_ops4.json | 1 | 1.9 | 1.2 | 18 | 11 | +0.70 | [-0.30, +1.80] | 0.265 | 0.79 | 19 of 1000 | 0.012 | 0.0365 | 0.146 | +0 | P1, B |
| ood_ops4.json | 2 | 1.9 | 1.2 | 19 | 12 | +0.70 | [-0.40, +1.80] | 0.281 | 0.562 | 19 of 1000 | 0.012 | 0.0365 | 0.146 | +0 | P2, B |
| ood_ops4.json | 3-seed mean | 2.07 | 1.2 |  |  | +0.87 | [-0.03, +1.70] |  |  |  |  |  |  | +0 / +0 / +0 | P0-2, B |
| ood_ops5.json | 0 | 1.6 | 1.6 | 13 | 13 | +0.00 | [-1.00, +1.00] | 1 | 1 | 16 of 1000 | 0.016 | 0.534 | 1 | +0 | P0, B |
| ood_ops5.json | 1 | 1.0 | 1.6 | 8 | 14 | -0.60 | [-1.50, +0.30] | 0.286 | 0.79 | 10 of 1000 | 0.016 | 0.958 | 1 | +0 | P1, B |
| ood_ops5.json | 2 | 1.1 | 1.6 | 11 | 16 | -0.50 | [-1.50, +0.50] | 0.442 | 0.562 | 11 of 1000 | 0.016 | 0.924 | 1 | +0 | P2, B |
| ood_ops5.json | 3-seed mean | 1.23 | 1.6 |  |  | -0.37 | [-1.20, +0.43] |  |  |  |  |  |  | +0 / +0 / +0 | P0-2, B |
| ood_ops6.json | 0 | 1.1 | 1.4 | 10 | 13 | -0.30 | [-1.20, +0.60] | 0.678 | 1 | 11 of 1000 | 0.014 | 0.826 | 1 | +0 | P0, B |
| ood_ops6.json | 1 | 0.8 | 1.4 | 7 | 13 | -0.60 | [-1.50, +0.30] | 0.263 | 0.79 | 8 of 1000 | 0.014 | 0.969 | 1 | +0 | P1, B |
| ood_ops6.json | 2 | 0.3 | 1.4 | 3 | 14 | -1.10 | [-1.90, -0.30] | 0.0127 | 0.0382 | 3 of 1000 | 0.014 | 1 | 1 | +0 | P2, B |
| ood_ops6.json | 3-seed mean | 0.73 | 1.4 |  |  | -0.67 | [-1.47, +0.07] |  |  |  |  |  |  | +0 / +0 / +0 | P0-2, B |
| ood_ops7.json | 0 | 0.4 | 2.2 | 4 | 22 | -1.80 | [-2.80, -0.80] | 0.000534 | 0.00213 | 4 of 1000 | 0.022 | 1 | 1 | +0 | P0, B |
| ood_ops7.json | 1 | 0.6 | 2.2 | 6 | 22 | -1.60 | [-2.70, -0.60] | 0.00372 | 0.0149 | 6 of 1000 | 0.022 | 1 | 1 | +0 | P1, B |
| ood_ops7.json | 2 | 0.3 | 2.2 | 3 | 22 | -1.90 | [-2.90, -1.00] | 0.000157 | 0.000626 | 3 of 1000 | 0.022 | 1 | 1 | +0 | P2, B |
| ood_ops7.json | 3-seed mean | 0.43 | 2.2 |  |  | -1.77 | [-2.77, -0.87] |  |  |  |  |  |  | +0 / +0 / +0 | P0-2, B |

The 3-seed mean rows are conditional on these three seeds.

- Decision, ops 4: above baseline on 0 of 3 seeds; within 1.70 points of the constant-answer baseline (95% upper bound). Seed-averaged RoPE minus constant answer, 95% interval [-0.03, +1.70].
- Decision, ops 5: above baseline on 0 of 3 seeds; within 0.44 points of the constant-answer baseline (95% upper bound). Seed-averaged RoPE minus constant answer, 95% interval [-1.20, +0.43].
- Decision, ops 6: above baseline on 0 of 3 seeds; within 0.07 points of the constant-answer baseline (95% upper bound). Seed-averaged RoPE minus constant answer, 95% interval [-1.47, +0.07].
- Decision, ops 7: above baseline on 0 of 3 seeds; below the constant-answer baseline (95% CI -2.77 to -0.87 points). Seed-averaged RoPE minus constant answer, 95% interval [-2.77, -0.87].

U in a "within" sentence is rounded up to two decimals, since it is an upper bound.

The referee's one-sided binomial, reported beside the primary test and not part of any claim, rejects after Holm on: 1 of 3 seeds at ops 4, 0 of 3 seeds at ops 5, 0 of 3 seeds at ops 6, 0 of 3 seeds at ops 7.
Reported for completeness; it treats the baseline's accuracy on this sample as fixed and therefore understates variance, and McNemar is the pre-registered test that sets the claim.

## Run 2: RoPE minus the constant answer, replication (tuning-control R2)

| Split | Seed | RoPE % | Constant % | RoPE only | Constant only | Diff | 95% CI | p | Holm p | Count | p0 | Binomial p (one-sided) | Holm binomial p | RoPE CPU minus recorded (items) | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ood_ops4.json | 0 | 2.0 | 1.2 | 20 | 12 | +0.80 | [-0.30, +1.90] | 0.215 | 0.215 | 20 of 1000 | 0.012 | 0.0206 | 0.0824 | +0 | Q0, B |
| ood_ops4.json | 1 | 1.8 | 1.2 | 17 | 11 | +0.60 | [-0.40, +1.60] | 0.345 | 0.573 | 18 of 1000 | 0.012 | 0.0618 | 0.247 | +0 | Q1, B |
| ood_ops4.json | 2 | 1.1 | 1.2 | 11 | 12 | -0.10 | [-1.10, +0.80] | 1 | 1 | 11 of 1000 | 0.012 | 0.654 | 1 | +0 | Q2, B |
| ood_ops4.json | 3-seed mean | 1.63 | 1.2 |  |  | +0.43 | [-0.43, +1.23] |  |  |  |  |  |  | +0 / +0 / +0 | Q0-2, B |
| ood_ops5.json | 0 | 0.7 | 1.6 | 4 | 13 | -0.90 | [-1.70, -0.10] | 0.049 | 0.147 | 7 of 1000 | 0.016 | 0.996 | 1 | +0 | Q0, B |
| ood_ops5.json | 1 | 1.0 | 1.6 | 8 | 14 | -0.60 | [-1.50, +0.30] | 0.286 | 0.573 | 10 of 1000 | 0.016 | 0.958 | 1 | +0 | Q1, B |
| ood_ops5.json | 2 | 0.9 | 1.6 | 9 | 16 | -0.70 | [-1.70, +0.30] | 0.23 | 0.459 | 9 of 1000 | 0.016 | 0.979 | 1 | +0 | Q2, B |
| ood_ops5.json | 3-seed mean | 0.87 | 1.6 |  |  | -0.73 | [-1.53, +0.00] |  |  |  |  |  |  | +0 / +0 / +0 | Q0-2, B |
| ood_ops6.json | 0 | 0.5 | 1.4 | 4 | 13 | -0.90 | [-1.70, -0.10] | 0.049 | 0.147 | 5 of 1000 | 0.014 | 0.998 | 1 | +0 | Q0, B |
| ood_ops6.json | 1 | 0.5 | 1.4 | 5 | 14 | -0.90 | [-1.80, -0.10] | 0.0636 | 0.191 | 5 of 1000 | 0.014 | 0.998 | 1 | +0 | Q1, B |
| ood_ops6.json | 2 | 0.2 | 1.4 | 2 | 14 | -1.20 | [-2.00, -0.40] | 0.00418 | 0.0167 | 2 of 1000 | 0.014 | 1 | 1 | +0 | Q2, B |
| ood_ops6.json | 3-seed mean | 0.40 | 1.4 |  |  | -1.00 | [-1.80, -0.27] |  |  |  |  |  |  | +0 / +0 / +0 | Q0-2, B |
| ood_ops7.json | 0 | 0.4 | 2.2 | 3 | 21 | -1.80 | [-2.80, -0.90] | 0.000277 | 0.00111 | 4 of 1000 | 0.022 | 1 | 1 | +0 | Q0, B |
| ood_ops7.json | 1 | 0.3 | 2.2 | 3 | 22 | -1.90 | [-2.90, -0.90] | 0.000157 | 0.000626 | 3 of 1000 | 0.022 | 1 | 1 | +0 | Q1, B |
| ood_ops7.json | 2 | 0.7 | 2.2 | 6 | 21 | -1.50 | [-2.50, -0.50] | 0.00592 | 0.0178 | 7 of 1000 | 0.022 | 1 | 1 | +0 | Q2, B |
| ood_ops7.json | 3-seed mean | 0.47 | 2.2 |  |  | -1.73 | [-2.67, -0.87] |  |  |  |  |  |  | +0 / +0 / +0 | Q0-2, B |

The 3-seed mean rows are conditional on these three seeds.

- Same run-2 criteria on R2 (not a claim), ops 4: above baseline on 0 of 3 seeds; within 1.24 points of the constant-answer baseline (95% upper bound). Seed-averaged RoPE minus constant answer, 95% interval [-0.43, +1.23].
- Same run-2 criteria on R2 (not a claim), ops 5: above baseline on 0 of 3 seeds. Seed-averaged RoPE minus constant answer, 95% interval [-1.53, +0.00].
- Same run-2 criteria on R2 (not a claim), ops 6: above baseline on 0 of 3 seeds. Seed-averaged RoPE minus constant answer, 95% interval [-1.80, -0.27].
- Same run-2 criteria on R2 (not a claim), ops 7: above baseline on 0 of 3 seeds; below the constant-answer baseline (95% CI -2.67 to -0.87 points). Seed-averaged RoPE minus constant answer, 95% interval [-2.67, -0.87].

U in a "within" sentence is rounded up to two decimals, since it is an upper bound.

The referee's one-sided binomial, reported beside the primary test and not part of any claim, rejects after Holm on: 0 of 3 seeds at ops 4, 0 of 3 seeds at ops 5, 0 of 3 seeds at ops 6, 0 of 3 seeds at ops 7.
Reported for completeness; it treats the baseline's accuracy on this sample as fixed and therefore understates variance, and McNemar is the pre-registered test that sets the claim.

## Controls

### A, negative: sinusoidal retrain minus paper sinusoidal, `test.json`

| Seed | Retrain % | Paper % | Retrain only | Paper only | Diff | 95% CI | p | Rejects | Source |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 7.6 | 7.9 | 24 | 27 | -0.30 | [-1.70, +1.10] | 0.78 | no | T, S |
| 1 | 7.4 | 7.7 | 25 | 28 | -0.30 | [-1.70, +1.10] | 0.784 | no | T, S |
| 2 | 7.7 | 7.9 | 17 | 19 | -0.20 | [-1.40, +0.90] | 0.868 | no | T, S |

Expected: no seed rejects. Passed.

### B, negative: paper sinusoidal minus the constant answer, `ood_ops4.json`

| Seed | Paper sinusoidal % | Constant % | Model only | Constant only | Diff | 95% CI | p | Binomial p (one-sided) | Rejects (McNemar / binomial) | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.2 | 1.2 | 12 | 12 | +0.00 | [-1.00, +1.00] | 1 | 0.539 | no / no | S, B |
| 1 | 0.4 | 1.2 | 4 | 12 | -0.80 | [-1.60, +0.00] | 0.0768 | 0.998 | no / no | S, B |
| 2 | 0.4 | 1.2 | 4 | 12 | -0.80 | [-1.60, +0.00] | 0.0768 | 0.998 | no / no | S, B |

Expected: no seed rejects. Passed.

### C, positive: LSTM minus the constant answer, `ood_ops4.json`

| Seed | LSTM % | Constant % | Model only | Constant only | Diff | 95% CI | p | Binomial p (one-sided) | Rejects (McNemar / binomial) | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 14.4 | 1.2 | 143 | 11 | +13.20 | [+11.00, +15.50] | 1.9e-30 | 3.16e-104 | yes / yes | L, B |
| 1 | 16.4 | 1.2 | 162 | 10 | +15.20 | [+12.90, +17.60] | 1.7e-36 | 9.19e-128 | yes / yes | L, B |
| 2 | 13.7 | 1.2 | 135 | 10 | +12.50 | [+10.30, +14.80] | 3.99e-29 | 2.59e-96 | yes / yes | L, B |

Expected: 3 of 3 seeds reject. Passed.

## Gates

Reproduction: LSTM against paper sinusoidal on test, recomputed from `results_v2/test_set_results.json`, matches `results_v2/per_seed_and_paired_stats.json` `example_level.study1` on all 3 seeds.

Fingerprint: CPU vectors against the training machine's record.

| Arm | Seed | Test items differing | CPU minus recorded, ops4 / 5 / 6 / 7 (items) | Recorded in |
|---|---|---|---|---|
| rope | 0 | 0 | +0 / +0 / +0 / +0 | `results_v2/pos_sweep/rope/study1/seed0/test_results.json` and `results_v2/pos_sweep/rope/study1/seed0/ood_results.json` |
| rope | 1 | 0 | +0 / +0 / +0 / +0 | `results_v2/pos_sweep/rope/study1/seed1/test_results.json` and `results_v2/pos_sweep/rope/study1/seed1/ood_results.json` |
| rope | 2 | 0 | +0 / +0 / +0 / +0 | `results_v2/pos_sweep/rope/study1/seed2/test_results.json` and `results_v2/pos_sweep/rope/study1/seed2/ood_results.json` |
| r2 | 0 | 0 | +0 / +0 / +0 / +0 | `results_v2/tuning_control/R2/study1/seed0/test_results.json` and `experiments/results/analysis_v2/tuning_control/readings.json` |
| r2 | 1 | 0 | +0 / +0 / +0 / +0 | `results_v2/tuning_control/R2/study1/seed1/test_results.json` and `experiments/results/analysis_v2/tuning_control/readings.json` |
| r2 | 2 | 0 | +0 / +0 / +0 / +0 | `results_v2/tuning_control/R2/study1/seed2/test_results.json` and `experiments/results/analysis_v2/tuning_control/readings.json` |

Out of distribution the comparison is of net counts: no per-example vector was recorded there.
