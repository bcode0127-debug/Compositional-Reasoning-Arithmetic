# RoPE stats runs: pre-registered design

Written 2026-12-19, before any paired test, confidence interval or tail probability defined below was computed. Companion to `docs/design/pos-encoding-sweep.md` and `docs/design/tuning-control.md`. Changes after this commit go in a dated "Deviations" section at the end, never into the sections above it.

## Question

Study 1. Two runs, fixed on 2026-12-17.

1. Does the LSTM beat the RoPE Transformer on the same 1,000 in-distribution test expressions?
2. Is the RoPE Transformer's out-of-distribution accuracy (4 to 7 operations) above that of a constant-answer baseline?

### What was known when this was written

- Aggregate accuracies for every arm are committed. RoPE primary: test 21.4 / 18.0 / 21.5% and ops4 2.4 / 1.9 / 1.9% (seeds 0 / 1 / 2), with ops5 to ops7 beside them. LSTM test: 33.6 / 35.5 / 34.6%. R2 test: 19.6 / 19.7 / 19.5%. Constant answer: 1.4% on test and 1.2 / 1.6 / 1.4 / 2.2% on ops4 to ops7. On ops7 the RoPE aggregates sit below the baseline.
- `results_v2/per_seed_and_paired_stats.json` holds LSTM against the paper's sinusoidal Transformer on test, and `results_v2/baseline_paired_stats.json` holds both of those against the baseline on every split. The reproduction gate and controls B and C are therefore checks of the code, with known outcomes.
- The tuning control computed paired intervals for RoPE against sinusoidal and between RoPE cells. No McNemar test, interval or binomial tail comparing a RoPE run with the LSTM or with the constant-answer baseline has been computed. No per-example out-of-distribution vector exists for any RoPE checkpoint.
- The preflight before this file ran the test suite and the dataset checksums, read the committed aggregates above, hashed the local RoPE and R2 checkpoints, and checked only that committed vectors agree across files and that the baseline vectors follow the split order.

## Arms

| Arm | Source | Role |
|---|---|---|
| LSTM | `results_v2/all_splits_per_example.json`, `lstm_study1_seed{0,1,2}` (paper checkpoints) | run 1; control C |
| RoPE primary | `results_v2/pos_sweep/rope/study1/seed{0,1,2}` (sweep arm, training commit 01b5bb7) | runs 1 and 2 |
| RoPE replication (R2) | `results_v2/tuning_control/R2/study1/seed{0,1,2}` (tuning-control cell R2) | reported beside the primary arm, never swapped in for it |
| Constant answer | `results_v2/constant_output_baseline.json`, `study1` (modal target "0", `per_example_correct` per split) | run 2; controls B and C |
| Paper sinusoidal | `results_v2/all_splits_per_example.json`, `transformer_study1_seed{0,1,2}` | controls A and B |
| Sinusoidal retrain | `results_v2/pos_sweep/sinusoidal_retrain/study1/seed{0,1,2}/test_results.json` | control A |

No seed is dropped. The choice between the two RoPE arms is fixed here.

R2 status at preflight: no `tuning_control/` files on the Hugging Face repo. The local directory holds, for each seed, `best_model.pt`, `test_results.json` (with per-example flags) and `ood_results.json`, all untracked. R2 therefore stays in both runs. Its committed reference numbers are in `experiments/results/analysis_v2/tuning_control/readings.json`. Its checkpoints are identified by sha256:

| Seed | R2 `best_model.pt` sha256 |
|---|---|
| 0 | `f97daaff37215d99ac1ff754798fa9f481daaf72f8de597262c5aaccf4f54a30` |
| 1 | `b663078ff8ed4b93d9ca254e26aef2c470366f2bcc8a1be0c9603637ab2d870a` |
| 2 | `9e456a98c0b2629ab6f7c426644548ec0dc95a3a247df99d7050e0452c4d339e` |

Splits are `datasets_v2/study1/test.json` and `ood_ops4.json` to `ood_ops7.json`, identified by the sha256 in `datasets_v2/CHECKSUMS.txt`. The older committed vectors record no split hash; each is assigned the manifest hash of the split it names. New vectors record it.

## Tests

### Per-example vectors for RoPE

CPU only. Primary checkpoints come from `pos_sweep/rope/study1/seed{0,1,2}/best_model.pt` on the Hugging Face repo `Ajay0728/Compositional-reasoning-arithmetic` at revision `b7c7eadb31966ab35c9ce452e2fa13329241c614`, and each must match its sha256 in `CHECKPOINTS.md`. R2 checkpoints are the local files above. Decoding is free-running greedy with exact match, `torch.manual_seed(0)`, `torch.use_deterministic_algorithms(True)`, through `scripts/eval/eval_run_dir_splits.py`, which reuses the model builder and evaluation loop of `scripts/eval/eval_test_splits.py`.

**Fingerprint gate (stop rule).**

- Test split: the CPU vector must equal the recorded vector element for element. Primary: the committed `results_v2/pos_sweep/rope/study1/seed{k}/test_results.json`. R2: its local `test_results.json`, whose accuracy must also equal the committed reading. Any mismatch: stop, compute no statistics.
- Each out-of-distribution split: the CPU count of correct items is compared with the recorded accuracy (primary: `ood_results.json`; R2: `readings.json`). One item is 0.1 points. A difference of at most 3 items continues and is printed beside every number from that split. More than 3 items on any split: stop, compute no statistics. The limit comes from the 2026-10-29 hardware control, in which a change of GPU and training trajectory moved test accuracy by at most 0.3 points.
- The out-of-distribution comparison is of net counts, because no per-example vector was recorded: equal counts do not show equal vectors.

The statistics use the CPU vectors, unpatched.

### Shared definitions

- For a comparison of A minus B on one split: b counts items A gets right and B wrong, c the reverse.
- McNemar: exact two-sided binomial test on b and c (Dietterich 1998; Dror et al. 2018), `mcnemar_exact` imported from `scripts/analysis/per_seed_and_paired_stats.py`.
- Interval: paired item bootstrap, 95% percentile interval on A minus B in points (Berg-Kirkpatrick et al. 2012; Dror et al. 2018), `paired_bootstrap` imported from the same file, N_BOOT 10,000, BOOT_SEED 12345.
- Seed-averaged: for each item, each arm's mean correctness over seeds 0, 1 and 2; item bootstrap on the difference of the means; labelled "conditional on these three seeds". It carries no seed-to-seed variation.
- Multiplicity: Holm (1979) at alpha 0.05.
- alpha is 0.05 throughout.

### Run 1: LSTM minus RoPE

Seed k is paired with seed k. `test.json` is primary; ops4 to ops7 are secondary.

- Per seed and split: the 2x2 counts, exact McNemar, accuracy difference, interval.
- Per-seed differences: mean and SD over n = 3, descriptive only. No interval across three seeds.
- Seed-averaged difference with its item-bootstrap interval.
- Holm across the four out-of-distribution splits within each seed.
- Sensitivity: McNemar on all 9 pairings of LSTM seed with RoPE seed on `test.json`; minimum and maximum p.

### Run 2: RoPE minus the constant answer, ops4 to ops7

- Primary: per seed and split, exact McNemar of the RoPE vector against the baseline vector on the same 1,000 items, with the paired interval.
- Referee's specification, reported beside it: per seed and split, the exact one-sided binomial tail P(X >= k) of the RoPE correct count k against a fixed p0, the baseline's accuracy on that split (0.012, 0.016, 0.014, 0.022 for ops4 to ops7). It treats p0 as known and ignores the pairing.
- Seed-averaged item-bootstrap interval on RoPE minus baseline, per split.
- Holm across ops4 to ops7 within each seed, separately for each of the two tests.

## Decision rules

These give the only claim sentences. They are read on the primary arm. R2 gets the same tests and the same criteria, reported beside the primary arm, and does not change a claim.

**Run 1.** "The LSTM beats RoPE in distribution" is stated only if all 3 seeds give McNemar p < 0.05 and an interval for LSTM minus RoPE lying above 0. Otherwise the readings say "not established on k of 3 seeds", k being the number of seeds that miss either condition. ops4 to ops7 carry no claim rule in run 1.

**Run 2.** A seed rejects at ops N if its Holm-adjusted McNemar p is below 0.05 and RoPE has more items right than the baseline.

- "Above baseline at ops N" requires all 3 seeds to reject and the seed-averaged interval to lie above 0.
- Otherwise the readings say "above baseline on k of 3 seeds", k being the number of rejecting seeds.
- A non-significant test is not evidence of equality (Lakens 2017), so "at baseline" is never claimed. The only further sentence allowed is "within U points of the constant-answer baseline (95% upper bound)", U being the upper end of the two-sided 95% seed-averaged interval. It is written only when U > 0. When U <= 0 the whole interval is at or below the baseline: the readings report the interval, write no "within" sentence, and make no "below baseline" claim, since none is defined here.
- The binomial results do not enter a claim.

## Controls

Same code path as the runs, in their own section of the readings.

- **A, negative.** Sinusoidal retrain minus paper sinusoidal on `test.json`, seed k with seed k. Expected: no seed with McNemar p < 0.05. Prior information: the hardware control recorded retrain minus paper test differences of -0.30, -0.30 and -0.20 points, and the tuning control's per-seed intervals for the retrain against its own reference R1 span 0. The tuning control did not test the retrain against the paper checkpoints.
- **B, negative.** Paper sinusoidal against the baseline at ops4, direction "above". Expected: no seed rejects.
- **C, positive.** LSTM against the baseline at ops4. Expected: 3 of 3 seeds reject.

B and C run both tests (McNemar p < 0.05 with more items right than the baseline; one-sided binomial p < 0.05). Each covers one split, so no Holm. B fails if either test rejects on any seed. C fails if either test does not reject on any seed. A fails if McNemar p < 0.05 on any seed. If any control fails, "controls failed" is written at the top of the readings and the work stops after reporting.

**Reproduction gate (stop rule).** Before the runs, the new script recomputes LSTM against paper sinusoidal on `test.json`, seeds 0 to 2, from `results_v2/test_set_results.json`. Counts, accuracy difference and McNemar p must equal `results_v2/per_seed_and_paired_stats.json` `example_level.study1` exactly, and the interval ends must agree within 0.01 points. Any mismatch: stop.

## Outputs

- `experiments/results/analysis_v2/rope_stats/per_example/rope_seed{k}.json` and `r2_seed{k}.json`: per split n, accuracy, per-example flags and split sha256; plus checkpoint sha256, Hub revision (primary), torch and numpy versions, device.
- `experiments/results/analysis_v2/rope_stats/rope_stats.json`: keys `run1`, `run2`, `controls`, `provenance`.
- `experiments/results/analysis_v2/rope_stats/readings.md`: the first line names the commit of this file; one table per run; every number with its source file path.
- Code: `scripts/analysis/rope_stats.py`, `scripts/eval/eval_run_dir_splits.py`, `experiments/tests/test_rope_stats.py`.
- Nothing under `results_v2/` or `datasets_v2/` is written or changed.

## References

Berg-Kirkpatrick, T., Burkett, D., and Klein, D. (2012). An empirical investigation of statistical significance in NLP. EMNLP-CoNLL 2012, 995-1005.
Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. Neural Computation, 10(7), 1895-1923.
Dror, R., Baumer, G., Shlomov, S., and Reichart, R. (2018). The hitchhiker's guide to testing statistical significance in natural language processing. ACL 2018, 1383-1392 (P18-1128).
Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65-70.
Lakens, D. (2017). Equivalence tests: a practical primer for t tests, correlations, and meta-analyses. Social Psychological and Personality Science, 8(4), 355-362.

## Deviations

### 2026-12-19: Below-baseline rule (ops7)

The run-2 decision rules above had a case for "above baseline" and a case for a result that does not establish it, the not-distinguishable case ("above baseline on k of 3 seeds", with "within U points" when U > 0), and none for the below direction: for U <= 0 they make no "below baseline" claim. At 7 operations the seed-averaged 95% interval, conditional on these three seeds, for RoPE minus the constant answer is -2.77 to -0.87 points and McNemar is significant in the below direction on all 3 seeds (`experiments/results/analysis_v2/rope_stats/rope_stats.json`, `run2.primary.splits.ood_ops7.json`). A third rule is therefore added: "below the constant-answer baseline" is stated at an operation count when the whole seed-averaged 95% interval, conditional on these three seeds, is below 0 and all 3 seeds are significant in that direction (Holm-adjusted McNemar p below 0.05, with fewer items right than the baseline). It replaces the clause that makes no "below baseline" claim only where these conditions hold. The two existing rules are unchanged. This rule was added after the results were seen, so it is not pre-registered.
