# PR-A6 draft: one correction rule for every baseline test (Dec 28 2026)

Status: LOCKED Dec 28 2026 10:26 AM ET as draft 2 (Claude check; Referee OK 10:25 AM in the FP-1 thread; Zay approved 10:26 AM). Gates in order: Claude sycophancy check (end of this file), Referee OK, Zay's approval. No verdict, count or p value is recomputed until this file is locked and committed alone in the code repo.
Plan item: FP-2 A6 ("one correction rule across arms ... pre-registered before any recomputation: rule, seed set and test fixed and gated first").
Reviews behind it: CR-1a Opus M8 (recomputed Holm from Table A1 discordant counts), CR-1b Muse M5 (verdict rules and statistical units shift across analyses).

## What is not blind

This rule is written after the main-pair verdicts are known and after Opus's recomputation was read. It cannot be a blind pre-registration. What it can do is fix the rule on grounds that exist apart from the outcome, and fix it before the recompute packet runs. The ground chosen below is the one rule this project wrote before seeing any data for an arm: the RoPE baseline tests in docs/design/rope-stats.md, committed before the RoPE numbers were computed (stats packet 6b1e5167, STEP 1, "No number is computed before this commit"; project notes give the pre-registration commit as 4672591, to be confirmed by the packet).

## The rule

1. **Correction.** Holm (1979) step-down at family-wise alpha = 0.05.
2. **Family.** One model, one positional-encoding arm, one study, one seed: the four out-of-distribution tests at 4, 5, 6 and 7 operations (m = 4). This is the family the RoPE pre-registration already uses ("Holm across ops4 to ops7 within each seed, for each test"). Study 2 has one OOD file, so its family has m = 1 and Holm leaves its p unchanged.
3. **Seed set.** Seeds 0, 1 and 2, every arm. No seed is dropped or added after numbers are seen. For RoPE the primary arm is the sweep arm (pos_sweep/rope); the tuning-control R2 replication is reported beside it under the same rule and never replaces it.
4. **Test that sets the verdict.** The exact (conditional, two-sided) McNemar test on the discordant pairs of model versus constant-answer baseline, on the same 1,000 items, from mcnemar_exact in scripts/analysis/per_seed_and_paired_stats.py. The Holm-adjusted p sets the verdict:
   - above: adjusted p < 0.05 and model-only discordant count > baseline-only count;
   - below: adjusted p < 0.05 and baseline-only count > model-only count (this label stays marked post hoc, as Appendix D already says);
   - indistinguishable: adjusted p >= 0.05.
   The direction is read from the discordant counts, so a two-sided test gives a directional verdict; with Holm at 0.05 this keeps the chance of any false verdict in a family, wrong direction included, at or below 0.05.
5. **The interval.** The paired bootstrap 95% percentile interval on the per-example accuracy difference stays as computed, unadjusted, 10,000 resamples, with its existing seed: 20260809 for the main-pair baseline cells (Table 3 caption, ood-baseline) and 12345 for RoPE (BOOT_SEED in its pre-registration). New tests (FP-2 C1, and ALiBi or learned absolute if they get tests) use 20260809. It is reported as the effect size and no longer sets any verdict, so no interval is recomputed and no bootstrap seed can move a verdict.
6. **Seed counts and the summary claim.** Tables report verdicts per seed and counts of seeds ("above on k of 3"). A cell is called above (or below) without qualification only when all three seeds give that verdict under rule 4 and the seed-averaged item-bootstrap interval excludes zero on the same side, as the RoPE pre-registration requires. A non-significant cell is never called "at baseline"; the only sentence allowed is "within U points of the constant-answer baseline (95% upper bound)" (Lakens 2017), or the existing "indistinguishable". The across-seed counts ("above on k of 3") are replication counts: Holm controls error within each seed's family of four, and the counts carry no family-wise control across seeds. The paper says so in one sentence where the counts first appear.

## What the rule covers

- Covered: every per-seed test of a model against the constant-answer baseline. Sinusoidal LSTM and sinusoidal Transformer (Study 1, Table 3, Appendix A1), the RoPE sweep arm and its R2 replication, Study 2's single OOD test if it is reported in A3, the C1 data-size runs, and ALiBi and learned absolute if A4 gives them baseline tests (a decision for the Referee and Zay, below).
- What changes per covered cell: the McNemar p gains a Holm-adjusted column beside the raw p, and the verdict is read from the adjusted p. The interval does not change.
- Not covered, with the reason:
  - In-distribution comparisons (LSTM vs Transformer per seed and encoding; RoPE vs sinusoidal per seed). Each claim there is "on every seed", a conjunction of single tests. An intersection-union test at level alpha on each component has level alpha for the conjunction, with no adjustment (Berger 1982). They keep the existing decision rule: stated only if all three seeds give p < 0.05 with an interval excluding zero.
  - Tuning-control OOD means: descriptive, no tests, as now.
  - Probe comparisons against input baselines: a separate instrument with its own intervals, out of A6's scope.

## Which verdict counts move, as Opus reported them (not recomputed here)

CR-1a M8 recomputed the McNemar p values from the Table A1 discordant counts and applied Holm over the four operation counts per seed. Its reported changes:
1. LSTM at 6 operations: Table 3 has "above 2 of 3"; Opus reports no seed significant after Holm (0.067, 0.077, 0.16).
2. Transformer at 5 operations: Table 3 has "below 2 of 3"; Opus reports the below verdicts gone on all seeds.
3. Transformer at 6 operations: Table 3 has "below 3 of 3"; Opus reports the below verdicts gone on seeds 1 and 2.
Opus also reports that the LSTM at 4 and 5 operations "survives easily". These are the reviewer's figures. The recompute packet produces the project's own, under this locked rule, and any difference from Opus is reported as found.

## What the paper must then say

- Section 3, Evaluation: one sentence replacing "the RoPE baseline tests carry McNemar p values Holm-adjusted over the four operation counts, and the other comparisons are unadjusted" with the rule above.
- Appendix D, Deviations: a fourth entry. The main-pair baseline verdicts were first set by the unadjusted bootstrap interval; after review, every baseline verdict uses the Holm-adjusted exact McNemar rule that the RoPE pre-registration had fixed. Appendix A1 keeps the raw p and the interval beside the adjusted p, so a reader can see both.
- Every text that quotes a moved count (abstract, intro, Results block 1, Discussion) reopens once, after the B and C1 results, per FP-2 order step 5.

## Controls for the recompute packet

Reuse the RoPE pre-registration's controls with the Holm step added: (A) negative, sinusoidal retrain vs paper sinusoidal on test.json, no seed rejects; (B) negative, paper sinusoidal vs baseline at 4 operations, no seed above; (C) positive, LSTM vs baseline at 4 operations, 3 of 3 above after Holm. Plus a unit test: holm([0.01, 0.04, 0.03, 0.5], 0.05) rejects [True, False, False, False]. If any control fails, stop and report.

## Open for the Referee and Zay

- Decided (Referee, Dec 28 10:10 AM): ALiBi and learned absolute get baseline tests under this rule, from per-example free-running vectors produced by a CPU eval packet. Their numbers do not exist yet, so the rule is fixed before them.

## Sources

- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6(2), 65–70.
- Bender, R. and Lange, S. (2001). Adjusting for multiple testing: when and how? Journal of Clinical Epidemiology 54, 343–349. Read Dec 28: adjustment is required in confirmatory studies; first define "which tests of a study belong to one experiment"; a family is the set of tests "summarized in one conclusion"; exploratory tests are "for descriptive purposes but not for decision making".
- Berger, R. L. (1982). Multiparameter hypothesis testing and acceptance sampling. Technometrics 24(4), 295–300 (intersection-union tests).
- Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. Neural Computation 10(7) (McNemar for two classifiers on one test set; already cited in the RoPE pre-registration).
- Dror, R., Baumer, G., Shlomov, S. and Reichart, R. (2018). The hitchhiker's guide to testing statistical significance in NLP. ACL (P18-1128) (already cited in the RoPE pre-registration).
- Dror, R., Baumer, G., Bogomolov, M. and Reichart, R. (2017). Replicability analysis for natural language processing: testing significance with multiple datasets. TACL 5 (Q17-1033). Read Dec 28: counts datasets with an effect by partial conjunction; K_Bonferroni uses (N - u + 1) p(u), valid under any dependence, with Holm for identifying which.
- Fagerland, M. W., Lydersen, S. and Laake, P. (2013). The McNemar test for binary matched-pairs data: mid-p and asymptotic are better than exact conditional. BMC Medical Research Methodology 13:91. Read Dec 28: exact conditional type I error "barely above 3%, even for as much as 100 matched pairs"; mid-p recommended "in any situation".
- Strassburger, K. and Bretz, F. (2008). Compatible simultaneous lower confidence bounds for the Holm procedure and other Bonferroni-based closed tests. Statistics in Medicine 27(24), 4914–4927. As restated in "Informative simultaneous confidence intervals", arXiv 2402.13719, read Dec 28: for Holm, "the bounds for rejected hypotheses are only informative if all hypotheses are rejected". This is why the interval is left unadjusted and descriptive rather than replaced by a Holm-compatible interval.
- Lakens, D. (2017). Equivalence tests. Social Psychological and Personality Science 8(4) (a non-significant test does not show equivalence).
- Project: docs/design/rope-stats.md (RoPE pre-registration); main.tex Section 3 Evaluation, Table 3 caption, Appendix A1 caption (four interval bounds at exactly 0.0), Appendix D.

## Sycophancy check

**Where I disagree with the plan.** FP-2 frames A6 as "Holm per seed over four op counts, or none with the reason". "None" is not a live option here. The RoPE tests were pre-registered with Holm, so dropping correction would loosen a written rule after its results were seen, and Bender and Lange (2001) would then make every baseline verdict descriptive, which the abstract's "on every seed" language does not allow.

**Strongest case against this rule.** It is not strict enough. Bender and Lange define the family as the tests summarized in one conclusion, and the paper's conclusion per model ("graded decay through five operations, gone by seven") rests on all twelve cells, four operation counts by three seeds. Holm over those twelve would control error for that sentence; Holm over four per seed controls it per seed only, and the "k of 3" counts across seeds stay uncorrected. Dror et al. (2017) give the principled count of replications with an effect, K_Bonferroni, and per-seed Holm is not that. A reviewer can say the rule was picked because it is the lenient one of the defensible pair.

My answer: the per-seed family is the only one the project wrote down before any arm's results, seeds are replications of one hypothesis per cell rather than separate hypotheses, and the counts are reported as replication counts, not as FWER-controlled claims. That is a judgment, so it goes to the Referee as the main point to rule on.

**Second case against: the test, not the correction.** Fagerland et al. (2013) find the exact conditional McNemar test conservative (type I barely above 3% at 100 pairs) and recommend the mid-p version. A conservative test pushes cells toward "indistinguishable". That cuts against the LSTM at 6 operations and against every "below" verdict, and it slightly favours the paper's Transformer null, since an "above" verdict is harder to reach. Switching to mid-p now would move borderline cells after their values are known, which is the forking-path problem this file exists to avoid. So I keep exact, as Zay specified and as the code and RoPE pre-registration already use, and the paper should name the conservativeness in one clause.

**Other ways to attack the problem.**
- Holm over all twelve tests per model and arm (stricter; above).
- K_Bonferroni over seeds per cell (Dror et al. 2017), replacing "k of 3" with a count that has error control.
- One-sided tests for "above" only, as originally pre-registered, with "below" left descriptive. This removes the post hoc label instead of carrying it.
- A pooled test across seeds per cell (seed-averaged correctness, item bootstrap), with seeds as a nuisance. Fewer tests, one verdict per cell, but it hides seed disagreement, which the paper reports on purpose.
- An equivalence test (TOST) against a stated margin for the Transformer's "at baseline" reading, instead of inferring it from non-rejection (Lakens 2017). This would turn the paper's main null into a tested claim, and it needs a margin fixed now.

**What would change the answer.** If the Referee holds that the family must match the per-model conclusion, the rule becomes Holm over twelve per model and arm, fixed before recompute. If the recompute packet cannot confirm that docs/design/rope-stats.md was committed before the RoPE numbers, the main ground for the per-seed family is gone and the choice should be reopened. If Zay wants the "at baseline" reading tested rather than inferred, TOST needs its margin written into this file before the packet runs.
