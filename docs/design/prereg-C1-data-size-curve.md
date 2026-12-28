# PR-C1 draft: data-size curve, sizes and decision rule (Dec 28 2026)

Status: LOCKED Dec 28 2026 10:36 AM ET as draft 3 (C1-only amendment; Claude check; Referee OK 10:33 AM, ts 1798472037.270319, point 4 added; Zay approved 10:36 AM). Supersedes the 10:26 AM file. Reopened Dec 28 10:32 AM: at the 10:26 lock the recipe-check threshold was changed from the ID-accuracy range that draft 2 named to the validation range, an edit made after both gates; this draft also replaces that threshold rule. PR-A6 is untouched. Gates in order: Claude sycophancy check (end of this file), Referee OK, Zay's approval. No curve run starts until this file is locked and committed alone in the code repo. Tests follow PR-A6 as locked; if A6 changes, the test lines here change with it.
Plan item: FP-2 C1 ("both models at 8k (existing) and larger sizes set from a cost estimate and a literature check; three seeds; ID and OOD buckets only ... decision rule, written and gated before any run").
Reviews behind it: CR-1a Opus F1 ("A training-size curve (for example 8k, 80k, 800k) for both models"; question 1: "What happens to both models with 10 to 100 times more training data?"), CR-1b Muse M7 (low ID accuracy despite high train accuracy).

## Question

Is the in-distribution gap, and the Transformer's out-of-distribution result, a property of the two architectures on this task, or of training on 8,000 expressions? Opus's reading: the sinusoidal Transformer fits its training set (92–96%) and reaches 7.83% on held-out test expressions, so its OOD result "says little about length or structure, because there was almost no in-distribution competence to transfer".

## What the literature says about this design

- More data fixes in-distribution recombination and not systematic or length shifts. In SCAN, the random split goes from about 5% correct with 1% of commands (about 210 examples) to about 93% with 4% (Lake and Baroni 2018, Experiment 1), while the length split stays low at a fixed 16,990 training commands (best model 20.8%). Naive finetuning shows length generalization deficiencies "independent of model scale" (Anil et al. 2022).
- Arithmetic in small Transformers has data thresholds. For 3-digit addition, Lee et al. (2023) find "a distinct phase transition ... around 2500 train samples" in reverse format, while plain format "plateaus at slightly over 85% even with 10,000 samples"; models "struggle significantly" beyond trained digit lengths. A single 8k point cannot show which side of a threshold either model sits on.
- Smaller datasets need more optimization to generalize (Power et al. 2022), and early stopping on an IID validation set can hide generalization differences (Csordás et al. 2021). So the stopping rule has to be the same at every size and stated.
- Length generalization in Transformers is fragile across "random weight initialization and training data order" (Zhou et al. 2024), so each size needs the same three seeds as the main runs.
- Learning curves are read on a log scale of training-set size, with sizes stepped geometrically (Hestness et al. 2017).

## Generator capacity, a hard limit on the top size

Study 1 training is three equal buckets (2,666 / 2,667 / 2,667). The two-operation bucket has the smallest space: three operands from 1 to 20, two operators from four, and two nestings, so at most 20^3 x 16 x 2 = 256,000 raw expressions before the magnitude cap and the exact-division filter remove some (division survives only with a divisor of +1 or -1, 3.9% of operator instances). At equal thirds, 800k needs 266,667 unique two-operation expressions, more than the raw space, so Opus's 800k cannot be built without duplicates or a changed bucket mix. Either would change the training distribution, which the curve must hold fixed.
Precondition, step 0 of the run packet: count the unique two-operation expressions the generator can emit after its filters, minus the 666 already in validation and test. The top size is kept only if that count is at least 1.5 times what the size needs (83,333 at 250k), so that sampling does not exhaust the space.

## Design

- **Sizes.** 8k, 25k, 80k, 250k (half-decade steps, about 3.16x each; the top size is 31 times the original). 250k sits inside Opus's "10 to 100 times". If step 0 fails at 250k, the top size drops to the largest half-decade size that passes, and every rule below reads "top size" as that size; the abstract then names it.
- **Data.** Same generator, version and filters; equal thirds over the same three buckets; nested sets, so each size contains the smaller ones and 8k is the existing training file unchanged. Every new expression is checked against the existing validation, test and four OOD files (dedup set as in make_test_splits.py). Validation, test and OOD files stay exactly as they are, with their checksums.
- **Models.** LSTM and sinusoidal Transformer, Study 1 only, configurations as in Setup: same optimizer, warmup, peak rates (1e-3 LSTM, 3e-4 Transformer), cosine decay to 1e-5, batch 64, at most 200 epochs, patience 50 epochs, checkpoint at best validation accuracy. Only the training file changes. Step 0 confirms how the cosine horizon is defined in the code (per epoch count or per step) and the same definition is used at every size.
- **Seeds.** 0, 1, 2 at every size and model. No seed is dropped. A crashed run is rerun once on the same seed; a second crash is reported as missing.
- **Recipe check at the top size (before the grid).** Seed 0 only, both models, at the top size: the fixed rate (Transformer 3e-4, LSTM 1e-3) and one other rate (Transformer 1e-4, LSTM 3e-4), so four runs, two of which are grid runs. The other Transformer rate is 1e-4 because 1e-3 failed to fit at 8k (tuning cells E1b, E2b). Rule, fixed now: the recipe for a model changes to the other rate at every size if either (a) the fixed-rate run fails the fit rule (maximum training accuracy below 80%) while the other-rate run passes, or (b) the paired bootstrap 95% percentile interval on the difference in validation exact-match accuracy (other rate minus fixed rate), computed on the same 1,000 validation examples with 10,000 resamples and seed 20260809, lies entirely above zero. Otherwise the fixed recipe stands. What (b) measures: an interval on the difference for this one seed's validation sample. An interval above zero is evidence that the fixed rate is not near-optimal at the top size. An interval that includes zero does not show that the fixed rate is fine there; the paper says only that the check found no evidence against it. The check is one seed, so it carries no claim across seeds. Whatever the outcome, both runs are reported, and the check's result is written into this file before any other grid run starts.
- **The 8k point.** Retrained in the curve's environment at three seeds per model (six short runs), so all four sizes share hardware and library versions. The paper's existing checkpoints stay the main results; the 8k retrain is compared with them as a hardware control, as the sinusoidal retrain already was. If the recipe check switches a model's rate, every size of the curve for that model, the 8k point included, is trained at the other rate. That 8k point is then not a hardware control for the paper's 8k checkpoints (Transformer 3e-4, LSTM 1e-3), and no comparison between them is read as a replication. Every table and figure of the curve states the rate each model was trained at, and the paper's 8k checkpoints, if shown beside the curve, are labelled as a separate run at the original rate.
- **Measured.** Per run: training accuracy at the checkpoint and its maximum (fit, read with the existing 80% rule), validation, ID test (same 1,000), and the four OOD buckets (same 1,000 each), free-running greedy, exact match, per-example vectors saved. Nothing else (no probes, no ablations).
- **Baseline.** The constant-answer baseline is the most common answer in each size's own training set, recomputed per size, with its per-example vector on every evaluation file. If it differs from the 8k answer, both are reported.
- **Tests.**
  - ID gap per size and seed: LSTM minus Transformer, exact McNemar and paired bootstrap 95% interval (10,000 resamples, seed 12345, as Table 2, id-per-seed). "Established at size s" means all three seeds give p < 0.05 with the interval above zero.
  - Gap change: delta(s) = mean gap at 8k minus mean gap at s, on seed-averaged per-item correctness, item bootstrap 95% interval (seed 20260809), labelled conditional on these three seeds.
  - Baseline verdicts per size, model and seed: PR-A6 rule (Holm over the four operation counts, exact McNemar sets the verdict, interval descriptive, seed 20260809).

## Decision rule (fixed before any run)

Definitions. G(s) is the seed-mean ID gap in points at size s; d is the range of the three per-seed gaps at 8k in Table 2 (id-per-seed), read from the table before any run and written here at lock: per-seed gaps 25.7, 27.8, 26.7 points, so d = 2.1 points. "Narrowed at s" means delta(s) has its interval above zero and delta(s) > d.

The ID branch is read at the top size, with every size reported.

| Branch | Condition | Abstract sentence becomes |
|---|---|---|
| ID-flat | Gap established at all four sizes, and not narrowed at the top size | Keeps "in distribution the LSTM outperforms the sinusoidal Transformer on held-out test expressions by 26.7 points" and adds "and by G points with 31 times the training data", with the curve in Results as support. Negative Results framing unchanged. |
| ID-narrows | Gap established at all four sizes, narrowed at the top size | "With 8,000 training expressions the LSTM outperforms the sinusoidal Transformer by 26.7 points; the gap narrows to G points at 250,000 but holds on every seed." Every headline number carries "at this scale" (8,000 expressions). The Negative Results framing is rewritten around scale: the negative result is limited transfer at small data, and the curve is the evidence for how far data moves it. |
| ID-closes | Gap established at 8k but not at the top size | The paper is reframed as a small-data comparison, Opus's own fallback: title and abstract say the result holds with small training sets; the abstract names S*, the largest size at which the gap is established, and says it is not established at the top size. |
| ID-reverses | Transformer ahead, p < 0.05 with interval below zero, on all three seeds at some size | The abstract states the crossover and the size where it occurs, and the main claim is inverted from that size on. |

The OOD branch is read at every size, independently of the ID branch.

| Branch | Condition | Abstract sentence becomes |
|---|---|---|
| OOD-holds | Transformer not above baseline on all three seeds at any OOD bucket at any size (PR-A6) | OOD sentence keeps its form and adds "at every training size tested, up to 250,000". |
| OOD-moves | Transformer above baseline on all three seeds at some bucket and size | OOD sentence is scoped "with 8,000 training expressions" and names the smallest size and the operation counts at which the Transformer clears the baseline. Mixed seeds ("k of 3") go in Results and do not change the abstract. |
| LSTM change | The LSTM's last operation count above baseline on all three seeds differs at the top size from 8k | The LSTM clause states both, at 8k and at the top size. |

Matched competence, the direct answer to Opus F1. Let s_T be the smallest size at which the Transformer's seed-mean ID test accuracy is at least 34.57%, the LSTM's at 8k.
- If s_T exists and OOD-holds at s_T: add one sentence to the abstract and Discussion, "even at in-distribution accuracy matching the LSTM's at 8,000 expressions, the Transformer stays at or below the constant-answer baseline out of distribution". This is the strongest result the curve can give.
- If s_T exists and OOD-moves at s_T: the Transformer's OOD null is attributed to low ID competence at 8k, said in the abstract.
- If no size reaches it: Discussion states that the Transformer's ID accuracy stays below the LSTM's 8k level at every size, so its OOD result may still reflect low in-distribution competence, as Opus argues. The abstract carries no claim on this.

What a flat curve means. "Flat" covers two different results and the paper must say which. (a) The gap holds and the Transformer's ID accuracy rises: the gap is not a small-data artefact in this range. (b) The Transformer's ID accuracy barely moves with 31 times the data while its training accuracy stays high: the failure is not relieved by data in this range, which points at the architecture or its optimization rather than at sample count, and Discussion says so with the fit numbers. If training accuracy falls below the 80% fit rule at larger sizes, the run is underfit rather than overfit, and the Results sentence says that instead.

## Compute estimate and GPU

- Optimizer steps at the 200-epoch cap, per model and seed: 8k 25,000; 25k 78,000; 80k 250,000; 250k 781,000; total about 1.13M. Times two models and three seeds: about 6.8M steps at most. Early stopping will cut this, by an unknown amount.
- Time: no wall-clock was recorded for the main runs (Appendix repro). Step 0 times 1,000 steps of each model on the rented GPU. At an assumed 50 steps per second including per-epoch validation, 6.8M steps is about 38 GPU-hours; the six 250k runs are about 4.3 hours each and dominate. If per-epoch training accuracy is computed over the full training set, its cost grows with size and step 0 must time it too.
- Cost: at the Nov 28 tracker price for a RunPod community RTX A6000 ($0.33/h) to Vast.ai's median then ($0.48/h), about $13–$18 at the cap. Prices are compared again between RunPod and Vast.ai on the day, and the cheapest suitable GPU is taken. Two to four pods in parallel bring wall time to roughly 10–20 hours.
- Schedule: abstract Jan 14, paper Jan 22. The runs need to finish with time for the one text reopen, so step 0 should run as soon as this file locks.

## Sources

- Lake, B. M. and Baroni, M. (2018). Generalization without systematicity. ICML (PMLR 80). Read Dec 28: Experiment 1 random split about 5% at 1% of commands, 54% at 2%, 93% at 4%; Experiment 2 length split fixed at 16,990 training commands, best 20.8%.
- Lee, N., Sreenivasan, K., Lee, J. D., Lee, K. and Papailiopoulos, D. (2023). Teaching arithmetic to small transformers. ICLR 2024 (arXiv 2307.03381). Read Dec 28: reverse-format phase transition around 2,500 samples; plain format plateaus slightly over 85% at 10,000; poor beyond trained digit lengths.
- Anil, C. et al. (2022). Exploring length generalization in large language models. NeurIPS (arXiv 2207.04901). Read Dec 28: deficiencies "independent of model scale".
- Power, A. et al. (2022). Grokking: generalization beyond overfitting on small algorithmic datasets (arXiv 2201.02177). Read Dec 28: "smaller datasets require increasing amounts of optimization for generalization".
- Csordás, R., Irie, K. and Schmidhuber, J. (2021). The devil is in the detail: simple tricks improve systematic generalization of transformers. EMNLP. Read Dec 28: early stopping among the configurations that change systematic generalization; differences "typically invisible on the IID data split".
- Zhou, Y. et al. (2024). Transformers can achieve length generalization but not robustly (arXiv 2402.09371). Read Dec 28: fragile across "random weight initialization and training data order".
- Hestness, J. et al. (2017). Deep learning scaling is predictable, empirically (arXiv 1712.00409).
- Project: main.tex Setup (models, training, buckets), Table 1 datasets, Table 2 id-per-seed, Appendix repro; FP-2; PR-A6 draft.

## Sycophancy check

**Where I disagree with the plan.** Opus's 800k is not buildable at the current bucket mix (above), so the grid tops out at 250k unless step 0 shows otherwise. And FP-2 calls a flat curve "the best outcome for the paper". Only reading (a) of flat is good for the paper. Reading (b), a Transformer that does not improve with 31 times the data, answers Opus's overfitting point but opens another question: why a 5.5M-parameter Transformer cannot learn two-to-three-operation arithmetic from 250,000 examples when Lee et al.'s small Transformers learn 3-digit addition from a few thousand. A reviewer will ask about optimization, and the tuning control covered only the 8k set.

**Strongest case against this design.** Holding the 8k recipe fixed is not neutral. The learning rates, warmup and patience were set at 8k; at 250k a 50-epoch patience is about 195,000 steps and the cosine horizon stretches 31 times. If the Transformer's poor ID accuracy is an optimization problem, a fixed recipe may hide a gap that closes under retuning, and the curve would read ID-flat for the wrong reason. The alternative is to tune per size, which is far costlier and adds a second variable.

**Other ways to attack the problem.**
- Hold optimizer steps fixed across sizes instead of epochs, so only data diversity changes, not compute. This separates "more data" from "more training", which the fixed-epoch design confounds.
- A short learning-rate check at the top size only (two rates, one seed) before the full grid, to test whether the fixed recipe is far from good at 250k.
- Add the RoPE arm at the top size: it is the arm with the smallest gap, so it is where the gap is most likely to close.
- Cut model size instead of adding data (a smaller Transformer at 8k), which also tests the overfitting reading and costs less.
- A white-box check of the overfitting reading at 8k: whether the Transformer's test failures are on expressions near-duplicate to training ones (memorization) can be read from the existing checkpoints without any training.

**What would change the answer.** If step 0 shows the two-operation space is much larger than the bound here, 800k comes back into the grid. If step 0 timing is far slower than 50 steps per second, the 250k runs may not fit before Jan 14 and the top size should drop to 80k, with the abstract saying 10 times rather than 31. If the Referee rules that a fixed recipe makes the curve uninterpretable, the design needs either fixed steps or the top-size learning-rate check, fixed in this file before any run.

## Erratum (Dec 28 2026, appended after step 0; no rule in this file is changed)

The section "Generator capacity, a hard limit on the top size" says the two-operation bucket has "two nestings" and a raw space of 20^3 x 16 x 2 = 256,000 expressions. That is wrong. The Study 1 two-operation bucket uses shape balanced in data/generate_controlled.py, which builds only ((a op b) op c), so the raw space is 128,000. Step 0 (packet C1-0, Part A, run Dec 28 2026) replayed every draw through the generator's own generate_bucket: 81,386 expressions survive its filters, 74,420 unique input strings remain, and 73,754 remain after the validation and test files. The 256,000 figure was an upper bound, so the step 0 precondition and every rule above stand as written. Under that precondition 250k fails (it needs 125,000) and 80k passes (it needs 40,000), so the top size is 80k, the curve covers 10 times the original training set, and every rule above that reads "top size" refers to 80k. The paper states the ceiling where the curve is reported: the generator's two-operation space at this shape holds 74,420 unique expressions.
