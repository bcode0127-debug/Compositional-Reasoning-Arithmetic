# PR-C1 reopen R1 (locked, Dec 28 2026): fixed-steps arm at 80k and four paper sentences

Amends: docs/design/prereg-C1-data-size-curve.md (sha256 starting c5fb71b6, the erratum version at commit b917cae4). It adds the fixed-steps arm at 80k and four paper sentences; the sizes (8k, 25k, 80k, set by the erratum) and every other rule in that file are unchanged. A reader of the C1 file should read this file with it.

Status: LOCKED Dec 28 2026, 4:33 PM ET (Zay approved after Referee OK). Was draft 3: draft 2 (Referee OK 4:31 PM, ts 1798493502.637889) plus the Referee's added sentence and the Reader's B caveat (ts 1798493521.295269). Draft 2: Changes from draft 1 on the Reader's check of 4:29 PM (ts 1798493388.185049): learning rates corrected to the locked peak rates; F stops at the matching 8k run's actual step count, not a flat 25,000. Reopens the locked PR-C1 (prereg-C1-locked.md, sha e011e6da before the erratum, c5fb71b6 after) on the Referee's ruling of Dec 28, 4:24 PM ET (ts 1798493091.469249). Nothing else in PR-C1 changes. Lands as an addendum commit on prereg/locked-2026-12-28, added lines only, before any curve run.

Why: the locked arm sets the cosine horizon at 200 epochs x steps per epoch (utils/trainer.py:148-149), so 80k gets 250,000 steps against 8k's 25,000. Tsarkov et al. (AAAI 2021) hold training steps fixed across sizes and Zhou, Jiang and Bansal (EMNLP 2023) give every model the same total steps. Without a fixed-steps arm the curve cannot say whether a change comes from data or from optimization.

## 1. The fixed-steps arm

- Data: the same 80k training file the locked 80k arm uses. Same validation, test and OOD files.
- Models and seeds: LSTM and Transformer, seeds 0, 1, 2. Six runs.
- Schedule: the cosine horizon is 25,000 steps, the 8k run's horizon at the 200-epoch cap (125 steps per epoch x 200), so F follows the same learning-rate curve step for step as the 8k run. Batch 64.
- Steps: each F run stops at the step count its matching curve 8k run (same model, same seed, same rate) actually reached, early stopping included, and never later than 25,000. So F and A take the same number of steps on the same schedule, and only the data differs. The 8k runs go first, so their stop steps are known before F starts.
- Everything else is the locked recipe: peak rates 1e-3 LSTM and 3e-4 Transformer (or the other rate at every size if the recipe check switches a model, as the locked file says), warmup, optimizer, cosine decay to 1e-5. Evaluation every 1,250 steps (one 80k epoch), up to 20 evaluations, plus one at the stop step; checkpoint at the best validation accuracy.
- Early stopping: F does not early-stop on its own; it stops at A's step count. The report gives each pair's step count (A and F equal) and each B run's count. The paper's 8k histories stopped at about 12,000 steps for the LSTM (94, 97, 102 epochs) and 20,600 to 25,000 for the Transformer (165, 200, 200), so F runs are short.
- Order: after the first 8k run's wall-time check (Referee condition of 4:21 PM), alongside the rest of the grid.
- Cost: at most 0.6 GPU-hours on the RTX 5070 Ti from the Part B timings (steps 0.30 h, evaluation 0.28 h at the 25,000 cap), about $0.10; less with the LSTM's earlier stops.

## 2. How it is read (descriptive, per seed and seed mean, ID test accuracy and each OOD split)

Let A = locked 8k, F = fixed-steps 80k, B = locked 80k. d = 2.1 points (the locked value).
- F minus A is the effect of 10x data at the same steps and schedule. B minus F is the effect of 10x steps at fixed data.
- If |B minus F| <= d and F minus A > d: the curve's gain is data, said in Results.
- If |F minus A| <= d and B minus F > d: the gain is compute, said in Results, and the abstract does not credit data.
- Anything else: both sentences with the numbers, no attribution.
- OOD verdicts on F use the locked baseline test (PR-A6 family) unchanged.
- B can itself early-stop, so "B minus F is the effect of 10x steps" holds only where B ran to 250,000 steps; where B stopped earlier, the report gives B's step count and the sentence names the steps B actually took.

## 3. Four sentences (paper text, Results or Discussion where the curve is reported)

- Range: "The curve spans one decade, 8,000 to 80,000 expressions, because the two-operation bucket holds 74,420 unique expressions; a flat curve over one decade is weaker evidence than over two, and Tsarkov et al. (2021) report slow early gains on compositional splits."
- Power: "With three seeds per size, the curve can detect only changes larger than 2.1 points, the spread of the per-seed gaps at 8,000."
- Coverage: "Each larger training set contains the smaller ones, so the curve varies data size and coverage of the expression space together; Uselis et al. (2025) find coverage matters more than size in a visual setting."

- Checkpoint grid (beside the arm): "The 8,000-expression runs are evaluated every 125 steps and the fixed-steps runs every 1,250, so the fixed-steps checkpoint is chosen from about a tenth as many evaluations."

## Sources

- Tsarkov, D. et al. (2021). *-CFQ: Analyzing the scalability of machine learning on a compositional task. AAAI (arXiv 2012.08266). Reader-checked Dec 28: sizes ~10k to ~900k, model size and steps fixed, 5 replicas, warm-up with no plateau to 1M.
- Zhou, X., Jiang, Y. and Bansal, M. (2023). Data factors for better compositional generalization. EMNLP (arXiv 2311.04420). Reader-checked: same total steps across sizes, 5 runs.
- Uselis, A., Dittadi, A. and Oh, S. J. (2025). Does data scaling lead to visual compositional generalization? ICML (arXiv 2507.07102). Visual setting; cite as an analogue.

## Sycophancy check

Where I disagree: nothing in the ruling; the locked file's own check (Dec 28) already named fixed steps as the way to separate data from training, and the lock left it out.
Strongest case against: F is checked every 1,250 steps against A's every 125, so F's best checkpoint is picked from about a tenth as many points, which can bias F slightly low. Matching A's stop step also makes F depend on A's early-stopping noise; a flat 25,000 would avoid that but, as the Reader showed, would give F twice the LSTM's steps. A finer grid would change the evaluation cadence, a second variable.
Other ways: a fixed-steps arm at 25k too (three points of a fixed-compute curve); matching compute by FLOPs rather than steps (the same here, since batch and model are fixed); a fixed-steps arm with evaluation every 125 steps.
What would change it: if the Referee wants the 25k fixed-steps point or the finer evaluation grid, it goes in this file before any run.
