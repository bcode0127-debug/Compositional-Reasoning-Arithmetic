# PR-C1 reopen R4 (locked Dec 31 2026): the LSTM goes back to the 200-epoch cap at every size; the 400-epoch LSTM re-check on record

Amends: docs/design/prereg-C1-data-size-curve.md (c5fb71b6), reopen R1 (b6192b60), reopen R2 (1698bbbd), the recheck-400 result (517cff7d) and reopen R3 (b2ebce51, commit f213257e). Lands as an addendum commit on prereg/locked-2026-12-28, added lines only, before any further C1 run. Nothing else changes.

Status: locked Dec 31 2026, before any further run it governs. Prompted by the 400-epoch LSTM re-check (C1-T9 scoring, Dec 30), which scored lower than the 200-epoch recipe on the same seed at both rates.

## 1. The 400-epoch LSTM re-check, recorded

Reopen R3 section 4 ran at 80k, seed 0, LSTM, 400-epoch cap and horizon, patience 50 (C1-T8 launch, C1-T9 scoring; free-running exact match, epochs counted from 1):

| Run | Rate | Stop | Best | Train max | Val | Test | ops4 | ops5 | ops6 | ops7 |
|---|---|---|---|---|---|---|---|---|---|---|
| R1'' | 1e-3 | 101 (patience) | 51 | 97.878 | 71.10 | 71.10 | 31.70 | 11.70 | 2.70 | 2.30 |
| R3'' | 3e-4 | 134 (patience) | 84 | 98.134 | 79.90 | 78.70 | 33.20 | 13.10 | 2.40 | 2.70 |

Rule as locked: (a) no, both fit; (b) R3'' minus R1'' on validation +8.80 points, 95% interval [6.30, 11.30], so the rule as locked selects 3e-4 at 400. Neither run is cap-flagged.

Against the same seed at the 200-epoch recipe (C1-T2): R1 at 1e-3 val 82.40 (best 127), R3 at 3e-4 val 84.30 (best 174). Both rates score lower at 400.

## 2. Why the 400 recipe is dropped

The cap is also the cosine horizon (utils/trainer.py:149, total_steps = epochs x 1,250 at 80k, warmup 400). At the 400 horizon the learning rate is 0.961 of peak at epoch 51 and 0.853 at 101 (R1''), 0.899 at 84 and 0.757 at 134 (R3''). At the 200 horizon the best epochs sit at 0.302 (R1, 127) and 0.073 (R3, 174). Under the 400 horizon both runs stop on patience while the rate is still 75 to 85% of peak, so the drop is a schedule effect. Reopen R3 raised the cap because 80k LSTM seeds 1 and 2 reached the 200 cap (best 184 and 159); seed 0 never did (best 127), and at 400 it does worse. The cap was not the binding constraint for seed 0.

## 3. The LSTM recipe

- LSTM: 1e-3, at most 200 epochs (cosine horizon 200), patience 50, at every size (8k, 25k, 80k). This is the recipe before reopen R3, chosen by the 200-epoch recipe check (C1-T2: R3 minus R1 +1.90 [-0.20, 4.00], fixed rate stands).
- Reopen R3 sections 3 and 4 (the 400 cap and its re-check outcome) and the LSTM part of section 5 are superseded. R3 sections 1, 2 and 8 stand.
- The Transformer is unchanged: 1e-4, 400-epoch cap and horizon, patience 50, at every size (reopen R2, recheck-400 result).

## 4. Cells

- The nine LSTM cells scored in C1-T6 (8k, 25k, 80k, seeds 0 to 2; the 80k seed-0 cell is R1) are the LSTM grid cells. No LSTM grid run is repeated.
- R1'' and R3'' are reported as the 400-epoch re-check and are not grid cells.
- The 80k LSTM seed 1 and seed 2 cap flags (best 184 and 159 of 200, no patience stop) are reported beside the curve as a limitation, with the sentence that raising the horizon to 400 was tried at seed 0 and lowered validation at both rates (section 1).
- The 80k Transformer seed 2 flag (best 355 of 400) stays reported as reopen R3 section 2 says.

## 5. Knock-on

- Hardware control: the LSTM 8k point is again on the paper's recipe (1e-3, 200 horizon), so it is the hardware control for the paper's 8k LSTM checkpoints. The Transformer 8k point is not (400 horizon), as reopen R2 says.
- Reopen R1 (F arm): the LSTM F horizon goes back to 25,000 steps (200 x 125), and each LSTM F run stops at its matching 8k LSTM run's actual step count from C1-T6 (14125, 25000, 12250), never later than 25,000. Transformer F is unchanged (horizon 50,000; stop steps 20500, 20750, 29375).

## 6. Cost and order

No further LSTM grid runs. Remaining C1 compute: the F arm (6 runs, at most about 1 GPU-hour) after its code packet, then C1-T7 (the locked tests on all 18 grid cells). Order: commit this addendum; F-arm code packet; F runs and scoring; C1-T7.

## 7. Reporting

As reopen R2 section 6: every run's stop epoch (or step), best epoch and cap hit. Any run with its best within 50 of its cap and no patience stop is reported and reviewed before the next step; caps are not extended automatically.

## Risks and alternatives

Scope of the evidence: seed 0 never reached the 200 cap, so its drop at 400 does not show that seeds 1 and 2, which did reach it, would not have gained from a longer schedule. The limitation sentence must say the 400 test was run on seed 0 only.
Strongest case against: the 80k LSTM cells for seeds 1 and 2 may be under-trained at 200, which would make the 80k gap more negative than it is. A 400 horizon with patience near 200 (the 400 cosine reaches 0.30 of peak at about epoch 255) is untested and could show that.
Other ways: rerun only the two flagged cells at a longer schedule (mixes schedules across cells, which reopen R3 rejected); a patience-200 re-check at 400 (a third recipe, about 2 to 3 GPU-hours, days before the Jan 14 abstract); report the 80k LSTM value as a lower bound.
What would change it: a 400-horizon run with longer patience that beats the 200 recipe on the same seed.
