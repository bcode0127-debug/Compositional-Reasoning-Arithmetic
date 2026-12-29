# PR-C1 reopen R2 (locked Dec 29 2026): 400-epoch cap for the 1e-4 Transformer and a recipe re-check at that cap

Amends: docs/design/prereg-C1-data-size-curve.md (the locked C1 file, erratum version c5fb71b6) and the locked reopen R1 (fixed-steps arm). Lands as an addendum commit on prereg/locked-2026-12-28, added lines only, before any grid run. Nothing else in PR-C1 or reopen R1 changes.

Status: LOCKED Dec 29 2026. Gates passed: Claude sycophancy check (end of this file), Reader check (ts 1798527887.646419), Referee OK (ts 1798527903.802379), Zay's approval (Dec 29, 2:05 AM ET). Reopens PR-C1 on the Referee's ruling of Dec 28, 9:28 PM ET (ts 1798511300.182469), option (ii).

## 1. Recipe check at the 200-epoch cap: result (recorded, superseded by section 3)

Seed 0, 80k, free-running greedy exact match, checkpoint at best teacher-forced validation (C1-T2, packet sha 878d2c59; Reader-checked ts 1798511297.114939).
- LSTM: R1 1e-3 best epoch 127, stopped on patience at 177; R3 3e-4 best 174 of 200. Train max 100.00 and 99.995, both fit. Validation R3 minus R1 +1.90 points, 95% interval [-0.20, 4.00]. The fixed recipe stands.
- Transformer: R2 3e-4 best 164 of 200; R4 1e-4 best 198 of 200. Train max 91.53 and 96.82, both fit. Validation R4 minus R2 +15.40 points, interval [12.60, 18.30], above zero, so (b) fired.
- Both Transformer runs were cut by the 200-epoch cap (R4 still climbing; R2's best 36 epochs before the cap, so patience 50 never ended it). The Referee ruled that a run still improving at the cap cannot support the curve.

## 2. The new cap

- Transformer: at most 400 epochs at every size, patience 50 epochs unchanged. The cap is also the cosine horizon (total_steps = num_epochs x steps_per_epoch, utils/trainer.py:149), so the schedule doubles: this is a change of recipe, not only of the stopping point.
- Why 400 at every size: R4 at 80k peaked at epoch 198 of 200, and at 8k the tuning control's E1a cells (sinusoidal Transformer, 1e-4, weight decay 0) hit the cap on all three seeds (selected epochs 157, 193, 174 of 200; epoch_cap true; experiments/results/analysis_v2/tuning_control/readings.json). The number is a judgment, not a measurement.
- LSTM: unchanged at 200 epochs. R1 stopped on patience at epoch 177, so its locked recipe holds and its rate was not switched.
- If any Transformer run is still improving at 400 (best epoch within 50 of the cap with no patience stop), the report says so and it goes back to the Referee; the cap is not extended automatically.

## 3. Recipe re-check at the 400-epoch cap (before any grid run)

- Runs: seed 0, 80k, Transformer only. R2' at 3e-4 and R4' at 1e-4, both at the 400-epoch cap and horizon. R4' is also the 80k seed-0 grid cell if 1e-4 is kept.
- Rule: the locked rule unchanged, run once: (a) fit rule, (b) paired bootstrap 95% percentile interval on validation, other minus fixed, same 1,000 examples, 10,000 resamples, seed 20260809, using the repo's paired_bootstrap.
- If it fires: the Transformer is trained at 1e-4 and 400 epochs at every size.
- If it does not fire: the Transformer is trained at 3e-4 and 400 epochs at every size.
- Either way, the Transformer's curve 8k point runs a 400-epoch horizon, while the paper's 8k Transformer checkpoints ran 200 (and two of three hit that cap, at epochs 200 and 200). So in neither branch is the Transformer's 8k point a hardware control for the paper's checkpoints; it is labelled as a separate run, as point 4 of the locked file says for a switched rate. Where the locked file says the paper's 8k checkpoints, if shown beside the curve, are "labelled as a separate run at the original rate", for the Transformer this now reads "at the original recipe (rate and 200-epoch horizon)". The LSTM 8k point stays a hardware control: the paper's LSTM 8k runs stopped on patience at 94, 97 and 102 epochs, and its cap and rate are unchanged.
- Both runs are reported whatever the outcome, and the result is written into the C1 file before any other grid run.

## 4. Knock-on to reopen R1 (fixed-steps arm)

- Transformer F runs: the horizon is 400 x 125 = 50,000 steps (the 8k Transformer horizon at the new cap), and each F run stops at its matching 8k run's actual step count, never later than 50,000.
- LSTM F runs: unchanged, horizon 25,000, never later than 25,000.

## 5. Cost

Per-epoch times from Part B on the RTX 5070 Ti: 8k 2.63 s, 25k 8.05 s, 80k 25.54 s (R4's 85 minutes for 200 epochs at 80k matches). At the cap, per Transformer seed: 0.29 + 0.89 + 2.84 = 4.02 GPU-hours; nine grid runs about 12.1 h (R4' is one of them). Re-check adds R2' only, about 2.8 h. LSTM grid about 2.2 h. F about 1.0 h (three Transformer F runs at most 50,000 steps, 40 epochs x 25.54 s = 0.28 h each; three LSTM F runs about 0.15 h in all). Total about 18.1 to 18.3 GPU-hours at the cap, about $3.2 at $0.173/h, inside the $40 bound; early stopping lowers it. Wall time on one pod is under a day against the Jan 8 finish.

## 6. Reporting

For every run in the re-check, the grid and the F arm, the report gives the stop epoch (or step for F), the best epoch, and whether the run hit its cap, so a reader can see that the two models trained under different schedules and check that each converged.

## Sycophancy check

Where I disagree: Zay's no-fire branch had the 8k point at 3e-4 becoming a hardware control again. It does not, because the horizon is 400 against the paper's 200; section 3 says so.
Strongest case against: raising the cap only for the Transformer gives the two models different schedules (400 against 200) on top of different rates, so the gap at each size compares recipes as well as architectures. The defence is that each model is trained to convergence under its own recipe, and the LSTM stops on patience well before 200; the report should give every run's stop epoch so a reader can check that.
Other ways: raise patience instead of the cap (keeps the horizon, but R4 was still climbing while the learning rate was near its floor, so patience alone does not help); a per-size cap from a pilot (more runs and a second variable); fixed steps everywhere (already the F arm).
What would change it: if R4' or R2' is still improving at 400, or if the re-check flips the rate, the Referee sees it before the grid.
