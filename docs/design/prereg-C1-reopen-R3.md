# PR-C1 reopen R3 (locked Dec 30 2026): 400-epoch cap for the LSTM at every size, an LSTM recipe re-check at that cap, and the C1-T6 decisions on record

Amends: docs/design/prereg-C1-data-size-curve.md (c5fb71b6), reopen R1 (b6192b60), reopen R2 (1698bbbd) and the recheck-400 result (517cff7d). Lands as an addendum commit on prereg/locked-2026-12-28, added lines only, before any new run. Nothing else changes.

Status: locked Dec 30 2026, before any run it governs. Prompted by the C1-T6 scoring report (Dec 30), which flagged three cells at their epoch caps.

## 1. C1-T6 decisions recorded

- S2 was hit on its literal wording (logs/grid/STOP.txt, the C1-T5 check B file, already accepted as a cost overrun on Dec 29). All 15 queue-b runs exited 0, check C passed, no missing-run file. S2 is read as clear; the hit stays on the record.
- 8k LSTM seed 1 (best 150, ran 200, log "Early stopping triggered after 200 epochs"): a patience stop, since 150 + 50 = 200. Flag no.
- Cap flags (best within 50 of the cap, no patience stop): 80k LSTM seed 1 (184 of 200), 80k LSTM seed 2 (159 of 200), 80k Transformer seed 2 (355 of 400). All three are reported.

## 2. Transformer 80k seed 2: reported, not extended

It already ran the 400-epoch horizon (best 355, stopped at the cap 400, 45 epochs without gain, 5 short of a patience stop). A longer run would give one cell a horizon no other Transformer cell has, which breaks the one-schedule-per-model rule of reopen R2 section 2. The flag is reported and the cell stands. A longer run for this cell was considered and rejected for that reason.

## 3. The new LSTM cap

- LSTM: at most 400 epochs at every size (8k, 25k, 80k), patience 50 unchanged. The cap is the cosine horizon (utils/trainer.py:149), so this is a new recipe at every size, as it was for the Transformer.
- Why every size and not 80k only: raising it at 80k only would change the LSTM's schedule at the same point where data size changes, mixing a size effect with a schedule effect for one model. With 400 at every size, each model has one schedule across the three sizes, and both models share the same cap.
- Evidence the 200 cap binds for the LSTM: at 80k, seeds 1 and 2 reached it (best 184 and 159); in the 200-epoch recipe check, R3 (3e-4) had its best at 174 of 200. At 8k and 25k the LSTM stopped on patience (stop epochs 98 to 200; 8k seed 1 stopped at 200, the cap epoch, by patience), so there the cap did not cause any stop, but the horizon still sets the learning-rate decay, so those runs are not reusable under the new recipe.
- All nine LSTM cells scored in C1-T6 (R1 included) are superseded and reported as such; none is reused.

## 4. LSTM recipe re-check at 400 (before any other LSTM run)

- Runs: seed 0, 80k, LSTM only. R1'' at 1e-3 and R3'' at 3e-4, both at the 400-epoch cap and horizon. Whichever rate the rule keeps is the 80k seed-0 grid cell.
- Rule: the locked rule unchanged, run once, fixed = 1e-3, other = 3e-4: (a) fit rule, (b) paired bootstrap 95% percentile interval on validation, other minus fixed, same 1,000 examples, 10,000 resamples, seed 20260809, the repo's paired_bootstrap.
- If it fires, the LSTM is trained at 3e-4 and 400 epochs at every size; if not, at 1e-3 and 400 epochs.
- Both runs are reported whatever the outcome, and the result is written into the C1 file before any other LSTM grid run.

## 5. Knock-on

- Hardware control: with the LSTM at 400, its curve 8k point no longer matches the paper's 8k LSTM checkpoints (200 horizon, patience stops at 94, 97, 102). Neither model's 8k point is a hardware control now. The paper's 8k checkpoints stay the main results; if shown beside the curve they are labelled "a separate run at the original recipe (rate and 200-epoch horizon)" for both models.
- Reopen R1 (F arm): LSTM F horizon moves from 25,000 to 50,000 steps (400 x 125), and each LSTM F run stops at its matching new 8k LSTM run's actual step count, never later than 50,000. The 8k LSTM stop steps from C1-T6 (14125, 25000, 12250) are superseded. Transformer F is unchanged (horizon 50,000; stop steps 20500, 20750, 29375 from C1-T6).

## 6. Cost

Measured per-epoch LSTM times on the RTX 5070 Ti from C1-T5/T5b wall times: 8k about 1.16 s, 25k about 3.0 s, 80k about 9.2 s. At the 400 cap: 8k 0.13 h per run, 25k 0.33 h, 80k 1.02 h. Grid nine runs (R1'' or R3'' is one of them) about 4.4 h; re-check adds one run, about 1.0 h; LSTM F three runs at most 40 epochs at 80k, about 0.3 h. Total about 5.7 GPU-hours at the cap, about $1.0 at $0.173/h, inside the $40 bound and the Jan 8 finish; early stopping lowers it. The pod's offer ends Jan 5, 7:52 PM ET.

## 7. Order

Re-check (R1'', R3'') and its scoring and C1 file write; then the eight other LSTM grid runs; then rescoring of all LSTM cells with the C1-T6 driver; then the F arm (code change first, as decided Dec 28); then C1-T7.

## 8. Reporting

As reopen R2 section 6: every run's stop epoch (or step), best epoch and cap hit. Any LSTM run with its best within 50 of 400 and no patience stop is reported and reviewed before the next step; the cap is not extended automatically.

## Risks and alternatives

Cost note: one of the two re-check runs is also the 80k seed-0 grid cell, so it is counted once in section 6.
Strongest case against: at 8k and 25k the 200 cap never caused an LSTM stop (patience stops at 98 to 200), so rerunning six cells that stopped cleanly on patience spends compute to fix a problem those cells did not have, and the LSTM 8k hardware control (the one direct link from the curve to the paper's checkpoints) is lost. The defence is that the horizon sets the learning-rate decay at every size, so 200 at 8k and 400 at 80k are different recipes, and a curve that changes recipe with size cannot separate size from schedule.
Other ways: raise the LSTM cap at 80k only and state the mixed schedule (cheaper by about 1.5 h but mixes schedule with size); keep 200 and report the flags as a limitation (rejected because an under-trained LSTM would make the 80k gap more negative than it is); raise patience only (no help, the learning rate sits at its 1e-5 floor by the cap).
What would change it: if R1'' or R3'' is still improving at 400, or if the re-check flips the rate, it is reviewed before the grid.
