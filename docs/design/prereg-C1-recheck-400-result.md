# PR-C1 recipe re-check at the 400-epoch cap: result (locked Dec 29 2026)

Amends: docs/design/prereg-C1-data-size-curve.md (c5fb71b6), reopen R1 (b6192b60) and reopen R2 (1698bbbd, commit 27fb3b95), as reopen R2 section 3 asks ("the result is written into the C1 file before any other grid run"). Lands as an added file on prereg/locked-2026-12-28, added lines only. Nothing in the locked files changes.

Status: LOCKED Dec 29 2026. Gates passed: Reader check of draft 1 (ts 1798559879.804239, no changes); Referee OK of draft 1 with the grid-cells line added in section 2 (ts 1798559894.138299); Zay's approval (Dec 29, 11:02 AM ET, with the fixed-steps clause in section 2). The Referee's ruling on the cap flag (section 3) is ts 1798558560.934099; the Reader's number check is ts 1798558580.223009.

## 1. Runs

C1-T3 (packet af7dad00) trained both runs on the Vast RTX 5070 Ti; C1-T4 (packet cff5fd89) scored them. Seed 0, 80k, Transformer, 400-epoch cap and cosine horizon (logs: "Epochs: 400", total_steps=500000), patience 50. Free-running greedy exact match, checkpoint at best teacher-forced validation. Epochs count from 1.

| Run | Rate | Stop epoch | Best epoch | Stopped on | Train max | Val | Test | ops4 | ops5 | ops6 | ops7 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R2' | 3e-4 | 400 | 362 | cap | 99.999 | 83.80 | 83.30 | 1.40 | 0.50 | 0.80 | 0.50 |
| R4' | 1e-4 | 385 | 335 | patience | 99.999 | 88.60 | 86.60 | 3.50 | 0.40 | 0.40 | 0.30 |

Superseded 200-epoch validation (section 1 of reopen R2): R2 50.00, R4 65.40. Self-test 79 and 6 of 1,000, 0 differing elements; T1 to T4 PASS; no stop hit.

## 2. Rule, applied once

- (a) Fit: both runs fit (train max 99.999 each), so (a) does not fire.
- (b) Paired bootstrap on validation, R4' minus R2', 1,000 examples, 10,000 resamples, seed 20260809, repo paired_bootstrap: +4.80 points, 95% interval [3.00, 6.60], entirely above zero, so (b) fires.
- Outcome: the Transformer trains at 1e-4 with a 400-epoch cap at every size.
- Grid cells already covered: R1 (LSTM 1e-3, 80k, seed 0, 200 cap, C1-T2) and R4' (Transformer 1e-4, 80k, seed 0, 400 cap) are the 80k seed-0 cells for the two models, so the 18-run grid (3 sizes x 2 models x 3 seeds) has 16 runs left: 6 at 8k, 6 at 25k and 4 at 80k (seeds 1 and 2 for both models). The six fixed-steps arm runs (reopen R1) are not part of the 18 and are not counted in the 16.

## 3. Cap flag (reopen R2 section 2) and ruling

R2' best epoch 362 is within 50 of 400 with no patience stop, so the flag fired; R4' (best 335, 65 before the cap, stopped on patience) did not. Referee ruling (i): accept the outcome, report the flag, do not run R2' further, because a longer R2' would be a second look at the rule under a different horizon, and the chosen arm converged. Reporting line, wherever the recipe result is recorded: the 3e-4 run was still improving at the 400 cap, with the learning rate at its 1e-5 floor in the last epochs, and this is why the comparison was made at the 400 horizon the rule was fixed at.

## 4. Scoring deviation

score_c1.py (5b35a146) has C1-T2's run list and output paths fixed, so it was left unchanged and a driver, out400/c1t4.py (sha 440e8461), imports it and repoints the paths. The self-test through the driver matching 79 and 6 of 1,000 with 0 differing elements is the check that scoring did not change. Mac copy out400/summary.json sha cf96b229.

## 5. Not a result

At 80k seed 0 the 1e-4 Transformer's test (86.6) is above the LSTM's (79.9, C1-T2 R1, 200 cap), the reverse of the 8k gap; out of distribution it stays near the 1.2% baseline at four operations (3.5%). One seed, and the two models ran at different caps (400 and 200), so this is a number for the record only. The three-seed grid decides whether the in-distribution gap reverses at 80k.
