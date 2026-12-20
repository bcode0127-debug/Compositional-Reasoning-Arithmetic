# Claims

The two lines that README.md carries word for word. The paper copies them; it does not paraphrase them. `experiments/tests/test_readme.py` checks that the README still contains both.

## Headline claim

> Under all four positional encodings we tested, the Transformer stays at or below 2.7% exact match on longer expressions; at 7 operations the RoPE Transformer is significantly below always answering 0 (2.2%, post hoc test). The LSTM is above the constant answer at 4 and 5 operations and not distinguishable from it at 7.

Sources: `results_v2/transformer/study1/seed*/ood_results.json` (sinusoidal), `results_v2/pos_sweep/{learned,alibi,rope}/study1/seed*/ood_results.json`, `results_v2/constant_output_baseline.json`, `results_v2/baseline_paired_stats.json` (LSTM against the constant answer), `experiments/results/analysis_v2/rope_stats/readings.md` (Run 2).

## Abstract sentence

> Under sinusoidal, learned, ALiBi and RoPE positional encodings alike, the Transformer stays at or below 2.7% exact match in every seed on every Study 1 out-of-distribution split, and the in-distribution gap narrows most under RoPE, where LSTM minus RoPE is +14.27 points (seed-averaged 95% interval [11.97, 16.60], conditional on these three seeds), significant on 3 of 3 seeds.

Sources: `results_v2/transformer/study1/seed*/ood_results.json` (sinusoidal), `results_v2/pos_sweep/{learned,alibi,rope}/study1/seed*/ood_results.json`, `experiments/results/analysis_v2/rope_stats/readings.md` (Run 1).
