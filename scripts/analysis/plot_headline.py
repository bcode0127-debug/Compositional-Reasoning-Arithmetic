#!/usr/bin/env python3
"""Headline figure: Study 1 exact match by operation count for every positional encoding, beside the constant answer.

Reads committed result files only and writes one PNG, byte-identical on a rerun with the same libraries.
"""
import json
import statistics
from pathlib import Path

import matplotlib
import matplotlib.style
from matplotlib.figure import Figure

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_SUBDIR = Path("docs/figures")
FILENAME = "headline_accuracy.png"
SPLITS = ("test", "ops4", "ops5", "ops6", "ops7")
SEEDS = (0, 1, 2)
# name: (legend label, color, marker, horizontal offset). The colors pass a color-vision-deficiency check on white.
MODELS = {
    "LSTM": ("LSTM", "#257de0", "o", -0.14),
    "sinusoidal": ("Transformer, sinusoidal", "#f47230", "s", -0.07),
    "learned": ("Transformer, learned", "#00b894", "^", 0.0),
    "ALiBi": ("Transformer, ALiBi", "#f2a600", "D", 0.07),
    "RoPE": ("Transformer, RoPE", "#ee7fac", "v", 0.14),
}
TEXT_GREY, GRID_GREY = "#666666", "#e6e6e6"


def load(path):
    return json.loads(path.read_text())


def seed_accuracy(results, model, seed):
    """{split: exact match in %} for one trained run. LSTM and sinusoidal are the paper's runs."""
    if model in ("LSTM", "sinusoidal"):
        arch = "lstm" if model == "LSTM" else "transformer"
        test = load(results / "test_set_results.json")[f"{arch}_study1_seed{seed}"]["test_accuracy"]
        ood = load(results / arch / "study1" / f"seed{seed}" / "ood_results.json")
    else:
        run = results / "pos_sweep" / model.lower() / "study1" / f"seed{seed}"
        test = load(run / "test_results.json")["test_accuracy"]
        ood = load(run / "ood_results.json")
    return {"test": test, **{s: ood[f"study1/ood_{s}.json"] for s in SPLITS[1:]}}


def collect(root=REPO_ROOT):
    """The plotted numbers: seed mean, min and max per model and split, and the constant answer per split."""
    results = Path(root) / "results_v2"
    models = {}
    for model in MODELS:
        runs = [seed_accuracy(results, model, k) for k in SEEDS]
        models[model] = {s: {"mean": statistics.mean(r[s] for r in runs), "min": min(r[s] for r in runs),
                             "max": max(r[s] for r in runs)} for s in SPLITS}
    baseline = load(results / "constant_output_baseline.json")["study1"]["splits"]
    constant = {s: baseline["test.json" if s == "test" else f"ood_{s}.json"]["accuracy"] for s in SPLITS}
    return {"models": models, "constant": constant}


def draw(data, path):
    with matplotlib.style.context("default"):  # the same picture whatever a local matplotlibrc says
        fig = Figure(figsize=(8.0, 4.5), layout="constrained")
        ax = fig.subplots()
        x = range(len(SPLITS))
        for name, (label, color, marker, offset) in MODELS.items():
            points = [data["models"][name][s] for s in SPLITS]
            at = [i + offset for i in x]
            mean = [p["mean"] for p in points]
            spread = [[p["mean"] - p["min"] for p in points], [p["max"] - p["mean"] for p in points]]
            ax.errorbar(at, mean, yerr=spread, fmt="none", ecolor=color, elinewidth=1.2, capsize=2.5, capthick=1.2,
                        zorder=3)
            ax.plot(at, mean, color=color, marker=marker, markersize=6.5, markeredgecolor="white",
                    markeredgewidth=0.8, linewidth=1.5, label=label, zorder=3)
        ax.plot(list(x), [data["constant"][s] for s in SPLITS], color=TEXT_GREY, linewidth=1.3,
                linestyle=(0, (5, 3)), label="constant answer", zorder=2)
        ax.annotate("constant answer", (4, data["constant"]["ops7"]), xytext=(18, 0), textcoords="offset points",
                    va="center", color=TEXT_GREY, fontsize=9)
        ax.set_xticks(list(x), ["ID test\n(2-3)", "4", "5", "6", "7"])
        ax.set_xlim(-0.35, 5.15)
        ax.set_ylim(-1.2, 37)  # room for the markers that sit near zero
        ax.set_xlabel("operations in the expression")
        ax.set_ylabel("exact-match accuracy (%)")
        ax.yaxis.grid(True, color=GRID_GREY, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(loc="upper right", frameon=False, fontsize=9, title="mean of 3 seeds, bars min to max",
                  title_fontsize=9)
        fig.savefig(path, dpi=200, facecolor="white", metadata={"Software": None})


def main(out_dir=None, root=REPO_ROOT):
    root = Path(root)
    out_dir = Path(out_dir) if out_dir else root / OUT_SUBDIR
    for base in (root, REPO_ROOT):
        for protected in ("results_v2", "datasets_v2"):
            if out_dir.resolve().is_relative_to((base / protected).resolve()):
                raise ValueError(f"refusing to write under {base / protected}")
    data = collect(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    draw(data, out_dir / FILENAME)
    print(f"wrote {out_dir / FILENAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
