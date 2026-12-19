#!/usr/bin/env python3
"""RoPE stats runs. Design and decision rules: docs/design/rope-stats.md.

Run 1: LSTM minus RoPE Transformer, paired by item. Run 2: RoPE Transformer minus the constant-answer baseline,
ops4 to ops7. The controls and the reproduction and fingerprint gates go through the same functions.

Reads committed result files and the per-example vectors written by scripts/eval/eval_run_dir_splits.py. Writes only
rope_stats.json and readings.md (by default under experiments/results/analysis_v2/rope_stats/).

McNemar and the paired bootstrap are imported from per_seed_and_paired_stats.py. Standard library only.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import platform
import statistics
import subprocess
from collections import namedtuple
from fractions import Fraction
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "per_seed_and_paired_stats", Path(__file__).resolve().parent / "per_seed_and_paired_stats.py")
_pss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pss)
mcnemar_exact = _pss.mcnemar_exact
paired_bootstrap = _pss.paired_bootstrap
N_BOOT, BOOT_SEED = _pss.N_BOOT, _pss.BOOT_SEED
ALPHA = 0.05

SEEDS = (0, 1, 2)
SPLITS = ("test.json", "ood_ops4.json", "ood_ops5.json", "ood_ops6.json", "ood_ops7.json")
OOD = SPLITS[1:]
MAX_ITEM_DIFF = 3
DESIGN = "docs/design/rope-stats.md"
OUT_SUBDIR = Path("experiments/results/analysis_v2/rope_stats")
PER_EXAMPLE_SUBDIR = Path("experiments/results/analysis_v2/rope_stats/per_example")
ALL_SPLITS = "results_v2/all_splits_per_example.json"
BASELINE = "results_v2/constant_output_baseline.json"
TEST_SET = "results_v2/test_set_results.json"
COMMITTED_PAIRED = "results_v2/per_seed_and_paired_stats.json"
TUNING_READINGS = "experiments/results/analysis_v2/tuning_control/readings.json"
RUN_DIR = {"rope": "results_v2/pos_sweep/rope/study1/seed{k}", "r2": "results_v2/tuning_control/R2/study1/seed{k}"}
RETRAIN = "results_v2/pos_sweep/sinusoidal_retrain/study1/seed{k}/test_results.json"
ARM_KEY = {"rope": "primary", "r2": "replication_r2"}

Vec = namedtuple("Vec", "flags split_sha256 source")


# ---------------------------------------------------------------- statistics

def binom_upper_tail(k, n, p0):
    """Exact P(X >= k) for X ~ Binomial(n, p0), in integer arithmetic."""
    if k <= 0:
        return 1.0
    p = Fraction(p0).limit_denominator(10 ** 9)
    hit, total = p.numerator, p.denominator
    miss = total - hit
    return sum(math.comb(n, i) * hit ** i * miss ** (n - i) for i in range(k, n + 1)) / total ** n


def holm(pvalues, alpha=ALPHA):
    """Holm step-down. Returns (reject flags, adjusted p), both in input order."""
    m = len(pvalues)
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda j: pvalues[j])):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return [p < alpha for p in adjusted], adjusted


def table(a, b):
    """2x2 counts and exact McNemar for two aligned 0/1 vectors."""
    if len(a) != len(b):
        raise ValueError(f"unpaired vectors: {len(a)} and {len(b)} items")
    both = sum(1 for x, y in zip(a, b) if x and y)
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    n_discordant, p = mcnemar_exact(a_only, b_only)
    return {"both": both, "a_only": a_only, "b_only": b_only, "neither": len(a) - both - a_only - b_only,
            "n_discordant": n_discordant, "mcnemar_exact_p": p}


def check_pairing(a, b):
    if len(a.flags) != len(b.flags):
        raise ValueError(f"unpaired vectors: {a.source} has {len(a.flags)} items, {b.source} has {len(b.flags)}")
    if a.split_sha256 != b.split_sha256:
        raise ValueError(f"different splits: {a.source} ({a.split_sha256}) and {b.source} ({b.split_sha256})")
    if not set(a.flags) | set(b.flags) <= {0, 1}:
        raise ValueError(f"flags must be 0 or 1: {a.source}, {b.source}")


def compare(a, b):
    """A minus B on one split, paired by item."""
    check_pairing(a, b)
    n = len(a.flags)
    return {"n": n, "a_correct": sum(a.flags), "b_correct": sum(b.flags),
            "a_accuracy": 100.0 * sum(a.flags) / n, "b_accuracy": 100.0 * sum(b.flags) / n,
            **table(a.flags, b.flags),
            "accuracy_diff_pp": 100.0 * (sum(a.flags) - sum(b.flags)) / n,
            "bootstrap_ci95_pp": list(paired_bootstrap(a.flags, b.flags, n_boot=N_BOOT, seed=BOOT_SEED))}


def seed_averaged(a_vecs, b_vecs):
    """Item bootstrap on the per-item mean over seeds, A minus B. Resamples integer per-item counts over the seeds
    and divides afterwards, so no rounding enters before the interval."""
    for a in a_vecs:
        for b in b_vecs:
            check_pairing(a, b)
    if len(a_vecs) != len(b_vecs):
        raise ValueError("the two arms need the same number of seed vectors")
    m, n = len(a_vecs), len(a_vecs[0].flags)
    a = [sum(items) for items in zip(*(v.flags for v in a_vecs))]
    b = [sum(items) for items in zip(*(v.flags for v in b_vecs))]
    lo, hi = paired_bootstrap(a, b, n_boot=N_BOOT, seed=BOOT_SEED)
    return {"n": n, "n_seeds": m, "a_accuracy": 100.0 * sum(a) / (m * n), "b_accuracy": 100.0 * sum(b) / (m * n),
            "accuracy_diff_pp": 100.0 * (sum(a) - sum(b)) / (m * n), "bootstrap_ci95_pp": [lo / m, hi / m],
            "label": "conditional on these three seeds"}


# ---------------------------------------------------------------- decision rules

def run1_decision(seeds):
    missed = [k for k, r in seeds.items() if not (r["mcnemar_exact_p"] < ALPHA and r["bootstrap_ci95_pp"][0] > 0)]
    sentence = ("the LSTM beats RoPE in distribution" if not missed
                else f"not established on {len(missed)} of {len(seeds)} seeds")
    return {"established": not missed, "seeds_missing": missed, "sentence": sentence}


def run2_decision(ops, rejects, average_ci):
    k, (lo, hi) = sum(rejects), average_ci
    established = k == len(rejects) and lo > 0
    if established:
        sentences = [f"above baseline at ops {ops}"]
    else:
        sentences = [f"above baseline on {k} of {len(rejects)} seeds"]
        if hi > 0:
            bound = math.ceil(hi * 100 - 1e-9) / 100
            sentences.append(f"within {bound:.2f} points of the constant-answer baseline (95% upper bound)")
    return {"ops": ops, "seeds_rejecting": k, "ci_above_zero": lo > 0, "established": established,
            "sentences": sentences}


# ---------------------------------------------------------------- inputs and gates

class Inputs:
    """Reads JSON under a root and records the sha256 of every file read."""

    def __init__(self, root):
        self.root, self.sha256 = Path(root), {}

    def json(self, rel):
        data = (self.root / rel).read_bytes()
        self.sha256[str(rel)] = hashlib.sha256(data).hexdigest()
        return json.loads(data)


def split_hashes(root):
    """Study 1 split sha256 from the manifest, checked against the files."""
    manifest = {}
    for line in (root / "datasets_v2/CHECKSUMS.txt").read_text().splitlines():
        digest, path = line.split()
        if path.startswith("datasets_v2/study1/"):
            manifest[path.rsplit("/", 1)[1]] = digest
    for s in SPLITS:
        if hashlib.sha256((root / "datasets_v2/study1" / s).read_bytes()).hexdigest() != manifest[s]:
            raise SystemExit(f"STOP: datasets_v2/study1/{s} does not match datasets_v2/CHECKSUMS.txt")
    return {s: manifest[s] for s in SPLITS}


def reproduction_gate(root):
    """LSTM against paper sinusoidal on test, recomputed and compared with the committed statistics."""
    inputs = Inputs(root)
    vectors = inputs.json(TEST_SET)
    committed = inputs.json(COMMITTED_PAIRED)["example_level"]["study1"]
    seeds = {}
    for k in SEEDS:
        r = compare(Vec(vectors[f"lstm_study1_seed{k}"]["per_example_correct"], "test", TEST_SET),
                    Vec(vectors[f"transformer_study1_seed{k}"]["per_example_correct"], "test", TEST_SET))
        computed = {"n": r["n"], "both_correct": r["both"], "lstm_only": r["a_only"],
                    "transformer_only": r["b_only"], "neither": r["neither"], "n_discordant": r["n_discordant"],
                    "mcnemar_exact_p": r["mcnemar_exact_p"], "accuracy_diff_pp": r["accuracy_diff_pp"],
                    "bootstrap_ci95_pp": r["bootstrap_ci95_pp"]}
        want = committed[f"seed{k}"]
        mismatches = [f for f in computed if f != "bootstrap_ci95_pp" and computed[f] != want[f]]
        if any(abs(x - y) > 0.01 for x, y in zip(computed["bootstrap_ci95_pp"], want["bootstrap_ci95_pp"])):
            mismatches.append("bootstrap_ci95_pp")
        seeds[str(k)] = {"computed": computed, "committed": want, "mismatches": mismatches}
    return {"passed": not any(v["mismatches"] for v in seeds.values()), "seeds": seeds, "inputs_sha256": inputs.sha256}


def fingerprint_gate(root, arm):
    """CPU vectors against what the training machine recorded: test element for element, out of distribution by
    count of correct items (no per-example vector was recorded there)."""
    inputs = Inputs(root)
    readings = inputs.json(TUNING_READINGS)["max_train"]["cells"]["R2"]["runs"] if arm == "r2" else None
    seeds = {}
    for k in SEEDS:
        cpu = inputs.json(PER_EXAMPLE_SUBDIR / f"{arm}_seed{k}.json")["splits"]
        run_dir = Path(RUN_DIR[arm].format(k=k))
        test = inputs.json(run_dir / "test_results.json")
        if arm == "r2":
            recorded_ood, recorded_accuracy = readings[str(k)]["ood"], readings[str(k)]["test_accuracy"]
        else:
            recorded_ood, recorded_accuracy = inputs.json(run_dir / "ood_results.json"), test["test_accuracy"]
        now, then = cpu["test.json"]["per_example_correct"], test["per_example_correct"]
        mismatched = sum(x != y for x, y in zip(now, then)) + abs(len(now) - len(then))
        accuracy_ok = abs(100.0 * sum(now) / len(now) - recorded_accuracy) < 1e-9
        diff = {}
        for s in OOD:
            flags = cpu[s]["per_example_correct"]
            diff[s] = sum(flags) - round(recorded_ood[f"study1/{s}"] * len(flags) / 100)
        seeds[str(k)] = {"test_mismatched_items": mismatched, "test_accuracy_matches_recorded": accuracy_ok,
                         "ood_item_diff": diff,
                         "passed": mismatched == 0 and accuracy_ok
                         and all(abs(d) <= MAX_ITEM_DIFF for d in diff.values())}
    return {"passed": all(v["passed"] for v in seeds.values()), "seeds": seeds, "inputs_sha256": inputs.sha256}


def available_arms(root):
    have = [(root / PER_EXAMPLE_SUBDIR / f"r2_seed{k}.json").exists() for k in SEEDS]
    if any(have) and not all(have):
        raise SystemExit("STOP: per-example files exist for only some R2 seeds")
    return ["rope", "r2"] if all(have) else ["rope"]


# ---------------------------------------------------------------- the runs

def run1(lstm, rope, gate):
    splits = {}
    for s in SPLITS:
        seeds = {}
        for k in SEEDS:
            seeds[str(k)] = compare(lstm[k][s], rope[k][s])
            seeds[str(k)]["cpu_minus_recorded_items"] = gate["seeds"][str(k)]["ood_item_diff"].get(s, 0)
        diffs = [seeds[str(k)]["accuracy_diff_pp"] for k in SEEDS]
        splits[s] = {"seeds": seeds,
                     "per_seed_diff_pp": {"values": diffs, "mean": statistics.mean(diffs),
                                          "sd": statistics.stdev(diffs), "n_seeds": len(SEEDS)},
                     "seed_averaged": seed_averaged([lstm[k][s] for k in SEEDS], [rope[k][s] for k in SEEDS])}
    for k in SEEDS:
        rows = [splits[s]["seeds"][str(k)] for s in OOD]
        for row, reject, p in zip(rows, *holm([r["mcnemar_exact_p"] for r in rows])):
            row["mcnemar_p_holm"], row["holm_reject"] = p, reject
    pairings = []
    for i in SEEDS:
        for j in SEEDS:
            check_pairing(lstm[i]["test.json"], rope[j]["test.json"])
            pairings.append({"lstm_seed": i, "rope_seed": j,
                             **table(lstm[i]["test.json"].flags, rope[j]["test.json"].flags)})
    ps = [r["mcnemar_exact_p"] for r in pairings]
    return {"splits": splits,
            "sensitivity_test": {"pairings": pairings, "min_p": min(ps), "max_p": max(ps)},
            "decision": run1_decision({k: splits["test.json"]["seeds"][str(k)] for k in SEEDS})}


def against_constant(model, constant):
    r = compare(model, constant)
    p0 = r["b_correct"] / r["n"]
    r["binomial"] = {"k": r["a_correct"], "n": r["n"], "p0": p0, "p": binom_upper_tail(r["a_correct"], r["n"], p0)}
    return r


def run2(rope, constant, gate):
    splits = {}
    for s in OOD:
        seeds = {}
        for k in SEEDS:
            seeds[str(k)] = against_constant(rope[k][s], constant[s])
            seeds[str(k)]["cpu_minus_recorded_items"] = gate["seeds"][str(k)]["ood_item_diff"][s]
        splits[s] = {"seeds": seeds,
                     "seed_averaged": seed_averaged([rope[k][s] for k in SEEDS], [constant[s]] * len(SEEDS))}
    for k in SEEDS:
        rows = [splits[s]["seeds"][str(k)] for s in OOD]
        for row, reject, p in zip(rows, *holm([r["mcnemar_exact_p"] for r in rows])):
            row["mcnemar_p_holm"] = p
            row["reject_mcnemar_above"] = reject and row["a_correct"] > row["b_correct"]
        for row, reject, p in zip(rows, *holm([r["binomial"]["p"] for r in rows])):
            row["binomial"]["p_holm"], row["reject_binomial_above"] = p, reject
    for s in OOD:
        ops = int(s[len("ood_ops"):-len(".json")])
        splits[s]["decision"] = run2_decision(
            ops, [splits[s]["seeds"][str(k)]["reject_mcnemar_above"] for k in SEEDS],
            splits[s]["seed_averaged"]["bootstrap_ci95_pp"])
    return {"splits": splits}


def run_controls(lstm, sinusoidal, retrain, constant):
    a = {}
    for k in SEEDS:
        a[str(k)] = compare(retrain[k], sinusoidal[k]["test.json"])
        a[str(k)]["reject"] = a[str(k)]["mcnemar_exact_p"] < ALPHA
    out = {"A": {"expected": "no seed rejects", "seeds": a, "passed": not any(r["reject"] for r in a.values())}}
    for name, arm, expected in (("B", sinusoidal, "no seed rejects"), ("C", lstm, "3 of 3 seeds reject")):
        seeds = {}
        for k in SEEDS:
            r = against_constant(arm[k]["ood_ops4.json"], constant["ood_ops4.json"])
            r["reject_mcnemar_above"] = r["mcnemar_exact_p"] < ALPHA and r["a_correct"] > r["b_correct"]
            r["reject_binomial_above"] = r["binomial"]["p"] < ALPHA
            seeds[str(k)] = r
        flags = [r[f] for r in seeds.values() for f in ("reject_mcnemar_above", "reject_binomial_above")]
        out[name] = {"expected": expected, "seeds": seeds, "passed": (not any(flags)) if name == "B" else all(flags)}
    out["passed"] = all(out[n]["passed"] for n in "ABC")
    return out


# ---------------------------------------------------------------- readings

def fp(p):
    return f"{p:.3g}"


def ci(bounds):
    return f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]


ARM_TITLE = {"primary": "primary arm (sweep RoPE)", "replication_r2": "replication (tuning-control R2)"}
ARM_SOURCE = {"primary": "P", "replication_r2": "Q"}
BINOMIAL_CAVEAT = ("Reported for completeness; it treats the baseline's accuracy on this sample as fixed and therefore "
                   "understates variance, and McNemar is the pre-registered test that sets the claim.")


def decision_text(split):
    """The allowed sentences for one run-2 split, with the seed-averaged interval unless "above" is established."""
    d = split["decision"]
    sentences = list(d["sentences"])
    lo, hi = split["seed_averaged"]["bootstrap_ci95_pp"]
    # The below-baseline rule is a dated deviation in DESIGN: whole interval below 0 and every seed below.
    if hi < 0 and all(r["mcnemar_p_holm"] < ALPHA and r["a_correct"] < r["b_correct"] for r in split["seeds"].values()):
        sentences.append(f"below the constant-answer baseline (95% CI {lo:.2f} to {hi:.2f} points)")
    text = "; ".join(sentences) + "."
    if not d["established"]:
        text += (" Seed-averaged RoPE minus constant answer, 95% interval "
                 f"{ci(split['seed_averaged']['bootstrap_ci95_pp'])}.")
    return text


def binomial_count(split):
    return sum(r["reject_binomial_above"] for r in split["seeds"].values())


def readings_markdown(doc):
    prov, controls = doc["provenance"], doc["controls"]
    first = f"Pre-registration: `{DESIGN}` at commit {prov['prereg_commit']}."
    if not controls["passed"]:
        first = "controls failed. " + first
    per_example = PER_EXAMPLE_SUBDIR.as_posix()
    results = (OUT_SUBDIR / "rope_stats.json").as_posix()
    out = [first, "", "# RoPE stats runs: readings", "",
           f"Written by `scripts/analysis/rope_stats.py` at code commit {prov['code_commit']}. Differences are in "
           f"points (1 point is 10 of 1,000 items). Intervals are 95% paired item bootstraps ({N_BOOT} resamples, "
           f"seed {BOOT_SEED}). p is the exact two-sided McNemar test unless the column says binomial.", "",
           "## Sources", "",
           "The Source column names the files a row's vectors come from. Every derived number is also in "
           f"`{results}` (J).", ""]
    out += md_table(["Key", "File"], [
        ["L", f"`{ALL_SPLITS}`, `lstm_study1_seed{{k}}`"],
        ["S", f"`{ALL_SPLITS}`, `transformer_study1_seed{{k}}`"],
        ["T", f"`{RETRAIN}`"],
        ["B", f"`{BASELINE}`, `study1`"],
        ["P{k}", f"`{per_example}/rope_seed{{k}}.json`"],
        ["Q{k}", f"`{per_example}/r2_seed{{k}}.json`"],
        ["J", f"`{results}`"]])

    out += ["## Claims (primary arm only)", "",
            f"- Run 1: {doc['run1']['primary']['decision']['sentence']} (J: `run1.primary.decision`)."]
    for s in OOD:
        split = doc["run2"]["primary"]["splits"][s]
        out.append(f"- Run 2, ops {split['decision']['ops']}: {decision_text(split)} "
                   f"(J: `run2.primary.splits.{s}`)")
    out += [f"- Controls: {'all passed' if controls['passed'] else 'FAILED'} (J: `controls`).", ""]
    if "replication_r2" not in doc["run1"]:
        out += ["R2 replication: not included, since no R2 per-example files exist.", ""]

    for arm, data in doc["run1"].items():
        out += [f"## Run 1: LSTM minus RoPE, {ARM_TITLE[arm]}", ""]
        rows = []
        for s in SPLITS:
            split = data["splits"][s]
            for k in SEEDS:
                r = split["seeds"][str(k)]
                rows.append([s, k, f"{r['a_accuracy']:.1f}", f"{r['b_accuracy']:.1f}", r["both"], r["a_only"],
                             r["b_only"], r["neither"], f"{r['accuracy_diff_pp']:+.2f}", ci(r["bootstrap_ci95_pp"]),
                             fp(r["mcnemar_exact_p"]), fp(r["mcnemar_p_holm"]) if "mcnemar_p_holm" in r else "n/a",
                             f"{r['cpu_minus_recorded_items']:+d}", f"L, {ARM_SOURCE[arm]}{k}"])
            avg = split["seed_averaged"]
            items = " / ".join(f"{split['seeds'][str(k)]['cpu_minus_recorded_items']:+d}" for k in SEEDS)
            rows.append([s, "3-seed mean", f"{avg['a_accuracy']:.2f}", f"{avg['b_accuracy']:.2f}", "", "", "", "",
                         f"{avg['accuracy_diff_pp']:+.2f}", ci(avg["bootstrap_ci95_pp"]), "", "", items,
                         f"L, {ARM_SOURCE[arm]}0-2"])
        out += md_table(["Split", "Seed", "LSTM %", "RoPE %", "Both", "LSTM only", "RoPE only", "Neither", "Diff",
                         "95% CI", "p", "Holm p (ops4-7)", "RoPE CPU minus recorded (items)", "Source"], rows)
        out += ["The 3-seed mean rows are conditional on these three seeds.", "",
                "Per-seed differences, descriptive only (n = 3, no interval):", ""]
        out += md_table(["Split", "Seed 0", "Seed 1", "Seed 2", "Mean", "SD", "Source"], [
            [s] + [f"{v:+.2f}" for v in data["splits"][s]["per_seed_diff_pp"]["values"]]
            + [f"{data['splits'][s]['per_seed_diff_pp']['mean']:+.2f}",
               f"{data['splits'][s]['per_seed_diff_pp']['sd']:.2f}", f"L, {ARM_SOURCE[arm]}0-2"] for s in SPLITS])
        sens = data["sensitivity_test"]
        out += [f"All 9 LSTM-seed by RoPE-seed pairings on `test.json`: McNemar p from {fp(sens['min_p'])} to "
                f"{fp(sens['max_p'])} (L, {ARM_SOURCE[arm]}0-2; J: `run1.{arm}.sensitivity_test`).", ""]
        if arm == "primary":
            out += [f"Decision: {data['decision']['sentence']}.", ""]
        else:
            met = "met" if data["decision"]["established"] else "not met"
            out += [f"Same run-1 criteria on R2 (not a claim): {met}, "
                    f"{3 - len(data['decision']['seeds_missing'])} of 3 seeds meet them.", ""]

    for arm, data in doc["run2"].items():
        out += [f"## Run 2: RoPE minus the constant answer, {ARM_TITLE[arm]}", ""]
        rows = []
        for s in OOD:
            split = data["splits"][s]
            for k in SEEDS:
                r = split["seeds"][str(k)]
                rows.append([s, k, f"{r['a_accuracy']:.1f}", f"{r['b_accuracy']:.1f}", r["a_only"], r["b_only"],
                             f"{r['accuracy_diff_pp']:+.2f}", ci(r["bootstrap_ci95_pp"]), fp(r["mcnemar_exact_p"]),
                             fp(r["mcnemar_p_holm"]), f"{r['binomial']['k']} of {r['binomial']['n']}",
                             f"{r['binomial']['p0']:.3f}", fp(r["binomial"]["p"]), fp(r["binomial"]["p_holm"]),
                             f"{r['cpu_minus_recorded_items']:+d}", f"{ARM_SOURCE[arm]}{k}, B"])
            avg = split["seed_averaged"]
            items = " / ".join(f"{split['seeds'][str(k)]['cpu_minus_recorded_items']:+d}" for k in SEEDS)
            rows.append([s, "3-seed mean", f"{avg['a_accuracy']:.2f}", f"{avg['b_accuracy']:.1f}", "", "",
                         f"{avg['accuracy_diff_pp']:+.2f}", ci(avg["bootstrap_ci95_pp"]), "", "", "", "", "", "",
                         items, f"{ARM_SOURCE[arm]}0-2, B"])
        out += md_table(["Split", "Seed", "RoPE %", "Constant %", "RoPE only", "Constant only", "Diff", "95% CI",
                         "p", "Holm p", "Count", "p0", "Binomial p (one-sided)", "Holm binomial p",
                         "RoPE CPU minus recorded (items)", "Source"], rows)
        out += ["The 3-seed mean rows are conditional on these three seeds.", ""]
        label = "Decision" if arm == "primary" else "Same run-2 criteria on R2 (not a claim)"
        for s in OOD:
            split = data["splits"][s]
            out.append(f"- {label}, ops {split['decision']['ops']}: {decision_text(split)}")
        out += ["", "U in a \"within\" sentence is rounded up to two decimals, since it is an upper bound.", "",
                "The referee's one-sided binomial, reported beside the primary test and not part of any claim, rejects "
                "after Holm on: "
                + ", ".join(f"{binomial_count(data['splits'][s])} of 3 seeds at ops "
                            f"{data['splits'][s]['decision']['ops']}" for s in OOD) + ".",
                BINOMIAL_CAVEAT, ""]

    out += ["## Controls", "", f"### A, negative: sinusoidal retrain minus paper sinusoidal, `test.json`", ""]
    out += md_table(["Seed", "Retrain %", "Paper %", "Retrain only", "Paper only", "Diff", "95% CI", "p", "Rejects",
                     "Source"],
                    [[k, f"{r['a_accuracy']:.1f}", f"{r['b_accuracy']:.1f}", r["a_only"], r["b_only"],
                      f"{r['accuracy_diff_pp']:+.2f}", ci(r["bootstrap_ci95_pp"]), fp(r["mcnemar_exact_p"]),
                      "yes" if r["reject"] else "no", "T, S"] for k, r in controls["A"]["seeds"].items()])
    out += [f"Expected: {controls['A']['expected']}. {'Passed' if controls['A']['passed'] else 'FAILED'}.", ""]
    for name, kind, label, key in (("B", "negative", "Paper sinusoidal", "S"), ("C", "positive", "LSTM", "L")):
        out += [f"### {name}, {kind}: {label.lower() if key == 'S' else label} minus the constant answer, "
                "`ood_ops4.json`", ""]
        out += md_table(["Seed", f"{label} %", "Constant %", "Model only", "Constant only", "Diff", "95% CI", "p",
                         "Binomial p (one-sided)", "Rejects (McNemar / binomial)", "Source"],
                        [[k, f"{r['a_accuracy']:.1f}", f"{r['b_accuracy']:.1f}", r["a_only"], r["b_only"],
                          f"{r['accuracy_diff_pp']:+.2f}", ci(r["bootstrap_ci95_pp"]), fp(r["mcnemar_exact_p"]),
                          fp(r["binomial"]["p"]),
                          f"{'yes' if r['reject_mcnemar_above'] else 'no'} / "
                          f"{'yes' if r['reject_binomial_above'] else 'no'}", f"{key}, B"]
                         for k, r in controls[name]["seeds"].items()])
        out += [f"Expected: {controls[name]['expected']}. {'Passed' if controls[name]['passed'] else 'FAILED'}.", ""]

    gates = prov["gates"]
    out += ["## Gates", "",
            f"Reproduction: LSTM against paper sinusoidal on test, recomputed from `{TEST_SET}`, matches "
            f"`{COMMITTED_PAIRED}` `example_level.study1` on all 3 seeds.", "",
            "Fingerprint: CPU vectors against the training machine's record.", ""]
    out += md_table(["Arm", "Seed", "Test items differing", "CPU minus recorded, ops4 / 5 / 6 / 7 (items)",
                     "Recorded in"],
                    [[arm, k, v["test_mismatched_items"], " / ".join(f"{v['ood_item_diff'][s]:+d}" for s in OOD),
                      f"`{RUN_DIR[arm].format(k=k)}/test_results.json` and "
                      + (f"`{TUNING_READINGS}`" if arm == "r2" else
                         f"`{RUN_DIR[arm].format(k=k)}/ood_results.json`")]
                     for arm, gate in gates["fingerprint"].items() for k, v in gate["seeds"].items()])
    out += ["Out of distribution the comparison is of net counts: no per-example vector was recorded there.", ""]
    return "\n".join(out)


# ---------------------------------------------------------------- main

def git(root, *args):
    try:
        done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip() or None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=str(REPO_ROOT))
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--prereg-commit", default=None)
    parser.add_argument("--reproduction-gate-only", action="store_true")
    parser.add_argument("--fingerprint-gate-only", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root)
    out_dir = Path(args.out_dir) if args.out_dir else root / OUT_SUBDIR
    for base in (root, REPO_ROOT):
        for protected in ("results_v2", "datasets_v2"):
            if out_dir.resolve().is_relative_to((base / protected).resolve()):
                raise ValueError(f"refusing to write under {base / protected}")

    reproduction = reproduction_gate(root)
    if args.reproduction_gate_only:
        print(json.dumps(reproduction, indent=1))
        return 0 if reproduction["passed"] else 1
    if not reproduction["passed"]:
        raise SystemExit("STOP: reproduction gate failed: "
                         + json.dumps({k: v["mismatches"] for k, v in reproduction["seeds"].items()}))

    arms = available_arms(root)
    gates = {arm: fingerprint_gate(root, arm) for arm in arms}
    if args.fingerprint_gate_only:
        print(json.dumps({arm: {"passed": g["passed"], "seeds": g["seeds"]} for arm, g in gates.items()}, indent=1))
        return 0 if all(g["passed"] for g in gates.values()) else 1
    failed = {arm: g["seeds"] for arm, g in gates.items() if not g["passed"]}
    if failed:
        raise SystemExit("STOP: fingerprint gate failed, no statistics computed: " + json.dumps(failed))

    prereg = args.prereg_commit or git(root, "log", "--diff-filter=A", "--format=%H", "--", DESIGN)
    if not prereg:
        raise SystemExit(f"STOP: {DESIGN} is not committed")

    hashes = split_hashes(root)
    inputs = Inputs(root)
    all_splits = inputs.json(ALL_SPLITS)

    def committed_arm(name):
        return {k: {s: Vec(all_splits[f"{name}_study1_seed{k}"]["splits"][s]["per_example_correct"], hashes[s],
                           f"{ALL_SPLITS}:{name}_study1_seed{k}") for s in SPLITS} for k in SEEDS}

    lstm, sinusoidal = committed_arm("lstm"), committed_arm("transformer")
    base = inputs.json(BASELINE)["study1"]
    constant = {}
    for s in SPLITS:
        items = json.loads((root / "datasets_v2/study1" / s).read_text())["data"]
        flags = base["splits"][s]["per_example_correct"]
        if flags != [int(str(it["output"]) == base["modal_target"]) for it in items]:
            raise SystemExit(f"STOP: the baseline vector for {s} does not follow the split order")
        constant[s] = Vec(flags, hashes[s], BASELINE)
    retrain = {k: Vec(inputs.json(RETRAIN.format(k=k))["per_example_correct"], hashes["test.json"],
                      RETRAIN.format(k=k)) for k in SEEDS}

    doc = {"run1": {}, "run2": {}}
    checkpoints, revisions = {}, set()
    for arm in arms:
        vectors = {}
        for k in SEEDS:
            path = PER_EXAMPLE_SUBDIR / f"{arm}_seed{k}.json"
            record = inputs.json(path)
            if (record["arm"], record["seed"]) != (arm, k):
                raise SystemExit(f"STOP: {path} records arm {record['arm']}, seed {record['seed']}")
            vectors[k] = {s: Vec(record["splits"][s]["per_example_correct"], record["splits"][s]["split_sha256"],
                                 path.as_posix()) for s in SPLITS}
            checkpoints.setdefault(arm, {})[str(k)] = record["checkpoint_sha256"]
            if record["hub_revision"]:
                revisions.add(record["hub_revision"])
        doc["run1"][ARM_KEY[arm]] = run1(lstm, vectors, gates[arm])
        doc["run2"][ARM_KEY[arm]] = run2(vectors, constant, gates[arm])
    if len(revisions) > 1:
        raise SystemExit(f"STOP: more than one Hub revision in the per-example files: {sorted(revisions)}")

    doc["controls"] = run_controls(lstm, sinusoidal, retrain, constant)
    used = dict(inputs.sha256)
    for gate in [reproduction, *gates.values()]:
        used.update(gate["inputs_sha256"])
    doc["provenance"] = {
        "design": DESIGN, "prereg_commit": prereg, "code_commit": git(root, "rev-parse", "HEAD"),
        "constants": {"N_BOOT": N_BOOT, "BOOT_SEED": BOOT_SEED, "alpha": ALPHA},
        "python": platform.python_version(), "hub_revision": next(iter(revisions), None),
        "checkpoint_sha256": checkpoints, "split_sha256": hashes, "inputs_sha256": dict(sorted(used.items())),
        "gates": {"reproduction": reproduction, "fingerprint": gates}}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rope_stats.json").write_text(json.dumps(doc, indent=1) + "\n")
    (out_dir / "readings.md").write_text(readings_markdown(doc))
    print(f"wrote {out_dir / 'rope_stats.json'} and {out_dir / 'readings.md'}")
    if not doc["controls"]["passed"]:
        print("controls failed")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
