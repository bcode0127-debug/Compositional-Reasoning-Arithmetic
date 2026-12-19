"""Tests for scripts/analysis/rope_stats.py (design: docs/design/rope-stats.md). All data here is synthetic."""
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts/analysis/rope_stats.py"
SPLITS = ("test.json", "ood_ops4.json", "ood_ops5.json", "ood_ops6.json", "ood_ops7.json")
OOD = SPLITS[1:]
SEEDS = (0, 1, 2)
N = 40
PREREG = "0" * 40


@pytest.fixture(scope="module")
def rs():
    spec = importlib.util.spec_from_file_location("rope_stats", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- synthetic repository

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def read(path):
    return json.loads(path.read_text())


def pct(flags):
    return 100.0 * sum(flags) / len(flags)


def build_fixture(root, rs, lstm_rate=0.7):
    """A tiny repository tree with the layout main() reads. Sinusoidal is at zero out of distribution (control B
    cannot reject), its retrain equals it on test (control A cannot reject), and the LSTM is far above the constant
    answer at the default rate (control C rejects)."""
    rng = np.random.default_rng(1)

    def draw(rate):
        return (rng.random(N) < rate).astype(int).tolist()

    shas = {}
    for s in SPLITS:
        p = root / "datasets_v2/study1" / s
        write(p, {"split": s, "data": [{"input": f"{i}+0", "output": str(i)} for i in range(N)]})
        shas[s] = hashlib.sha256(p.read_bytes()).hexdigest()
    (root / "datasets_v2/CHECKSUMS.txt").write_text(
        "".join(f"{h}  datasets_v2/study1/{s}\n" for s, h in shas.items()))
    constant = [1] + [0] * (N - 1)
    write(root / "results_v2/constant_output_baseline.json", {"study1": {"modal_target": "0", "splits": {
        s: {"n": N, "n_correct": 1, "accuracy": pct(constant), "per_example_correct": constant} for s in SPLITS}}})

    allsplits, tsr, committed, readings = {}, {}, {}, {}
    for k in SEEDS:
        lstm = {s: draw(lstm_rate) for s in SPLITS}
        sin = {s: (draw(0.2) if s == "test.json" else [0] * N) for s in SPLITS}
        for name, vecs in (("lstm", lstm), ("transformer", sin)):
            key = f"{name}_study1_seed{k}"
            allsplits[key] = {"splits": {s: {"n": N, "accuracy": pct(v), "per_example_correct": v}
                                         for s, v in vecs.items()}}
            tsr[key] = {"per_example_correct": vecs["test.json"]}
        write(root / f"results_v2/pos_sweep/sinusoidal_retrain/study1/seed{k}/test_results.json",
              {"per_example_correct": sin["test.json"], "test_accuracy": pct(sin["test.json"])})

        for arm, run_dir in (("rope", f"results_v2/pos_sweep/rope/study1/seed{k}"),
                             ("r2", f"results_v2/tuning_control/R2/study1/seed{k}")):
            vecs = {s: draw(0.3 if s == "test.json" else 0.05) for s in SPLITS}
            ood = {f"study1/{s}": pct(vecs[s]) for s in OOD}
            write(root / run_dir / "test_results.json",
                  {"per_example_correct": vecs["test.json"], "test_accuracy": pct(vecs["test.json"])})
            write(root / run_dir / "ood_results.json", ood)
            if arm == "r2":
                readings[str(k)] = {"test_accuracy": pct(vecs["test.json"]), "ood": ood}
            write(root / rs.PER_EXAMPLE_SUBDIR / f"{arm}_seed{k}.json", {
                "arm": arm, "seed": k, "checkpoint_sha256": f"ck-{arm}-{k}", "hub_revision": None, "device": "cpu",
                "splits": {s: {"n": N, "accuracy": pct(v), "per_example_correct": v, "split_sha256": shas[s]}
                           for s, v in vecs.items()}})

        L, T = lstm["test.json"], sin["test.json"]
        l_only = sum(1 for a, b in zip(L, T) if a and not b)
        t_only = sum(1 for a, b in zip(L, T) if b and not a)
        n_disc, p = rs.mcnemar_exact(l_only, t_only)
        lo, hi = rs.paired_bootstrap(L, T)
        committed[f"seed{k}"] = {
            "n": N, "both_correct": sum(1 for a, b in zip(L, T) if a and b), "lstm_only": l_only,
            "transformer_only": t_only, "neither": sum(1 for a, b in zip(L, T) if not a and not b),
            "n_discordant": n_disc, "mcnemar_exact_p": p, "accuracy_diff_pp": 100.0 * (sum(L) - sum(T)) / N,
            "bootstrap_ci95_pp": [lo, hi]}

    write(root / "results_v2/all_splits_per_example.json", allsplits)
    write(root / "results_v2/test_set_results.json", tsr)
    write(root / "results_v2/per_seed_and_paired_stats.json", {"example_level": {"study1": committed}})
    write(root / "experiments/results/analysis_v2/tuning_control/readings.json",
          {"max_train": {"cells": {"R2": {"runs": readings}}}})
    return root


def run_main(rs, root, *extra):
    return rs.main(["--root", str(root), "--prereg-commit", PREREG, *extra])


# ---------------------------------------------------------------- the eight listed tests

def test_mcnemar_and_bootstrap_are_imported_not_copied(rs):
    for fn in (rs.mcnemar_exact, rs.paired_bootstrap):
        assert Path(fn.__code__.co_filename).name == "per_seed_and_paired_stats.py"
    defined = {n.name for n in ast.walk(ast.parse(SCRIPT.read_text())) if isinstance(n, ast.FunctionDef)}
    assert not defined & {"mcnemar_exact", "paired_bootstrap"}
    assert rs.mcnemar_exact(10, 0)[1] == 2 * 0.5 ** 10
    assert rs.mcnemar_exact(5, 5)[1] == 1.0
    assert rs.mcnemar_exact(0, 0)[1] == 1.0
    assert (rs.N_BOOT, rs.BOOT_SEED, rs.ALPHA) == (10_000, 12345, 0.05)


def test_binom_upper_tail_is_exact(rs):
    assert rs.binom_upper_tail(0, 1000, 0.012) == 1.0
    assert rs.binom_upper_tail(10, 10, 0.5) == 0.5 ** 10
    by_comb = sum(math.comb(1000, i) * 0.012 ** i * 0.988 ** (1000 - i) for i in range(24, 1001))
    assert abs(rs.binom_upper_tail(24, 1000, 0.012) - by_comb) < 1e-12


def test_bootstrap_identical_vectors_and_determinism(rs):
    a = (np.random.default_rng(3).random(200) < 0.3).astype(int).tolist()
    b = (np.random.default_rng(4).random(200) < 0.2).astype(int).tolist()
    assert rs.paired_bootstrap(a, a) == (0.0, 0.0)
    assert rs.paired_bootstrap(a, b) == rs.paired_bootstrap(a, b)


def test_pairing_guard(rs):
    a = rs.Vec([1, 0, 1], "sha-x", "a")
    for bad in (rs.Vec([1, 0], "sha-x", "b"), rs.Vec([1, 0, 1], "sha-y", "b")):
        with pytest.raises(ValueError):
            rs.compare(a, bad)
        with pytest.raises(ValueError):
            rs.seed_averaged([a, a, a], [bad, bad, bad])
    res = rs.compare(a, rs.Vec([0, 0, 1], "sha-x", "b"))
    assert (res["both"], res["a_only"], res["b_only"], res["neither"]) == (1, 1, 0, 1)


def test_holm(rs):
    raw = [0.01, 0.04, 0.03, 0.5]
    reject, adj = rs.holm(raw, 0.05)
    assert reject == [True, False, False, False]
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.5])
    rng = np.random.default_rng(0)
    for _ in range(100):
        p = rng.random(4).tolist()
        adj = rs.holm(p, 0.05)[1]
        in_raw_order = [adj[i] for i in np.argsort(p)]
        assert in_raw_order == sorted(in_raw_order) and all(x <= q <= 1 for x, q in zip(p, adj))


def rejection_rate(rs, rate_a, rate_b, reps=1000, n=1000):
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(reps):
        a = (rng.random(n) < rate_a).astype(int).tolist()
        b = (rng.random(n) < rate_b).astype(int).tolist()
        hits += rs.table(a, b)["mcnemar_exact_p"] < 0.05
    return hits / reps


def test_null_calibration(rs):
    assert rejection_rate(rs, 0.2, 0.2) <= 0.065


def test_power(rs):
    assert rejection_rate(rs, 0.35, 0.20) >= 0.99


def test_main_writes_schema(rs, tmp_path):
    root = build_fixture(tmp_path, rs)
    assert run_main(rs, root) == 0
    out = root / rs.OUT_SUBDIR
    doc = read(out / "rope_stats.json")
    assert {"run1", "run2", "controls", "provenance"} <= set(doc)
    assert set(doc["run1"]) == set(doc["run2"]) == {"primary", "replication_r2"}
    assert doc["controls"]["passed"] is True
    assert set(doc["run1"]["primary"]["splits"]) == set(SPLITS)
    assert set(doc["run2"]["primary"]["splits"]) == set(OOD)
    assert len(doc["run1"]["primary"]["sensitivity_test"]["pairings"]) == 9
    text = (out / "readings.md").read_text()
    assert PREREG in text.splitlines()[0]
    assert "\u2014" not in text


def snapshot(directory):
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in directory.rglob("*") if p.is_file()}


def test_main_writes_nothing_under_results_or_datasets(rs, tmp_path, monkeypatch):
    root = build_fixture(tmp_path, rs)
    monkeypatch.setattr(rs, "OUT_SUBDIR", Path("elsewhere"))
    watched = [base / d for base in (root, REPO_ROOT) for d in ("results_v2", "datasets_v2")]
    before = [snapshot(d) for d in watched]
    assert run_main(rs, root) == 0
    assert [snapshot(d) for d in watched] == before
    assert (root / "elsewhere/rope_stats.json").exists()
    with pytest.raises(ValueError):
        run_main(rs, root, "--out-dir", str(root / "results_v2/anywhere"))


# ---------------------------------------------------------------- gates, decision sentences, controls

def test_fingerprint_gate(rs, tmp_path):
    root = build_fixture(tmp_path, rs)
    assert rs.fingerprint_gate(root, "rope")["passed"] and rs.fingerprint_gate(root, "r2")["passed"]
    ood_path = root / "results_v2/pos_sweep/rope/study1/seed0/ood_results.json"
    original = read(ood_path)
    write(ood_path, {**original, "study1/ood_ops4.json": original["study1/ood_ops4.json"] + 100.0 * 3 / N})
    gate = rs.fingerprint_gate(root, "rope")
    assert gate["passed"] and gate["seeds"]["0"]["ood_item_diff"]["ood_ops4.json"] == -3
    write(ood_path, {**original, "study1/ood_ops4.json": original["study1/ood_ops4.json"] + 100.0 * 4 / N})
    assert not rs.fingerprint_gate(root, "rope")["passed"]
    write(ood_path, original)
    test_path = root / "results_v2/pos_sweep/rope/study1/seed1/test_results.json"
    recorded = read(test_path)
    recorded["per_example_correct"][0] ^= 1
    write(test_path, recorded)
    assert not rs.fingerprint_gate(root, "rope")["passed"]
    with pytest.raises(SystemExit):
        run_main(rs, root)
    assert not (root / rs.OUT_SUBDIR / "rope_stats.json").exists()


def test_reproduction_gate_stops_on_a_mismatch(rs, tmp_path):
    root = build_fixture(tmp_path, rs)
    assert rs.reproduction_gate(root)["passed"]
    path = root / "results_v2/per_seed_and_paired_stats.json"
    doc = read(path)
    doc["example_level"]["study1"]["seed2"]["lstm_only"] += 1
    write(path, doc)
    assert not rs.reproduction_gate(root)["passed"]
    with pytest.raises(SystemExit):
        run_main(rs, root)


def test_run1_sentence(rs):
    good = {"mcnemar_exact_p": 1e-9, "bootstrap_ci95_pp": [1.0, 5.0]}
    wrong_way = {"mcnemar_exact_p": 1e-9, "bootstrap_ci95_pp": [-5.0, -1.0]}
    assert rs.run1_decision({0: good, 1: good, 2: good})["sentence"] == "the LSTM beats RoPE in distribution"
    assert rs.run1_decision({0: good, 1: wrong_way, 2: wrong_way})["sentence"] == "not established on 2 of 3 seeds"


def test_run2_sentences(rs):
    within = "within {} points of the constant-answer baseline (95% upper bound)"
    assert rs.run2_decision(4, [True] * 3, [0.5, 1.5])["sentences"] == ["above baseline at ops 4"]
    assert rs.run2_decision(4, [True, False, True], [-0.2, 0.4333333])["sentences"] == [
        "above baseline on 2 of 3 seeds", within.format("0.44")]
    assert rs.run2_decision(4, [True] * 3, [0.0, 1.5])["sentences"] == [
        "above baseline on 3 of 3 seeds", within.format("1.50")]
    assert rs.run2_decision(7, [False] * 3, [-2.5, -1.0])["sentences"] == ["above baseline on 0 of 3 seeds"]


# The below-baseline rule (design, Deviations 2026-12-19): the sentence needs the whole seed-averaged interval
# below 0, every seed Holm-significant, and every seed below the baseline.
BELOW_SEED = {"mcnemar_p_holm": 0.001, "a_correct": 90, "b_correct": 100}


@pytest.mark.parametrize("interval, last_seed, stated", [
    ([-2.77, -0.87], {}, True),
    ([-2.77, 0.0], {}, False),
    ([-2.77, -0.87], {"mcnemar_p_holm": 0.2}, False),
    ([-2.77, -0.87], {"a_correct": 110}, False),
], ids=["a-all-conditions", "b-upper-end-zero", "c-one-seed-not-significant", "d-one-seed-above"])
def test_below_baseline_rule(rs, interval, last_seed, stated):
    split = {"decision": {"sentences": ["above baseline on 0 of 3 seeds"], "established": False},
             "seed_averaged": {"bootstrap_ci95_pp": interval},
             "seeds": {"0": BELOW_SEED, "1": BELOW_SEED, "2": {**BELOW_SEED, **last_seed}}}
    text = rs.decision_text(split)
    assert ("below the constant-answer baseline" in text) is stated, text
    if stated:
        assert "below the constant-answer baseline (95% CI -2.77 to -0.87 points)" in text


def test_failed_control_is_written_first(rs, tmp_path):
    root = build_fixture(tmp_path, rs, lstm_rate=0.0)
    assert run_main(rs, root) == 2
    first = (root / rs.OUT_SUBDIR / "readings.md").read_text().splitlines()[0]
    assert first.startswith("controls failed") and PREREG in first


def test_without_r2_files_the_replication_is_left_out(rs, tmp_path):
    root = build_fixture(tmp_path, rs)
    for k in SEEDS:
        (root / rs.PER_EXAMPLE_SUBDIR / f"r2_seed{k}.json").unlink()
    assert run_main(rs, root) == 0
    doc = read(root / rs.OUT_SUBDIR / "rope_stats.json")
    assert set(doc["run1"]) == set(doc["run2"]) == {"primary"}
