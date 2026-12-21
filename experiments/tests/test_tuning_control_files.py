"""Tuning-control per-run files: every cell and seed that readings.json names is tracked in git, and every accuracy that
readings.json reports for those cells is recomputed from the committed per-run files (docs/design/tuning-control.md).

Recomputed from the files: test accuracy from the 1000 per-expression flags in test_results.json; validation accuracy at the
selected epoch (first maximum of val_accuracies) and the three training accuracies from history.json; then the cell means,
the learning-rate-grid means and maximum, the selected cells, the expected validation performance, the out-of-distribution
cell means and the inputs of every paired comparison whose two sides are tuning-control cells. The four out-of-distribution
accuracies of a run are read from ood_results.json, which stores one aggregate per split and no per-expression flags, so
those are compared with readings.json rather than recomputed. The LSTM rows come from other files (results_v2/lstm and
lstm_reeval) and are out of scope here. Values are compared to 1e-9, stricter than the two decimals readings.md prints.
"""
import functools
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
READINGS = REPO_ROOT / "experiments/results/analysis_v2/tuning_control/readings.json"
RUN_ROOT = "results_v2/tuning_control"
FILES = ("test_results.json", "ood_results.json", "history.json", "environment.json")
SEEDS = (0, 1, 2)
RULES = ("max_train", "selected_epoch")
TOL = 1e-9

_spec = importlib.util.spec_from_file_location("tuning_control_readings", REPO_ROOT / "experiments/scripts/tuning_control_readings.py")
tcr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tcr)
OOD_FILES = tcr.OOD_FILES

DOC = json.loads(READINGS.read_text(encoding="utf-8"))
CELLS = sorted(DOC["max_train"]["cells"])


def close(a, b):
    return abs(a - b) <= TOL


def run_dir(cell, seed):
    return REPO_ROOT / RUN_ROOT / cell / "study1" / f"seed{seed}"


def tracked():
    out = subprocess.run(["git", "ls-files", RUN_ROOT], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    return set(out.splitlines())


def recompute(d):
    """One run directory -> the accuracies readings.json reports for it, read from the files."""
    d = Path(d)
    test = json.loads((d / "test_results.json").read_text(encoding="utf-8"))
    hist = json.loads((d / "history.json").read_text(encoding="utf-8"))
    ood = json.loads((d / "ood_results.json").read_text(encoding="utf-8"))
    flags = test["per_example_correct"]
    assert len(flags) == test["n"] == 1000, f"{d}: {len(flags)} test flags"
    val = hist["val_accuracies"]
    e = val.index(max(val))
    return {"test_accuracy": 100.0 * sum(flags) / len(flags), "stored_test_accuracy": test["test_accuracy"],
            "val_accuracy": val[e], "stored_val_fingerprint": test["val_accuracy_fingerprint"],
            "train_accuracy_at_selected": hist["train_accuracies"][e],
            "max_train_accuracy": max(hist["train_accuracies"]),
            "final_train_accuracy": hist["train_accuracies"][-1],
            "ood": {f: ood[f] for f in OOD_FILES}}


@functools.lru_cache(maxsize=None)
def runs(cell):
    return {k: recompute(run_dir(cell, k)) for k in SEEDS}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def check_run(rec, d):
    """Mismatches between one readings.json run record and the files in directory d (empty list: they agree)."""
    got = recompute(d)
    bad = []
    for key in ("test_accuracy", "val_accuracy", "train_accuracy_at_selected", "max_train_accuracy", "final_train_accuracy"):
        if not close(rec[key], got[key]):
            bad.append(f"{key}: readings.json {rec[key]!r}, per-run files {got[key]!r}")
    if not close(got["test_accuracy"], got["stored_test_accuracy"]):
        bad.append(f"test_accuracy: flags give {got['test_accuracy']!r}, test_results.json stores {got['stored_test_accuracy']!r}")
    if not close(got["val_accuracy"], got["stored_val_fingerprint"]):
        bad.append(f"val_accuracy: history gives {got['val_accuracy']!r}, test_results.json fingerprint {got['stored_val_fingerprint']!r}")
    for f in OOD_FILES:
        if not close(rec["ood"][f], got["ood"][f]):
            bad.append(f"ood {f}: readings.json {rec['ood'][f]!r}, ood_results.json {got['ood'][f]!r}")
    return bad


def summary_of(cell):
    r = runs(cell)
    return {"mean_test": mean(r[k]["test_accuracy"] for k in SEEDS), "mean_val": mean(r[k]["val_accuracy"] for k in SEEDS),
            "test_by_seed": {str(k): r[k]["test_accuracy"] for k in SEEDS},
            "val_by_seed": {str(k): r[k]["val_accuracy"] for k in SEEDS}}


def check_summary(where, rec, want, bad):
    for key in ("mean_test", "mean_val"):
        if not close(rec[key], want[key]):
            bad.append(f"{where} {key}: readings.json {rec[key]!r}, per-run files {want[key]!r}")
    for key in ("test_by_seed", "val_by_seed"):
        for k in map(str, SEEDS):
            if not close(rec[key][k], want[key][k]):
                bad.append(f"{where} {key}[{k}]: readings.json {rec[key][k]!r}, per-run files {want[key][k]!r}")


def best_by_val(pool):
    return max(pool, key=lambda c: mean(runs(c)[k]["val_accuracy"] for k in SEEDS))


# ---------------------------------------------------------------------------
# The files are in the committed tree
# ---------------------------------------------------------------------------

def test_readings_names_the_same_eight_cells_with_three_seeds_under_both_rules():
    for rule in RULES:
        cells = DOC[rule]["cells"]
        assert sorted(cells) == CELLS, rule
        assert all(sorted(c["runs"]) == ["0", "1", "2"] for c in cells.values()), rule
    assert CELLS == ["E1a", "E1b", "E2a", "E2b", "E3a", "E3b", "R1", "R2"]


@pytest.mark.parametrize("cell", CELLS)
def test_per_run_json_files_are_tracked(cell):
    have = tracked()
    want = [f"{RUN_ROOT}/{cell}/study1/seed{k}/{f}" for k in SEEDS for f in FILES]
    missing = [p for p in want if p not in have or not (REPO_ROOT / p).is_file()]
    assert not missing, f"{len(missing)} of {len(want)} files are not tracked in git: {missing}"


def test_summary_txt_is_tracked_and_lists_every_run_with_exit_zero():
    assert f"{RUN_ROOT}/summary.txt" in tracked()
    rows = [line.split() for line in (REPO_ROOT / RUN_ROOT / "summary.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert {(r[0], r[1]) for r in rows} == {(c, f"seed{k}") for c in CELLS for k in SEEDS}
    assert len(rows) == len(CELLS) * len(SEEDS)
    assert all(r[2] == "exit=0" for r in rows), [r for r in rows if r[2] != "exit=0"]


# ---------------------------------------------------------------------------
# Every accuracy readings.json reports for these cells equals the files
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("cell", CELLS)
def test_run_records_match_the_per_run_files(rule, cell):
    bad = []
    for k in SEEDS:
        bad += [f"{cell}/seed{k} {m}" for m in check_run(DOC[rule]["cells"][cell]["runs"][str(k)], run_dir(cell, k))]
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("rule", RULES)
def test_cell_summaries_grid_readings_and_ood_means_match_the_per_run_files(rule):
    doc, bad = DOC[rule], []
    for c in CELLS:
        check_summary(f"cells[{c}].summary", doc["cells"][c]["summary"], summary_of(c), bad)
        for f in OOD_FILES:
            want = mean(runs(c)[k]["ood"][f] for k in SEEDS)
            if not close(doc["ood_ops4_7_descriptive"][c][f], want):
                bad.append(f"ood_ops4_7_descriptive[{c}][{f}]: readings.json {doc['ood_ops4_7_descriptive'][c][f]!r}, per-run files {want!r}")
    for enc, grid in tcr.GRID.items():
        r2 = doc["reading2_best_over_grid"][enc]
        for c in grid:
            check_summary(f"reading2[{enc}].per_rate_means[{c}]", r2["per_rate_means_over_seeds_0_1_2"][c], summary_of(c), bad)
        top = max((runs(c)[k]["test_accuracy"], c, k) for c in grid for k in SEEDS)
        got = r2["best_over_grid_maximum"]
        if (got["test_accuracy"], got["cell"], got["seed"]) != top:
            bad.append(f"reading2[{enc}].best_over_grid_maximum: readings.json {got!r}, per-run files {top!r}")
        if r2["best_learning_rate_cell_by_mean_validation"] != best_by_val(grid):
            bad.append(f"reading2[{enc}] best learning-rate cell: readings.json {r2['best_learning_rate_cell_by_mean_validation']}, per-run files {best_by_val(grid)}")
        if r2["best_configuration_by_mean_validation"] != best_by_val(tcr.ALL_CELLS[enc]):
            bad.append(f"reading2[{enc}] best configuration: readings.json {r2['best_configuration_by_mean_validation']}, per-run files {best_by_val(tcr.ALL_CELLS[enc])}")
        want_evp = tcr.evp([runs(c)[k]["val_accuracy"] for c in tcr.ALL_CELLS[enc] for k in SEEDS])
        for n, v in want_evp.items():
            if not close(r2["expected_validation_performance"][n], v):
                bad.append(f"reading2[{enc}].expected_validation_performance[{n}]: readings.json {r2['expected_validation_performance'][n]!r}, per-run files {v!r}")
    r3, r4 = doc["reading3_architecture_gap"], doc["reading4_rope_gain"]
    for where, got, want in (
            ("reading3.sinusoidal_cell", r3["sinusoidal_cell"], best_by_val(tcr.GRID["sinusoidal"])),
            ("reading4.sinusoidal_cell", r4["sinusoidal_cell"], best_by_val(tcr.GRID["sinusoidal"])),
            ("reading4.rope_cell", r4["rope_cell"], best_by_val(tcr.GRID["rope"])),
            ("reading3.descriptive.sinusoidal_cell", r3["descriptive_best_configuration_overall"]["sinusoidal_cell"],
             best_by_val(tcr.ALL_CELLS["sinusoidal"]))):
        if got != want:
            bad.append(f"{where}: readings.json {got}, per-run files {want}")
    for pool in (r3["selection_pool"]["sinusoidal"], r4["selection_pool"]["rope"], r4["selection_pool"]["sinusoidal"]):
        for c, v in pool["cells_mean_validation_over_seeds_0_1_2"].items():
            want = summary_of(c)["mean_val"]
            if not close(v, want):
                bad.append(f"selection pool mean validation[{c}]: readings.json {v!r}, per-run files {want!r}")
    assert not bad, "\n".join(bad)


def paired_blocks(doc):
    """(name, both-variants block, a cell or None for the LSTM, b cell) for every comparison in readings 1, 3, 4 and 5."""
    out = []
    for name, ids in (("reading1_tuning_effect", tcr.LR_READING), ("reading5_weight_decay", tcr.WD_READING)):
        for c in ids:
            e = doc[name][c]
            if not e["uninformative"]:
                out.append((f"{name}[{c}]", e, c, e["reference"]))
    r3, r4 = doc["reading3_architecture_gap"], doc["reading4_rope_gain"]
    out.append(("reading3", r3["lstm_minus_transformer"], None, r3["sinusoidal_cell"]))
    d = r3["descriptive_best_configuration_overall"]
    out.append(("reading3.descriptive", d["lstm_minus_transformer"], None, d["sinusoidal_cell"]))
    out.append(("reading4", r4["rope_minus_sinusoidal"], r4["rope_cell"], r4["sinusoidal_cell"]))
    return out


@pytest.mark.parametrize("rule", RULES)
def test_paired_comparison_inputs_match_the_per_run_files(rule):
    bad, seen = [], 0
    for name, block, a, b in paired_blocks(DOC[rule]):
        for variant in ("all_fitting_seeds", "excluding_band_70_90"):
            for k in SEEDS:
                row, seen = block[variant]["per_seed"][str(k)], seen + 1
                want = {"b_test": runs(b)[k]["test_accuracy"], "b_val": runs(b)[k]["val_accuracy"]}
                if a is not None:
                    want.update(a_test=runs(a)[k]["test_accuracy"], a_val=runs(a)[k]["val_accuracy"])
                for key, v in want.items():
                    if not close(row[key], v):
                        bad.append(f"{name}.{variant}.seed{k}.{key}: readings.json {row[key]!r}, per-run files {v!r}")
                if not close(row["diff_points"], row["a_test"] - want["b_test"]):
                    bad.append(f"{name}.{variant}.seed{k}.diff_points: readings.json {row['diff_points']!r}, a_test - b_test {row['a_test'] - want['b_test']!r}")
    # readings 3, 3 (descriptive) and 4 are always present: 3 blocks x 2 variants x 3 seeds; readings 1 and 5 add rows only
    # for the cells the fit rule leaves informative
    assert seen >= 3 * 2 * 3, f"only {seen} paired rows checked"
    assert not bad, "\n".join(bad)


# ---------------------------------------------------------------------------
# The check itself notices a changed number (on copies, never on the committed files)
# ---------------------------------------------------------------------------

@pytest.fixture
def copy_of_r1_seed0(tmp_path):
    for f in FILES:
        shutil.copyfile(run_dir("R1", 0) / f, tmp_path / f)
    rec = DOC["max_train"]["cells"]["R1"]["runs"]["0"]
    assert check_run(rec, tmp_path) == []
    return rec, tmp_path


def edit(d, name, fn):
    p = Path(d) / name
    obj = json.loads(p.read_text(encoding="utf-8"))
    fn(obj)
    p.write_text(json.dumps(obj), encoding="utf-8")


def test_check_notices_one_flipped_test_flag(copy_of_r1_seed0):
    rec, d = copy_of_r1_seed0
    edit(d, "test_results.json", lambda o: o["per_example_correct"].__setitem__(0, 1 - o["per_example_correct"][0]))
    assert any(m.startswith("test_accuracy") for m in check_run(rec, d))


def test_check_notices_a_changed_ood_value(copy_of_r1_seed0):
    rec, d = copy_of_r1_seed0
    edit(d, "ood_results.json", lambda o: o.__setitem__("study1/ood_ops5.json", o["study1/ood_ops5.json"] + 0.1))
    assert any("study1/ood_ops5.json" in m for m in check_run(rec, d))


def test_check_notices_a_changed_training_accuracy(copy_of_r1_seed0):
    rec, d = copy_of_r1_seed0
    edit(d, "history.json", lambda o: o["train_accuracies"].__setitem__(-1, o["train_accuracies"][-1] - 0.5))
    assert any(m.startswith("final_train_accuracy") for m in check_run(rec, d))
