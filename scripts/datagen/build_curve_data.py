"""C1-D1 build: nested 25k and 80k Study 1 training sets. Imports the generator; changes nothing in the checkout."""
import json, shutil, sys
from pathlib import Path

REPO = Path("/workspace/c1-step0/repo")
ROOT = Path("/workspace/c1-data")
sys.path[:0] = [str(REPO), str(ROOT)]
from data.generate_controlled import generate_bucket, save_dataset_v2
from rowtest import first_row_diff

SRC = REPO / "datasets_v2"
EVAL = ["val", "test", "ood_ops4", "ood_ops5", "ood_ops6", "ood_ops7"]
DEDUP_FILES = [SRC / "study1" / (n + ".json") for n in EVAL] + [SRC / "study2" / (n + ".json") for n in ("train", "val", "test", "ood")]
SPECS = [(2, 2, "balanced", 42), (3, 2, "balanced", 43), (3, 3, "chain", 44)]
BASE = [2666, 2667, 2667]
COUNTS = {"25k": [8333, 8333, 8334], "80k": [26666, 26667, 26667]}

def stop(msg):
    sys.exit("STOP S4: " + msg)

assert len(DEDUP_FILES) == 10
dedup = set()
for p in DEDUP_FILES:
    dedup |= {r["input"] for r in json.load(open(p, encoding="utf-8"))["data"]}
print("dedup set", len(dedup))
if len(dedup) != 17000:
    stop("dedup set is not 17,000")

committed = json.load(open(SRC / "study1/train.json", encoding="utf-8"))["data"]
built = {}
for size, counts in COUNTS.items():
    seen = set(dedup)
    parts, reports = [], []
    for (ops, depth, shape, seed), n in zip(SPECS, counts):
        got, rej = generate_bucket(n=n, num_ops=ops, depth=depth, shape=shape, seed=seed, seen_expressions=seen)
        parts.append(got)
        reports.append({"ops": ops, "depth": depth, "shape": shape, "count": len(got), "rejection_rate": rej})
        print(size, "ops", ops, "depth", depth, shape, "count", len(got), "rejection_rate %.6f" % rej)
    built[size] = parts
    save_dataset_v2([r for p in parts for r in p], str(ROOT / ("datasets_c1_" + size) / "study1/train.json"),
                    study="study1", split="train", buckets=reports, seed=[s[3] for s in SPECS])

# S4 checks, on the files as written
files = {s: json.load(open(ROOT / ("datasets_c1_" + s) / "study1/train.json", encoding="utf-8"))["data"] for s in COUNTS}
def slices(rows, counts):
    out, i = [], 0
    for n in counts:
        out.append(rows[i:i + n]); i += n
    assert i == len(rows)
    return out
base = slices(committed, BASE)
new = {s: slices(files[s], COUNTS[s]) for s in COUNTS}
for s in COUNTS:
    for b in range(3):
        d = first_row_diff(new[s][b][:BASE[b]], base[b])
        print("S4", s, "bucket", b + 1, "first", BASE[b], "rows vs committed:", d or "PASS")
        if d:
            stop(d)
for b in range(3):
    d = first_row_diff(new["25k"][b], new["80k"][b][:COUNTS["25k"][b]])
    print("S4 25k bucket", b + 1, "equals first", COUNTS["25k"][b], "rows of 80k:", d or "PASS")
    if d:
        stop(d)

for size in ("8k", "25k", "80k"):
    out = ROOT / ("datasets_c1_" + size) / "study1"
    out.mkdir(parents=True, exist_ok=True)
    if size == "8k":
        shutil.copyfile(SRC / "study1/train.json", out / "train.json")
    for n in EVAL:
        shutil.copyfile(SRC / "study1" / (n + ".json"), out / (n + ".json"))
print("copied evaluation files and 8k train")
