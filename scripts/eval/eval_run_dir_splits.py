#!/usr/bin/env python3
"""Per-example correctness of one run-directory checkpoint on the Study 1 splits, on CPU.

Reuses build() and evaluate() of eval_test_splits.py, so the protocol is the one behind every test number:
free-running greedy decoding, exact full-sequence match. eval_test_splits.py itself is unchanged.
The checkpoint's sha256 is checked before it is loaded. Writes the one file named by --out and nothing else.
Used by the RoPE stats runs (docs/design/rope-stats.md).
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))  # also under python -I, which leaves it off the path

import numpy
import torch

SPLITS = ("test.json", "ood_ops4.json", "ood_ops5.json", "ood_ops6.json", "ood_ops7.json")


def load_eval_module():
    """eval_test_splits.py parses sys.argv and picks a device at import: import it with no arguments, pin CPU."""
    spec = importlib.util.spec_from_file_location("eval_test_splits", REPO_ROOT / "scripts/eval/eval_test_splits.py")
    module = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.argv = argv
    module.DEVICE = "cpu"
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True, help="directory holding best_model.pt")
    parser.add_argument("--arm", required=True, choices=["rope", "r2"])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--expect-sha256", required=True)
    parser.add_argument("--source", required=True, help="where the checkpoint came from, recorded as given")
    parser.add_argument("--hub-revision", default=None)
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), help="files under datasets_v2/study1/")
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    out = Path(args.out).resolve()
    for protected in ("results_v2", "datasets_v2"):
        if out.is_relative_to(REPO_ROOT / protected):
            raise SystemExit(f"refusing to write under {protected}/")
    checkpoint_path = Path(args.run_dir) / "best_model.pt"
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if digest != args.expect_sha256:
        raise SystemExit(f"STOP: {checkpoint_path} has sha256 {digest}, expected {args.expect_sha256}")

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(args.threads)
    ev = load_eval_module()
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    encoding = checkpoint.get("positional_encoding", "sinusoidal")
    if encoding != "rope" or checkpoint.get("seed") not in (None, args.seed):
        raise SystemExit(f"STOP: checkpoint is {encoding}, seed {checkpoint.get('seed')}")
    model = ev.build("transformer", encoding)
    model.load_state_dict(checkpoint["model_state_dict"])

    record = {
        "arm": args.arm, "seed": args.seed, "checkpoint_sha256": digest, "checkpoint_source": args.source,
        "hub_revision": args.hub_revision, "positional_encoding": encoding, "epoch": checkpoint["epoch"],
        "val_accuracy_fingerprint": checkpoint["val_accuracy"],
        "decoding": "autoregressive greedy, exact match", "device": "cpu", "torch": torch.__version__,
        "numpy": numpy.__version__, "python": platform.python_version(), "platform": platform.platform(),
        "num_threads": args.threads, "manual_seed": 0, "deterministic_algorithms": True, "splits": {},
    }
    for name in args.splits:
        data = (REPO_ROOT / "datasets_v2/study1" / name).read_bytes()
        accuracy, n, per_example = ev.evaluate(model, json.loads(data)["data"])
        record["splits"][name] = {"n": n, "accuracy": accuracy, "split_sha256": hashlib.sha256(data).hexdigest(),
                                  "per_example_correct": per_example}
        print(f"{args.arm} seed{args.seed} {name}: {sum(per_example)} of {n} correct", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record) + "\n")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
