# Decisions

One entry per decision, newest last.

## 2026-11-16: Repository layout and license

Context. Results lived in four places, the root mixed pre-v2 files with current ones, and the README's reproduction steps pointed at the pre-v2 pipeline. 175 lines in 34 tracked files reference `results_v2/`, including provenance recorded inside committed result files and the paper's Reproducibility paragraph.

Decision. Move every pre-v2 file under `legacy/`, keeping its original path after the prefix, and leave current paths unchanged. Rebuild the README around a table that links each reported number to its file and the command that produces it. Rename `results_v2/` to `results/` only after the paper's Reproducibility paragraph pins a commit. License everything under Apache-2.0: the code here, and the datasets and checkpoints on the Hugging Face Hub, where the dataset card already carries it.

Consequences. Paths written inside legacy files now point at their old locations, which `legacy/README.md` states. No committed result file is edited, so every path recorded in a current result stays true. `scripts/training/run_matrix.sh` stays unchanged as the record of how the 12 checkpoints were trained, so it still writes `matrix_summary.txt` at the repository root; the committed copy lives at `results_v2/matrix_summary.txt`.

## 2026-12-30: Portable path defaults in run_matrix.sh

Context. `scripts/training/run_matrix.sh` is the record of the training runs, which used it at commit 9365283. Its lines 6 and 7 set REPO_DIR and PYTHON to paths that existed on one machine only.

Decision. Line 6 now reads `REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"`, so the script uses $REPO_DIR if it is set and the repository that holds it otherwise. Line 7 now reads `PYTHON="${PYTHON:-python3}"`, so it uses $PYTHON if it is set and python3 on PATH otherwise. Both changes were made after the runs. No other line of the script changed.

Consequences. Rerunning the script needs python3 on PATH or PYTHON set to the environment used for the runs. `experiments/tests/test_pos_encoding_sweep.py` checks every line except lines 6 and 7 against commit 9365283, and checks that both lines hold the new defaults.
