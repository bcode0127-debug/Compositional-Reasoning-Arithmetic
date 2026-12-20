"""Tests for scripts/analysis/plot_headline.py: the plotted numbers, the output guard and byte-identical reruns."""
import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts/analysis/plot_headline.py"
SPLITS = ["test", "ops4", "ops5", "ops6", "ops7"]


@pytest.fixture(scope="module")
def ph():
    spec = importlib.util.spec_from_file_location("plot_headline", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def numbers(ph):
    return ph.collect()


def means(numbers, model, *splits):
    return [round(numbers["models"][model][s]["mean"], 2) for s in splits]


def test_lstm_numbers(numbers):
    assert means(numbers, "LSTM", "test", "ops4", "ops7") == [34.57, 14.83, 2.13]


def test_transformer_numbers(numbers):
    assert means(numbers, "sinusoidal", "test") == [7.83]
    assert means(numbers, "RoPE", "test", "ops4") == [20.30, 2.07]
    assert means(numbers, "learned", "test") == [6.80]
    assert means(numbers, "ALiBi", "test") == [12.03]


def test_constant_answer_numbers(numbers):
    assert numbers["constant"] == {"test": 1.4, "ops4": 1.2, "ops5": 1.6, "ops6": 1.4, "ops7": 2.2}


def test_five_models_on_every_split_with_their_seed_range(numbers):
    """NoPE is left out (one seed). Every point carries the min and max of three seeds around its mean."""
    assert list(numbers["models"]) == ["LSTM", "sinusoidal", "learned", "ALiBi", "RoPE"]
    for points in numbers["models"].values():
        assert list(points) == SPLITS
        assert all(p["min"] <= p["mean"] <= p["max"] for p in points.values())
    rope_test = numbers["models"]["RoPE"]["test"]
    assert (rope_test["min"], rope_test["max"]) == (18.0, 21.5)


@pytest.mark.parametrize("protected", ["results_v2", "datasets_v2"])
def test_refuses_protected_out_dir(ph, monkeypatch, protected):
    # if the guard ever lets the call through, fail here, before anything can be written
    monkeypatch.setattr(ph, "collect", lambda *a, **k: pytest.fail("the guard let the call through"))
    target = REPO_ROOT / protected / "headline_should_not_exist"
    with pytest.raises(ValueError):
        ph.main(out_dir=target)
    assert not target.exists()


def test_png_is_written_and_reruns_are_byte_identical(ph, tmp_path):
    ph.main(out_dir=tmp_path / "first")
    ph.main(out_dir=tmp_path / "second")
    first, second = ((tmp_path / d / "headline_accuracy.png").read_bytes() for d in ("first", "second"))
    assert first[:8] == b"\x89PNG\r\n\x1a\n"
    assert first == second
