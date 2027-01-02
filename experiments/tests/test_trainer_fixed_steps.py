"""--horizon-steps and --max-steps: schedule length, mid-epoch stop, unchanged defaults. Synthetic data, CPU only."""
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import train_v2  # noqa: E402
from utils import trainer  # noqa: E402

CFG = train_v2.TRAINING_CONFIG_V2
VOCAB, SEQ = 7, 5
LISTS = ("train_losses", "train_accuracies", "val_losses", "val_accuracies")
NEW_LINES = ("horizon_steps=", "max_steps=", "stopped at step ")


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, 8)
        self.fc = nn.Linear(8, VOCAB)

    def forward(self, enc_input, dec_input):
        return self.fc(self.embedding(dec_input) + self.embedding(enc_input).mean(dim=1, keepdim=True))


def make_loader(n, seed, shuffle):
    g = torch.Generator().manual_seed(seed)
    enc, dec, target = (torch.randint(1, VOCAB, (n, SEQ), generator=g) for _ in range(3))
    return DataLoader(TensorDataset(enc, dec, target), batch_size=8, shuffle=shuffle)


@pytest.fixture
def count_steps(monkeypatch):
    """Counts optimizer.step() calls with a hook on the optimizer itself."""
    steps = []
    build = trainer.build_optimizer

    def build_and_hook(*args, **kwargs):
        optimizer = build(*args, **kwargs)
        optimizer.register_step_post_hook(lambda *_: steps.append(1))
        return optimizer

    monkeypatch.setattr(trainer, "build_optimizer", build_and_hook)
    return steps


def run(out, **kwargs):
    """Three epochs of 4 steps each, warmup 2, unless overridden."""
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    model = TinyModel()
    settings = dict(num_epochs=3, learning_rate=0.01, device="cpu", save_path=str(out / "best_model.pt"),
                    early_stopping_patience=50, warmup_steps=2, scheduler_type="cosine", seed=0)
    settings.update(kwargs)
    history = trainer.train_model(model, make_loader(32, 1, True), make_loader(16, 2, False), **settings)
    return model, history


def fixed(out):
    return json.loads((out / "fixed_steps.json").read_text())


class Captured(Exception):
    pass


class OneParameter(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))


def learning_rates(monkeypatch, last_step, lr, steps_per_epoch, **kwargs):
    """Learning rate at steps 0 to last_step, from the optimizer and scheduler train_model itself builds."""
    seen = {}

    def capture(model, loader, optimizer, *args, **kw):
        seen.update(optimizer=optimizer, scheduler=kw["scheduler"])
        raise Captured

    monkeypatch.setattr(trainer, "train_epoch", capture)
    with pytest.raises(Captured):
        trainer.train_model(OneParameter(), range(steps_per_epoch), None, learning_rate=lr,
                            warmup_steps=CFG["warmup_steps"], scheduler_type=CFG["scheduler"],
                            min_lr=CFG["min_lr"], **kwargs)
    optimizer, scheduler = seen["optimizer"], seen["scheduler"]
    optimizer.step()
    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(last_step):
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    return rates


@pytest.mark.parametrize("lr,horizon,last_step,epochs", [(1e-3, 25000, 25000, 200), (1e-4, 50000, 29375, 400)])
def test_horizon_gives_the_default_schedule_of_that_length(monkeypatch, lr, horizon, last_step, epochs):
    with_horizon = learning_rates(monkeypatch, last_step, lr, 1250, num_epochs=epochs, horizon_steps=horizon)
    default = learning_rates(monkeypatch, last_step, lr, 125, num_epochs=epochs)
    assert len(with_horizon) == last_step + 1
    assert with_horizon == default


def test_stop_inside_an_epoch(tmp_path, count_steps):
    _, history = run(tmp_path, max_steps=10)
    assert len(count_steps) == 10
    assert [len(history[k]) for k in LISTS] == [3, 3, 3, 3]
    info = fixed(tmp_path)
    assert list(info) == ["horizon_steps", "max_steps", "steps_per_epoch", "total_steps", "stop_step", "eval_steps",
                          "best_eval_index", "best_step"]
    assert (info["horizon_steps"], info["max_steps"], info["steps_per_epoch"], info["total_steps"]) == (None, 10, 4, 12)
    assert info["stop_step"] == 10 and info["eval_steps"] == [4, 8, 10]
    best = torch.load(tmp_path / "best_model.pt", map_location="cpu")["epoch"]
    assert info["best_eval_index"] == best and info["best_step"] == [4, 8, 10][best]


def test_stop_on_an_epoch_end(tmp_path, count_steps):
    _, history = run(tmp_path, max_steps=8)
    assert len(count_steps) == 8
    assert [len(history[k]) for k in LISTS] == [2, 2, 2, 2]
    assert fixed(tmp_path)["stop_step"] == 8 and fixed(tmp_path)["eval_steps"] == [4, 8]


def test_defaults_add_nothing(tmp_path, count_steps, capsys):
    run(tmp_path)
    out = capsys.readouterr().out
    assert len(count_steps) == 12 and "total_steps=12)" in out
    assert not any(line.startswith(NEW_LINES) for line in out.splitlines())
    assert [p.name for p in tmp_path.iterdir()] == ["best_model.pt"]


@pytest.mark.parametrize("kwargs,message", [
    ({"horizon_steps": 0}, "horizon_steps must be a positive integer"),
    ({"horizon_steps": 12.0}, "horizon_steps must be a positive integer"),
    ({"max_steps": -1}, "max_steps must be a positive integer"),
    ({"max_steps": 2.5}, "max_steps must be a positive integer"),
    ({"horizon_steps": 1}, "below warmup_steps"),
    ({"horizon_steps": 8, "max_steps": 9}, "above horizon_steps"),
    ({"max_steps": 13}, "above num_epochs x steps_per_epoch"),
])
def test_bad_values_raise_before_any_step(tmp_path, count_steps, kwargs, message):
    with pytest.raises(ValueError, match=message):
        run(tmp_path, **kwargs)
    assert count_steps == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("flags,expected", [([], (None, None)),
                                            (["--horizon-steps", "25000", "--max-steps", "14125"], (25000, 14125))])
def test_command_line_reaches_the_trainer(tmp_path, monkeypatch, flags, expected):
    data = tmp_path / "data" / "study1"
    data.mkdir(parents=True)
    for name in ("train", "val"):
        (data / f"{name}.json").write_text(json.dumps({"data": [{"input": "1+2", "output": "3"}] * 8}))
    argv = ["--model", "lstm", "--study", "1", "--seed", "0", "--device", "cpu", "--data-dir", str(tmp_path / "data"),
            "--output-dir", str(tmp_path / "run")] + flags
    args = train_v2.build_parser().parse_args(argv)
    assert (args.horizon_steps, args.max_steps) == expected
    seen = {}

    def record(**kwargs):
        seen.update(kwargs)
        raise Captured

    monkeypatch.setattr(train_v2, "train_model", record)
    monkeypatch.setattr(sys, "argv", ["train_v2.py"] + argv)
    with pytest.raises(Captured):
        train_v2.main()
    assert (seen["horizon_steps"], seen["max_steps"]) == expected


def test_flags_at_the_default_values_change_nothing(tmp_path, capsys):
    model_a, history_a = run(tmp_path / "a")
    log_a = capsys.readouterr().out.splitlines()
    model_b, history_b = run(tmp_path / "b", horizon_steps=12, max_steps=12)
    log_b = capsys.readouterr().out.splitlines()
    assert history_a == history_b
    a, b = model_a.state_dict(), model_b.state_dict()
    assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
    assert [line for line in log_b if not line.startswith(NEW_LINES)] == log_a
    assert len(log_b) == len(log_a) + 3
    assert sorted(p.name for p in (tmp_path / "b").iterdir()) == ["best_model.pt", "fixed_steps.json"]
    assert [p.name for p in (tmp_path / "a").iterdir()] == ["best_model.pt"]
    assert fixed(tmp_path / "b")["eval_steps"] == [4, 8, 12]
