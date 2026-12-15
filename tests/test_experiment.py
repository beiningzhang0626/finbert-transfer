import numpy as np
import pandas as pd
import pytest

from finsent.config import expand_grid, load_yaml, resolve_path, run_config, run_config_hash, validate_experiment_config
from finsent.data.splits import draw_subsets
from finsent.training.dataset import select_train
from finsent.evaluation.metrics import classification_metrics, macro_f1
from finsent.training.selection import convergence, edge_notes, grid_position, select_best
from finsent.utils.run_id import format_lr, make_run_id


def test_run_ids():
    assert format_lr(1e-4) == "1e-04" and format_lr(2.5e-4) == "2.5e-04" and format_lr(5e-5) == "5e-05"
    assert make_run_id("finbert", 0.25, "lora", 42, 2e-4) == "finbert_f025_lora_lr2e-04_s42"


def test_grid_size_follows_seeds():
    cfg = load_yaml("configs/experiment.yaml")
    cfg["strategies"]["head_only"]["learning_rates"] = [1e-4, 1e-3, 3e-3, 1e-2]
    cfg["strategies"]["lora"]["learning_rates"] = [5e-5, 2e-4]
    cfg["seeds"] = [42]
    assert len(expand_grid(cfg)) == 24  # 2 models x 2 fractions x (4 + 2) learning rates
    assert len({s.group for s in expand_grid(cfg)}) == 8
    cfg["seeds"] = [42, 43, 44]
    specs = expand_grid(cfg)
    assert len(specs) == 72 and len({s.run_id for s in specs}) == 72
    assert len(expand_grid(cfg, {"model": "finbert", "strategy": "lora"})) == 12
    assert len(expand_grid(cfg, {"strategy": "head_only", "seed": "42"})) == 16


def test_macro_f1_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    for _ in range(20):
        g, p = rng.integers(0, 3, 50), rng.integers(0, 3, 50)
        p[:5] = 0
        assert macro_f1(g, p) == pytest.approx(sk.f1_score(g, p, average="macro", labels=[0, 1, 2], zero_division=0))
    g, p = np.array([0, 0, 1]), np.array([0, 0, 1])  # class 2 absent from gold and pred
    assert macro_f1(g, p) == pytest.approx(sk.f1_score(g, p, average="macro", labels=[0, 1, 2], zero_division=0))
    assert classification_metrics(g, p)["support_positive"] == 0


def test_selection_tie_breaks():
    runs = pd.DataFrame([
        {"run_id": "a", "model": "m", "fraction": 1.0, "strategy": "s", "seed": 42, "lr": 1e-3, "status": "completed", "val_macro_f1": 0.8, "val_loss": 0.5, "best_epoch": 2},
        {"run_id": "b", "model": "m", "fraction": 1.0, "strategy": "s", "seed": 42, "lr": 1e-4, "status": "completed", "val_macro_f1": 0.8, "val_loss": 0.4, "best_epoch": 5},
        {"run_id": "c", "model": "m", "fraction": 0.25, "strategy": "s", "seed": 42, "lr": 1e-4, "status": "completed", "val_macro_f1": 0.7, "val_loss": 0.5, "best_epoch": 3},
        {"run_id": "d", "model": "m", "fraction": 0.25, "strategy": "s", "seed": 42, "lr": 1e-3, "status": "missing", "val_macro_f1": np.nan, "val_loss": np.nan, "best_epoch": np.nan},
    ])
    sel, problems = select_best(runs)
    assert sel["run_id"].tolist() == ["b"]  # same F1, lower loss wins; incomplete group skipped
    assert len(problems) == 1
    sel, _ = select_best(runs, allow_incomplete=True)
    assert set(sel["run_id"]) == {"b", "c"}


def test_grid_edge_flags():
    assert grid_position(1e-2, [1e-4, 1e-3, 1e-2]) == "top"
    assert grid_position(1e-4, [1e-3, 1e-4, 1e-2]) == "bottom"
    assert grid_position(1e-3, [1e-4, 1e-3, 1e-2]) == "interior"
    assert grid_position(1e-3, [1e-3]) == "only"
    rows = []
    for model, best in (("bert", 1e-2), ("finbert", 1e-3)):
        for lr in (1e-4, 1e-3, 1e-2):
            rows.append({"run_id": f"{model}_{lr}", "model": model, "fraction": 1.0, "strategy": "head_only", "seed": 42, "lr": lr,
                         "status": "completed", "val_macro_f1": 0.9 if lr == best else 0.5, "val_loss": 0.5, "best_epoch": 5})
    sel, _ = select_best(pd.DataFrame(rows))
    assert dict(zip(sel["model"], sel["lr_grid_position"])) == {"bert": "top", "finbert": "interior"}
    notes = edge_notes(sel)
    assert len(notes) == 1 and "head_only" in notes[0] and "bert/f100/s42" in notes[0] and "3e-02" in notes[0]
    assert "extension 2 of 2" in edge_notes(sel, {"head_only": 1})[0]
    assert "limitation" in edge_notes(sel, {"head_only": 2})[0]


def test_round1_run_hashes_unchanged():
    """Code changes must not make the stored round-1 runs stale."""
    runs_path = resolve_path("outputs/runs.csv")
    if not runs_path.exists():
        pytest.skip("round-1 outputs not present")
    cfg = load_yaml("configs/experiment.yaml")
    runs = pd.read_csv(runs_path, encoding="utf-8-sig").set_index("run_id")
    specs = expand_grid(cfg)
    assert len(specs) == len(runs) == 220
    for spec in specs[::17]:
        assert run_config_hash(run_config(cfg, spec, "da44f5e2aec4")) == runs.loc[spec.run_id, "config_hash"]


def test_round2_grid_and_strategy_options():
    # Counts follow the config, which the grid-edge rule and the convergence gate may change (README, round-2 plan).
    cfg = load_yaml("configs/round2.yaml")
    specs = expand_grid(cfg)
    enabled = {k for k, v in cfg["strategies"].items() if v.get("enabled", True)}
    assert {s.strategy for s in specs} == enabled == {"head_only", "head_only_mlp", "lora"}  # LoRA enabled 2026-12-07
    per_strategy = {k: 2 * 5 * 10 * len(cfg["strategies"][k]["learning_rates"]) for k in enabled}
    assert len(specs) == sum(per_strategy.values()) and len({s.group for s in specs}) == 2 * 5 * 10 * len(enabled)
    n_head = len(cfg["strategies"]["head_only"]["learning_rates"])
    assert len(expand_grid(cfg, {"strategy": "head_only", "seed": "42,43", "fraction": "0.05"})) == 2 * 2 * n_head
    rc = run_config(cfg, [s for s in specs if s.strategy == "head_only"][0], "v")
    assert rc["strategy_config"] == {"kind": "head_only", "cached_features": True, "max_epochs": cfg["strategies"]["head_only"]["max_epochs"]}
    cfg["strategies"]["lora"]["enabled"] = False
    assert len(expand_grid(cfg)) == per_strategy["head_only"] + per_strategy["head_only_mlp"]
    cfg["strategies"]["lora"]["enabled"] = True
    assert "enabled" not in run_config(cfg, [s for s in expand_grid(cfg) if s.strategy == "lora"][0], "v")["strategy_config"]
    cfg["strategies"]["lora"]["cached_features"] = True
    with pytest.raises(ValueError):
        validate_experiment_config(cfg)
    cfg["strategies"] = {"full": {"learning_rates": [1e-5]}}
    with pytest.raises(ValueError):
        validate_experiment_config(cfg)


def test_seed_subsets_nested_stratified():
    labels = ["negative"] * 40 + ["neutral"] * 200 + ["positive"] * 100
    train = pd.DataFrame({"sample_id": [f"pb_{i:05d}" for i in range(340)], "label": labels, "source": "phrasebank", "split": "train"})
    fractions = [0.05, 0.25, 1.0]
    sub = draw_subsets(train, fractions, [42, 43], 42)
    assert sub.equals(draw_subsets(train.sample(frac=1.0, random_state=1), fractions, [42, 43], 42))  # order-independent
    idx = sub.set_index("sample_id")
    small, quarter = select_train(train, 0.05, 42, idx), select_train(train, 0.25, 42, idx)
    assert small["label"].value_counts().to_dict() == {"neutral": 10, "positive": 5, "negative": 2}
    assert len(quarter) == 85 and set(small["sample_id"]) < set(quarter["sample_id"])  # nested
    assert len(select_train(train, 1.0, 43, idx)) == 340
    assert set(small["sample_id"]) != set(select_train(train, 0.05, 43, idx)["sample_id"])  # another seed, another subset
    with pytest.raises(KeyError):
        select_train(train, 0.05, 44, idx)
    with pytest.raises(KeyError):
        select_train(train, 0.3, 42, idx)


def test_convergence_gate():
    selected = pd.DataFrame({"run_id": ["a", "b"], "strategy": "head_only", "model": ["bert", "finbert"], "fraction": 1.0, "best_epoch": [10, 4]})
    epochs = pd.concat([
        pd.DataFrame({"run_id": "a", "epoch": range(1, 11), "val_macro_f1": np.linspace(0.5, 0.7, 10)}),  # still rising, best at the end
        pd.DataFrame({"run_id": "b", "epoch": range(1, 11), "val_macro_f1": [0.5, 0.7, 0.75, 0.8] + [0.79] * 6}),  # flat
    ])
    table, notes = convergence(selected, epochs)
    assert table.set_index("model").loc["bert", "last_epoch_share"] == 1.0 and table.set_index("model").loc["finbert", "late_gain"] == pytest.approx(0.0)
    assert len(notes) == 1 and "head_only/bert" in notes[0]
