"""Fast unit tests (CPU, no downloads):  SSL_FAKE_DATA=1 SSL_TINY_BACKBONE=1 python -m pytest -q tests"""
import copy
import math
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

os.environ.setdefault("SSL_FAKE_DATA", "1")

from src.augment import ORDER, SIMCLR_DEFAULT, Augment, canonical, random_resized_crop, recipe_name
from src.common import load_config
from src.data import NUM_CLASSES, tiny_splits
from src.evaluation import knn_scores, topk_acc
from src.losses import align_uniform, alignment, dcl, nt_xent, uniformity

PROJECT = Path(__file__).resolve().parents[1]


def course_nt_xent_loss(z1, z2, temperature):
    """Verbatim copy of the course loss (lec4/losses.py) - the reference our stable version must match."""
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    out = torch.cat([z1, z2], dim=0)
    n_samples = out.shape[0]
    sim = torch.exp(torch.mm(out, out.t()) / temperature)
    mask = ~torch.eye(n_samples, device=sim.device, dtype=torch.bool)
    neg = sim.masked_select(mask).view(n_samples, -1).sum(dim=-1)
    pos = torch.exp(torch.sum(z1 * z2, dim=-1) / temperature)
    pos = torch.cat([pos, pos], dim=0)
    return -torch.log(pos / neg).mean()


# ----------------------------------------------------------------------------- losses
@pytest.mark.parametrize("tau", [0.1, 0.2, 0.5])
def test_nt_xent_equals_course_formula(tau):
    torch.manual_seed(0)
    z1, z2 = torch.randn(16, 32, dtype=torch.float64), torch.randn(16, 32, dtype=torch.float64)
    assert torch.allclose(nt_xent(z1, z2, tau).double(), course_nt_xent_loss(z1, z2, tau), atol=1e-5)


def test_nt_xent_is_stable_in_half_precision_inputs():
    torch.manual_seed(0)
    z = torch.randn(64, 128).half()
    v = nt_xent(z, z + 0.01 * torch.randn_like(z), 0.05)                      # exp(1/0.05) overflows fp16
    assert torch.isfinite(v)


def test_dcl_matches_definition_and_drops_the_positive():
    torch.manual_seed(1)
    z1, z2 = torch.randn(6, 8, dtype=torch.float64), torch.randn(6, 8, dtype=torch.float64)
    tau = 0.3
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    s = z @ z.t()
    n2 = len(z)
    ref = 0.0
    for i in range(n2):
        j = (i + n2 // 2) % n2
        neg = [k for k in range(n2) if k not in (i, j)]
        ref += -s[i, j] / tau + torch.logsumexp(s[i, neg] / tau, 0)
    assert torch.allclose(dcl(z1, z2, tau).double(), ref / n2, atol=1e-5)
    # NT-Xent = DCL + log(1 + exp(s_ij/tau) / sum_neg): adding the positive to the denominator can only add loss.
    assert nt_xent(z1, z2, tau) > dcl(z1, z2, tau)


def test_align_uniform_matches_definition():
    torch.manual_seed(2)
    z1, z2 = torch.randn(10, 5, dtype=torch.float64), torch.randn(10, 5, dtype=torch.float64)
    a, b = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
    al = (a - b).norm(dim=1).pow(2).mean()
    un = lambda x: torch.pdist(x).pow(2).mul(-2).exp().mean().log()
    ref = al + 1.5 * (un(a) + un(b)) / 2
    assert torch.allclose(align_uniform(z1, z2, lam=1.5, t=2.0).double(), ref, atol=1e-6)


def test_alignment_and_uniformity_extremes():
    x = F.normalize(torch.randn(4, 3), dim=1)
    assert alignment(x, x).item() == pytest.approx(0.0, abs=1e-7)              # identical views: perfectly aligned
    pair = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])                             # antipodal: ||a-b||^2 = 4
    assert uniformity(pair, t=2.0).item() == pytest.approx(-8.0, abs=1e-5)


@pytest.mark.parametrize("name", ["nt_xent", "dcl", "align_uniform"])
def test_losses_have_finite_gradients(name):
    from src.losses import contrastive_loss
    z1 = torch.randn(8, 16, requires_grad=True)
    z2 = torch.randn(8, 16, requires_grad=True)
    contrastive_loss(name, z1, z2, temperature=0.1, lam=1.0).backward()
    assert torch.isfinite(z1.grad).all() and z1.grad.abs().sum() > 0


# ----------------------------------------------------------------------------- augmentations
def test_canonical_order_and_names():
    assert canonical(["blur", "crop", "crop"]) == ["crop", "blur"]
    assert recipe_name(["color", "crop"]) == "crop+color" and recipe_name([]) == "none"
    assert recipe_name(SIMCLR_DEFAULT) == "crop+flip+color+gray+blur"
    with pytest.raises(ValueError):
        canonical(["rotate"])


def test_every_recipe_keeps_shape_and_range():
    x = torch.rand(6, 3, 64, 64)
    for ops in [[]] + [[o] for o in ORDER] + [list(ORDER)]:
        y = Augment(ops)(x)
        assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1


def test_full_box_crop_is_identity_and_crops_differ_per_image():
    x = torch.rand(4, 3, 64, 64)
    assert torch.allclose(random_resized_crop(x, scale=(1.0, 1.0), ratio=(1.0, 1.0)), x, atol=1e-5)
    same = x[:1].repeat(8, 1, 1, 1)
    y = random_resized_crop(same)
    assert not torch.allclose(y[0], y[1])                                     # new random box for every image


def test_photometric_ops_do_what_they_say():
    x = torch.rand(5, 3, 32, 32)
    g = Augment(["gray"], gray_p=1.0)(x)
    assert torch.allclose(g[:, 0], g[:, 1]) and torch.allclose(g[:, 1], g[:, 2])
    assert torch.allclose(Augment(["color"], color_p=0.0)(x), x)
    assert torch.allclose(Augment(["blur"], blur_p=1.0, blur_sigma=(1e-3, 1e-3))(x), x, atol=1e-5)
    c = Augment(["cutout"], cutout_p=1.0, cutout_area=(0.25, 0.25))(x)
    assert (c != x).any() and (c == x).float().mean() > 0.5                    # one patch changed, most pixels kept
    with pytest.raises(ValueError):
        Augment(["crop"], no_such_param=1)


def test_aug_grid_is_singles_pairs_none_and_default():
    from src.tasks import aug_grid_trials
    trials = aug_grid_trials(ORDER)
    names = [t["_tag"] for t in trials]
    assert len(trials) == 1 + 6 + 15 + 1 and len(set(names)) == len(names)
    assert names[0] == "none" and names[-1] == recipe_name(SIMCLR_DEFAULT)
    assert sum(len(t["aug.ops"]) == 2 for t in trials) == 15


# ----------------------------------------------------------------------------- model + stats
def test_simclr_step_lr_scaling_and_contrastive_stats(monkeypatch):
    monkeypatch.setenv("SSL_TINY_BACKBONE", "1")
    from src.simclr import SimCLR, contrastive_stats
    m = SimCLR(loss="dcl", temperature=0.2, batch_size=64, ref_batch=256, lr=1e-3, lr_scaling="sqrt")
    assert m.effective_lr() == pytest.approx(5e-4)
    x = torch.randint(0, 255, (8, 3, 64, 64), dtype=torch.uint8)
    loss = m._step((x, torch.zeros(8, dtype=torch.long)), "train")
    loss.backward()
    st = contrastive_stats(m, x, device="cpu")
    assert all(math.isfinite(v) for v in st.values())
    assert st["z_std_ref"] == pytest.approx(1 / math.sqrt(128)) and 0 <= st["align"] <= 4


def test_simclr_checkpoint_roundtrip_keeps_recipe(tmp_path, monkeypatch):
    monkeypatch.setenv("SSL_TINY_BACKBONE", "1")
    import lightning as L
    from src.simclr import SimCLR
    m = SimCLR(loss="align_uniform", lam=0.5, aug={"ops": ["crop", "cutout"]})
    trainer = L.Trainer(max_epochs=0, logger=False, enable_checkpointing=False, enable_progress_bar=False)
    trainer.strategy.connect(m)
    p = tmp_path / "m.ckpt"
    trainer.save_checkpoint(p)
    m2 = SimCLR.load_from_checkpoint(p, map_location="cpu")
    assert m2.hparams.loss == "align_uniform" and m2.hparams.lam == 0.5 and m2.augment.ops == ["crop", "cutout"]


def test_pretrain_writes_last_ckpt_every_epoch_and_resumes(tmp_path, monkeypatch, capsys):
    """Colab disconnects: ckpt/last.ckpt must exist after EVERY `ckpt_every` epochs (not only when training ends), the
    final save must overwrite it (no last-v1.ckpt), and a re-run must resume from it."""
    monkeypatch.setenv("SSL_TINY_BACKBONE", "1")
    import lightning as L
    from src import tasks
    seen = []

    class Probe(L.Callback):                                              # records last.ckpt's epoch at each epoch start
        def on_train_epoch_start(self, trainer, pl_module):
            f = Path(cfg["out_dir"]) / "ckpt" / "last.ckpt"
            seen.append(torch.load(f, map_location="cpu", weights_only=False)["global_step"] if f.exists() else None)

    real_trainer = L.Trainer
    monkeypatch.setattr(tasks.L, "Trainer", lambda **kw: real_trainer(**{**kw, "callbacks": kw["callbacks"] + [Probe()]}))
    cfg = load_config(PROJECT / "configs" / "base_simclr.yaml")
    cfg.update(out_dir=str(tmp_path / "run"), stats_n=64, sweep_probe={"epochs": 1})
    cfg["data"].update(cache_dir=str(tmp_path / "cache"), train_per_class=1, val_per_class=1, batch_size=32)
    cfg["trainer"].update(max_epochs=3, knn_every=0, ckpt_every=1, limit_val_batches=1.0, progress=False)
    tasks.pretrain(copy.deepcopy(cfg))
    ckpts = sorted(q.name for q in (tmp_path / "run" / "ckpt").iterdir())
    final = torch.load(tmp_path / "run" / "ckpt" / "last.ckpt", map_location="cpu", weights_only=False)
    steps = 200 // 32                                     # 200 classes x 1 image, batch 32, drop_last
    assert seen == [None, steps, 2 * steps] and ckpts == ["last.ckpt"] and final["global_step"] == 3 * steps

    # interrupted run: drop metrics.json and ask for 5 epochs -> resumes after epoch 3 and trains epochs 4-5 only
    (tmp_path / "run" / "metrics.json").unlink()
    seen.clear()
    cfg["trainer"]["max_epochs"] = 5
    tasks.pretrain(copy.deepcopy(cfg))
    final = torch.load(tmp_path / "run" / "ckpt" / "last.ckpt", map_location="cpu", weights_only=False)
    assert "resuming from" in capsys.readouterr().out
    assert seen == [3 * steps, 4 * steps] and final["global_step"] == 5 * steps


def test_checkpoint_fingerprint_is_content_based(tmp_path):
    import os
    from src.registry import ckpt_fingerprint
    a, b = tmp_path / "a.ckpt", tmp_path / "b.ckpt"
    a.write_bytes(b"same bytes")
    b.write_bytes(b"same bytes")
    fa = ckpt_fingerprint(a)
    os.utime(a, ns=(1, 1))                                                # Drive may report another file time later
    assert ckpt_fingerprint(a) == fa == ckpt_fingerprint(b)
    b.write_bytes(b"other bytes")
    assert ckpt_fingerprint(b) != fa


def test_corrupt_cache_files_are_recomputed_not_fatal(tmp_path):
    from src.tasks import _safe_save, _try_load
    f = tmp_path / "x.pt"
    _safe_save({"a": 1}, f)
    assert _try_load(f) == {"a": 1} and not (tmp_path / "x.pt.tmp").exists()
    f.write_bytes(b"truncated")
    assert _try_load(f) is None and _try_load(tmp_path / "missing.pt") is None


# ----------------------------------------------------------------------------- choosing from sweeps
def test_from_sweep_filters_and_parses_lists(tmp_path):
    import pandas as pd
    from src.registry import apply_from_sweep, resolve_spec
    csv = tmp_path / "results.csv"
    pd.DataFrame([
        {"tag": "a", "model.loss": "nt_xent", "model.temperature": 0.1, "aug.ops": "['crop']", "knn_top1": 9.0, "selected_ckpt": "a.ckpt"},
        {"tag": "b", "model.loss": "dcl", "model.temperature": 0.5, "aug.ops": "['crop', 'color']", "knn_top1": 12.0, "selected_ckpt": "b.ckpt"},
        {"tag": "c", "model.loss": "nt_xent", "model.temperature": 0.2, "aug.ops": "[]", "knn_top1": 10.0, "selected_ckpt": "c.ckpt"},
    ]).to_csv(csv, index=False)
    cfg = {"model": {"loss": "x", "temperature": 1.0}, "aug": {"ops": ["blur"]},
           "from_sweep": [{"csv": str(csv), "where": {"model.loss": "nt_xent"}, "keys": ["model.loss", "model.temperature"]},
                          {"csv": str(csv), "keys": ["aug.ops"]}]}
    cfg = apply_from_sweep(cfg)
    assert cfg["model"] == {"loss": "nt_xent", "temperature": 0.2} and cfg["aug"]["ops"] == ["crop", "color"]
    assert resolve_spec({"name": "d", "from_sweep": {"csv": str(csv), "where": {"model.loss": "dcl"}}})["path"] == "b.ckpt"


def test_run_dir_spec_uses_the_selected_checkpoint(tmp_path):
    import json
    from src.registry import resolve_spec
    (tmp_path / "metrics.json").write_text(json.dumps({"metrics": {"selected_ckpt": "x/ckpt/best.ckpt"}}))
    assert resolve_spec({"name": "m", "run_dir": str(tmp_path)})["path"] == "x/ckpt/best.ckpt"


# ----------------------------------------------------------------------------- shared with Part A
def test_splits_disjoint_balanced_and_cached():
    d = {"cache_dir": "x", "train_per_class": 5, "val_per_class": 3, "test_per_class": 2}
    s = tiny_splits(d)
    assert len(s["X_train"]) == 5 * NUM_CLASSES and len(s["X_val"]) == 3 * NUM_CLASSES
    assert torch.bincount(s["y_train"]).unique().tolist() == [5]
    assert tiny_splits(dict(d)) is s


def test_knn_perfect_on_separable_features():
    protos = torch.eye(5).repeat_interleave(10, 0)
    y = torch.arange(5).repeat_interleave(10)
    assert topk_acc(knn_scores(protos, y, protos + 0.01 * torch.randn_like(protos), 5, k=5), y)["top1"] == 100.0


def test_label_subsets_nested_and_round_half_up():
    from src.tasks import label_subsets
    y = torch.arange(200).repeat_interleave(450)
    sub = label_subsets(y, 200, [0.01, 0.1, 1.0])
    assert [len(sub[f]) for f in (0.01, 0.1, 1.0)] == [1000, 9000, 90000]
    assert set(sub[0.01]) <= set(sub[0.1]) <= set(sub[1.0])


def test_run_protocol_selects_probe_on_validation_before_test(monkeypatch):
    import src.tasks as tasks
    events = []
    ds = {"num_classes": 2, "y_train": torch.tensor([0, 1]), "y_val": torch.tensor([0, 1]), "y_test": torch.tensor([0, 1])}

    def fake_fit(train_f, train_y, num_classes, **kw):
        events.append(("fit", kw["lr"]))
        return {"lr": kw["lr"]}

    def fake_eval(bundle, features, labels):
        if labels is ds["y_val"]:
            events.append(("val", bundle["lr"]))
            return {"top1": 70.0 if bundle["lr"] == 0.003 else 60.0, "top5": 90.0}
        events.append(("test", bundle["lr"]))
        return {"top1": 55.0, "top5": 85.0}

    def fake_feats(encoder, dataset, splits, cache_file):
        events.append(("extract", tuple(splits)))
        return {"test": torch.zeros(2, 4)}

    monkeypatch.setattr(tasks, "fit_linear_probe", fake_fit)
    monkeypatch.setattr(tasks, "evaluate_linear_probe", fake_eval)
    monkeypatch.setattr(tasks, "_feats", fake_feats)
    monkeypatch.setattr(tasks, "knn_scores", lambda *a, **k: torch.zeros(2, 2))
    monkeypatch.setattr(tasks, "topk_acc", lambda s, l: {"top1": 50.0, "top5": 80.0})
    monkeypatch.setattr(tasks, "_free", lambda: None)
    res = tasks.run_protocol({"train": torch.zeros(2, 4), "val": torch.zeros(2, 4)}, ds, "test",
                             {"probe": {"lr_grid": [0.001, 0.003]}}, encoder=object(), cache_file=Path("unused.pt"))
    assert res["probe_lr"] == 0.003
    assert events.index(("val", 0.003)) < events.index(("extract", ("test",))) < [e[0] for e in events].index("test")
    assert sum(e[0] == "test" for e in events) == 1


def test_final_test_configs_extend_validation_configs():
    """Every *_test.yaml must only switch to the test split (+ out_dir, + re-use of the val-selected fine-tuned models)."""
    os.chdir(PROJECT)
    for f in sorted((PROJECT / "configs").glob("*_test.yaml")):
        val = load_config(PROJECT / "configs" / f.name.replace("_test.yaml", ".yaml"))
        test = load_config(f)
        assert test["split"] == "test" and val.get("split", "val") == "val"
        diff = {k for k in set(val) | set(test) if val.get(k) != test.get(k)}
        assert diff <= {"split", "out_dir", "reuse_selected_from"}, (f.name, diff)


def test_every_config_loads_and_names_a_task():
    os.chdir(PROJECT)
    for f in sorted((PROJECT / "configs").glob("*.yaml")):
        assert load_config(f).get("task"), f.name


def test_local_train_entrypoint_exposes_config_smoke_and_overrides():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, str(PROJECT / "train.py"), "--help"], cwd=PROJECT, text=True,
                       capture_output=True, check=True)
    assert "--config" in r.stdout and "--set" in r.stdout and "--smoke" in r.stdout
