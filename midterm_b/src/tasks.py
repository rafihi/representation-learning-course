"""All runnable Part-B tasks. `train.py --config X.yaml` reads `task:` and dispatches to a function below.

pretrain        train one SimCLR model (checkpoint + TensorBoard + metrics.json with val k-NN, val linear probe,
                alignment, uniformity and the z_hat std collapse check)
sweep           many pretrain runs: explicit trials (B1 losses), best-per-group re-runs (B1 batch size),
                aug_grid = every augmentation alone + every pair (B2); resumable, writes results.csv
augsearch       B2: greedy forward selection from the best pair (add one augmentation per round while val k-NN improves)
analyze_losses  B1: alignment-uniformity figure, Spearman vs linear probe, batch-size sensitivity
analyze_augs    B2: augmentation heatmaps, ranked recipes, best recipe, example views
evaluate        frozen protocol (k-NN + linear probe) on Tiny-ImageNet and the transfer dataset (+ contrastive stats)
finetune        fine-tune all weights with 1/10/100 % of the labels (same protocol as Part A)
"""
import copy
import gc
import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import torch
from lightning.pytorch.callbacks import ModelCheckpoint

from . import plots
from .augment import ORDER, SIMCLR_DEFAULT, Augment, canonical, recipe_name
from .callbacks import KeepBestState, KNNMonitor, PeriodicLastCheckpoint
from .classifier import Classifier
from .common import apply_smoke, deep_update, load_config, load_json, save_json, set_by_path
from .data import TinyImageNetDM, get_dataset, make_loader, tiny_splits
from .evaluation import (DEVICE, USE_AMP, bootstrap_ci, correct_top1, evaluate_linear_probe, extract_features,
                         fit_linear_probe, knn_scores, paired_bootstrap, topk_acc)
from .registry import (apply_from_sweep, best_row, build_module, encoder_fingerprint, load_encoder, load_simclr,
                       parse_cell, resolve_spec)
from .simclr import contrastive_stats


# ----------------------------------------------------------------------------- helpers
def _knn_kw(cfg):
    k = cfg.get("knn", {})
    return {"k": k.get("k", 20), "T": k.get("T", 0.1), "weight": k.get("weight", "exp")}


def _precision(cfg):
    return cfg.get("trainer", {}).get("precision", "16-mixed") if torch.cuda.is_available() else 32


def _logger(cfg, out):
    kind = cfg.get("logging", {}).get("logger", "tensorboard")
    if kind == "wandb":
        from lightning.pytorch.loggers import WandbLogger
        return WandbLogger(project=cfg["logging"].get("project", "ssl-midterm-b"), name=Path(out).name, save_dir=str(out))
    if kind == "tensorboard":
        from lightning.pytorch.loggers import TensorBoardLogger
        return TensorBoardLogger(save_dir=str(out), name="tb", version="")
    return False


def _safe_save(obj, path):
    """torch.save to a temporary file, then rename: an interrupted write never leaves a half-written file behind."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _try_load(path):
    """torch.load, or None if the file is missing or unreadable (e.g. cut off by a disconnect)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except FileNotFoundError:
        return None
    except Exception as e:                                                    # corrupt / truncated file
        print(f"[warn] could not read {path} ({type(e).__name__}: {e}); it will be recomputed", flush=True)
        return None


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _hash(obj, n=10) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


def _print_df(df):
    with pd.option_context("display.float_format", "{:.4g}".format, "display.width", 250, "display.max_columns", 40):
        print(df.to_string())


def _data_key(cfg, dn):
    d = cfg.get("data", {})
    key = {k: d.get(k) for k in ("train_per_class", "val_per_class", "test_per_class")}
    if dn != "tiny":
        key["transfer"] = cfg.get("transfer", {})
    return _hash(key, 8)


def _cell(v):
    """How a trial value is written to results.csv (lists as their repr, read back with registry.parse_cell)."""
    return str(list(v)) if isinstance(v, (list, tuple)) else v


# ----------------------------------------------------------------------------- pretrain
def _run_signature(cfg):
    """The settings that define a pre-training run. A finished/started run is only reused if these match."""
    d, t = cfg.get("data", {}), cfg.get("trainer", {})
    return {"model": cfg.get("model"), "aug": cfg.get("aug"),
            "data": {k: d.get(k) for k in ("train_per_class", "val_per_class", "batch_size")},
            "max_epochs": t.get("max_epochs"), "seed": cfg.get("seed", 0)}


def _check_same_run(cfg, old_sig, where):
    new_sig = _run_signature(cfg)
    if old_sig != new_sig and not cfg.get("allow_config_change", False):
        raise RuntimeError(
            f"{where} was produced with different settings than the current config.\n"
            f"  stored : {old_sig}\n  current: {new_sig}\n"
            f"Use a new out_dir, delete '{cfg['out_dir']}', or pass --set allow_config_change=true if intended.")


def _probe_val(f_tr, y_tr, f_va, y_va, ncls, cfg):
    """Validation linear probe used inside sweeps: ONE fixed recipe for every trial (no per-trial lr choice)."""
    p = cfg.get("sweep_probe", {})
    b = fit_linear_probe(f_tr, y_tr, ncls, epochs=2 if cfg.get("smoke") else p.get("epochs", 50),
                         lr=p.get("lr", 1e-3), wd=p.get("wd", 1e-4), seed=cfg.get("seed", 0))
    return evaluate_linear_probe(b, f_va, y_va)


def pretrain(cfg):
    cfg = apply_from_sweep(cfg)
    cfg.pop("from_sweep", None)
    cfg.setdefault("aug", {})
    cfg["aug"]["ops"] = canonical(cfg["aug"].get("ops", SIMCLR_DEFAULT))
    out = Path(cfg["out_dir"])
    mpath, ckpt_dir = out / "metrics.json", out / "ckpt"
    last = ckpt_dir / "last.ckpt"
    if cfg.get("skip_if_done", True) and mpath.exists():
        old = load_json(mpath)
        _check_same_run(cfg, _run_signature(old["cfg"]), str(mpath))
        print(f"[skip] {out} already finished")
        return old["metrics"]
    other = Path(cfg["same_as"]) / "metrics.json" if cfg.get("same_as") else None
    if other is not None and other.exists() and _run_signature(load_json(other)["cfg"]) == _run_signature(cfg):
        # e.g. the final run with the SimCLR default recipe when the best recipe IS the default: no second training.
        old = load_json(other)
        out.mkdir(parents=True, exist_ok=True)
        save_json({"cfg": cfg, "metrics": {**old["metrics"], "same_as": str(other.parent)}}, mpath)
        print(f"[skip] {out}: identical settings to {other.parent}; its checkpoint is re-used", flush=True)
        return old["metrics"]
    ck = _try_load(last) if cfg.get("resume", True) and last.exists() else None
    resume = ck is not None
    if resume:                                                                # never resume a run with other settings
        hp = ck.get("hyper_parameters", {})
        print(f"[pretrain] {out.name}: resuming from {last} (finished epochs: {ck.get('epoch', -1) + 1})", flush=True)
        del ck
        want = {**{k: v for k, v in cfg["model"].items() if k != "name"}, "aug": cfg["aug"],
                "batch_size": cfg["data"]["batch_size"]}
        have = {k: hp.get(k) for k in want}
        if have != want and not cfg.get("allow_config_change", False):
            raise RuntimeError(f"{last} has hyper-parameters {have} but the config asks for {want}. "
                               f"Use a new out_dir or delete the old run.")
    out.mkdir(parents=True, exist_ok=True)
    L.seed_everything(cfg.get("seed", 0), workers=True)
    dm = TinyImageNetDM(cfg["data"])
    dm.setup()
    s = dm.s
    model = build_module(cfg)
    t = cfg.get("trainer", {})
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # As required by the assignment: ModelCheckpoint(save_last=True) saves ckpt/last.ckpt to Drive. In Lightning >= 2.6
    # it does so only when training ends, so PeriodicLastCheckpoint also writes it every `ckpt_every` epochs: after a
    # disconnect the run resumes from there with trainer.fit(..., ckpt_path=last.ckpt).
    # enable_version_counter=False: the final save must OVERWRITE last.ckpt (not write last-v1.ckpt next to it).
    cbs = [ModelCheckpoint(dirpath=str(ckpt_dir), save_last=True, save_top_k=0, save_on_train_epoch_end=True,
                           enable_version_counter=False),
           PeriodicLastCheckpoint(ckpt_dir, t.get("ckpt_every", 1))]
    best_cb = None
    if t.get("select_best_knn", False):
        if t.get("knn_every", 5) != 1:
            raise ValueError("select_best_knn needs trainer.knn_every: 1 (k-NN must be measured every epoch)")
        best_cb = ModelCheckpoint(dirpath=str(ckpt_dir), filename="best", monitor="val_knn_top1", mode="max",
                                  save_top_k=1, save_on_train_epoch_end=True, enable_version_counter=False)
        cbs.append(best_cb)
    if t.get("knn_every", 5) > 0:
        cbs.append(KNNMonitor(s["X_train"], s["y_train"], s["X_val"], s["y_val"], s["num_classes"],
                              t.get("knn_every", 5), **_knn_kw(cfg)))
    trainer = L.Trainer(max_epochs=t["max_epochs"], accelerator="auto", devices=1, precision=_precision(cfg),
                        logger=_logger(cfg, out), callbacks=cbs, log_every_n_steps=20,
                        limit_val_batches=t.get("limit_val_batches", 1.0),
                        enable_progress_bar=t.get("progress", False), enable_model_summary=False)
    print(f"[pretrain] {out.name}: loss={cfg['model'].get('loss')} tau={cfg['model'].get('temperature')} "
          f"lam={cfg['model'].get('lam')} aug={recipe_name(cfg['aug']['ops'])} batch={cfg['data']['batch_size']} "
          f"epochs={t['max_epochs']} lr_eff={model.effective_lr():.2e}", flush=True)
    t0 = time.time()
    trainer.fit(model, datamodule=dm, ckpt_path=str(last) if resume else None)
    seconds = time.time() - t0

    metrics = {"selected_ckpt": str(last), "train_seconds": round(seconds, 1),
               "sec_per_epoch": round(seconds / max(1, t["max_epochs"]), 1) if not resume else None}
    if best_cb is not None:                                                   # report the SELECTED (best val k-NN) epoch
        best_path = Path(best_cb.best_model_path) if best_cb.best_model_path else ckpt_dir / "best.ckpt"
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        metrics.update(best_epoch=int(ck["epoch"]) + 1, selected_ckpt=str(best_path))
        print(f"[best] {out.name}: epoch {metrics['best_epoch']} has the best validation k-NN", flush=True)

    # Validation metrics of the selected weights (the memory bank / probe training set = this run's train split).
    f_tr, f_va = extract_features(model.encoder, s["X_train"]), extract_features(model.encoder, s["X_val"])
    knn = topk_acc(knn_scores(f_tr, s["y_train"], f_va, s["num_classes"], **_knn_kw(cfg)), s["y_val"])
    lin = _probe_val(f_tr, s["y_train"], f_va, s["y_val"], s["num_classes"], cfg)
    stats = contrastive_stats(model, s["X_val"], n_max=cfg.get("stats_n", 10000))
    metrics.update(knn_top1=knn["top1"], knn_top5=knn["top5"], lin_top1=lin["top1"], lin_top5=lin["top5"], **stats)
    torch.manual_seed(0)                                                      # example views of this recipe (report figure)
    x = s["X_val"][:8].float().to(model.device) / 255
    plots.views_grid(x.cpu(), [("view 1", model.augment(x).cpu()), ("view 2", model.augment(x).cpu())],
                     out / "views.png", f"{recipe_name(cfg['aug']['ops'])}")
    save_json({"cfg": cfg, "metrics": metrics}, mpath)
    print(f"[done] {out.name}: " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                             for k, v in metrics.items()), flush=True)
    return metrics


# ----------------------------------------------------------------------------- sweep
def _sample(spec, rng):
    if "choice" in spec:
        return rng.choice(spec["choice"])
    if "uniform" in spec:
        return rng.uniform(*spec["uniform"])
    if "loguniform" in spec:
        a, b = spec["loguniform"]
        return 10 ** rng.uniform(math.log10(a), math.log10(b))
    raise ValueError(f"bad search-space entry {spec}")


def aug_grid_trials(pool, include_none=True, include_default=True):
    """B2 minimum design: every augmentation alone + every unordered pair (+ no augmentation, + SimCLR default)."""
    pool = canonical(pool)
    recipes = ([[]] if include_none else []) + [[o] for o in pool] + [list(p) for p in itertools.combinations(pool, 2)]
    if include_default and canonical(SIMCLR_DEFAULT) not in [canonical(r) for r in recipes]:
        recipes.append(list(SIMCLR_DEFAULT))
    return [{"aug.ops": canonical(r), "_tag": recipe_name(r)} for r in recipes]


def build_trials(cfg):
    mode = cfg["mode"]
    if mode == "trials":
        trials = [dict(t) for t in cfg["trials"]]
    elif mode == "grid":
        keys = list(cfg["grid"])
        trials = [dict(zip(keys, v)) for v in itertools.product(*[cfg["grid"][k] for k in keys])]
    elif mode == "random":
        import random
        rng = random.Random(cfg.get("seed", 0))
        trials = [{k: _sample(v, rng) for k, v in cfg["space"].items()} for _ in range(cfg["n_trials"])]
    elif mode == "aug_grid":
        trials = aug_grid_trials(cfg["pool"], cfg.get("include_none", True), cfg.get("include_default", True))
    elif mode == "best_per_group":
        # Re-run the best trial of each group of an earlier sweep with other settings (e.g. another batch size).
        df = pd.read_csv(cfg["source_csv"], float_precision="round_trip")
        trials = []
        for g, _ in df.groupby(cfg["group_by"], sort=False):
            row = best_row(cfg["source_csv"], {cfg["group_by"]: g})
            tr = {}
            for k in cfg["keys"]:
                v = parse_cell(row[k])
                if not (isinstance(v, float) and v != v):
                    tr[k] = v
            tr["_tag"] = str(g)
            trials.append(tr)
    else:
        raise ValueError(f"unknown sweep mode '{mode}'")
    return trials[: cfg.get("smoke_trials", 1)] if cfg.get("smoke") else trials


def _sweep_base(cfg):
    """Base config of a sweep: base_config + base_overrides + (optionally) hyper-parameters from an earlier sweep."""
    base = deep_update(load_config(cfg["base_config"]), cfg.get("base_overrides", {}))
    if cfg.get("from_sweep"):
        base["from_sweep"] = cfg["from_sweep"]
        base = apply_from_sweep(base)
        base.pop("from_sweep", None)
    if cfg.get("smoke"):
        apply_smoke(base)
    base["seed"] = cfg.get("seed", base.get("seed", 0))
    return base


def _trial_row(i, tag, ov, m, out_dir):
    return {"trial": i, "tag": tag, **{k: _cell(v) for k, v in ov.items()}, **m, "out_dir": str(out_dir)}


def sweep(cfg):
    base = _sweep_base(cfg)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, ov in enumerate(build_trials(cfg)):
        ov = dict(ov)
        tag = ov.pop("_tag", None)
        t = copy.deepcopy(base)
        for k, v in ov.items():
            set_by_path(t, k, v)
        t["out_dir"] = str(out / (f"trial_{i:02d}" + (f"_{tag}" if tag else "")))
        m = pretrain(t)                                                       # resumable: finished trials are skipped
        # Record every searched value AND the values it was run with (e.g. the loss of a best_per_group re-run).
        rec = {**ov, "model.loss": t["model"].get("loss"), "model.temperature": t["model"].get("temperature"),
               "model.lam": t["model"].get("lam"), "aug.ops": t["aug"]["ops"], "data.batch_size": t["data"]["batch_size"]}
        rows.append(_trial_row(i, tag if tag is not None else str(i), rec, m, t["out_dir"]))
        pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
        _free()
    df = pd.DataFrame(rows)
    best = df.loc[df["knn_top1"].idxmax()]
    print(f"\nBEST TRIAL BY VALIDATION k-NN: {best['tag']} | knn_top1 = {best['knn_top1']:.2f} | "
          f"lin_top1 = {best['lin_top1']:.2f}", flush=True)
    _print_df(df[[c for c in ["trial", "tag", "model.loss", "model.temperature", "model.lam", "data.batch_size",
                              "knn_top1", "lin_top1", "align", "uniform", "z_std", "sec_per_epoch"] if c in df]])
    return df


# ----------------------------------------------------------------------------- augsearch (B2 greedy)
def augsearch(cfg):
    """Greedy forward selection: start from the best single/pair of the aug_grid sweep (by validation k-NN), then each
    round tries adding every remaining augmentation and keeps the best one, while validation k-NN improves.
    A recipe already trained in the grid (e.g. the SimCLR default) is re-used, not re-trained."""
    grid = pd.read_csv(cfg["grid_csv"], float_precision="round_trip")
    grid["ops"] = grid["aug.ops"].map(parse_cell)
    grid["n_ops"] = grid["ops"].map(len)
    pool = canonical(cfg.get("pool", ORDER))
    start_pool = grid[grid["n_ops"] == 2] if (grid["n_ops"] == 2).any() else grid[grid["n_ops"] >= 1]
    start = start_pool.loc[start_pool["knn_top1"].idxmax()]
    current, score = list(start["ops"]), float(start["knn_top1"])
    print(f"[augsearch] start from {recipe_name(current)} (val k-NN {score:.2f})", flush=True)
    known = {recipe_name(r["ops"]): r for _, r in grid.iterrows()}
    base = _sweep_base(cfg)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    rows, path = [], [{"round": 0, "recipe": recipe_name(current), "knn_top1": score}]
    for rnd in range(1, (1 if cfg.get("smoke") else cfg.get("max_rounds", len(pool))) + 1):
        cands = [canonical(current + [o]) for o in pool if o not in current]
        if cfg.get("smoke"):
            cands = cands[:2]
        if not cands:
            break
        results = []
        for ops in cands:
            name = recipe_name(ops)
            if name in known:                                                 # trained in the grid already
                r = known[name]
                m = {k: r[k] for k in r.index if k not in ("trial", "tag", "ops", "n_ops", "aug.ops", "out_dir")}
                out_dir = r["out_dir"]
                print(f"[augsearch] round {rnd}: {name} re-used from the grid (val k-NN {m['knn_top1']:.2f})", flush=True)
            else:
                t = copy.deepcopy(base)
                t["aug"]["ops"] = ops
                out_dir = str(out / f"r{rnd}_{name}")
                t["out_dir"] = out_dir
                m = pretrain(t)
            results.append((float(m["knn_top1"]), ops))
            rows.append({"round": rnd, "tag": name, "aug.ops": str(ops), **m, "out_dir": out_dir})
            pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
            _free()
        best_score, best_ops = max(results, key=lambda r: r[0])
        gain = best_score - score
        print(f"[augsearch] round {rnd}: best {recipe_name(best_ops)} {best_score:.2f} (gain {gain:+.2f})", flush=True)
        if gain <= cfg.get("min_gain", 0.0):
            break
        current, score = best_ops, best_score
        path.append({"round": rnd, "recipe": recipe_name(current), "knn_top1": score})
    save_json({"path": path, "final": recipe_name(current), "final_knn_top1": score}, out / "path.json")
    print(f"[augsearch] final recipe: {recipe_name(current)} (val k-NN {score:.2f})", flush=True)
    return path


# ----------------------------------------------------------------------------- analyses
def analyze_losses(cfg):
    """B1: table of every loss trial, alignment-uniformity figure, batch-size sensitivity of each loss."""
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(cfg["losses_csv"], float_precision="round_trip")
    df["z_std_ratio"] = df["z_std"] / df["z_std_ref"]
    cols = ["tag", "model.loss", "model.temperature", "model.lam", "knn_top1", "lin_top1", "align", "uniform",
            "z_std", "z_std_ratio", "sec_per_epoch"]
    df[[c for c in cols if c in df]].to_csv(out / "b1_table.csv", index=False)
    summary = {"align_uniform": plots.align_uniform(df, out / "align_uniform.png")}
    best = {lo: g.loc[g["knn_top1"].idxmax()] for lo, g in df.groupby("model.loss")}
    summary["best_per_loss"] = {lo: {"tag": r["tag"], "knn_top1": float(r["knn_top1"]), "lin_top1": float(r["lin_top1"])}
                                for lo, r in best.items()}
    bpath = Path(cfg.get("batch_csv", ""))
    if cfg.get("batch_csv") and bpath.exists():
        small = pd.read_csv(bpath, float_precision="round_trip")
        rows, both = [], []
        for _, r in small.iterrows():
            lo = r["model.loss"]
            if lo not in best:
                continue
            b = best[lo]
            both += [b.to_dict(), r.to_dict()]
            rows.append({"loss": lo, "batch_big": int(b["data.batch_size"]), "batch_small": int(r["data.batch_size"]),
                         "knn_big": b["knn_top1"], "knn_small": r["knn_top1"], "knn_drop": b["knn_top1"] - r["knn_top1"],
                         "knn_rel_drop_%": 100 * (b["knn_top1"] - r["knn_top1"]) / b["knn_top1"],
                         "lin_big": b["lin_top1"], "lin_small": r["lin_top1"], "lin_drop": b["lin_top1"] - r["lin_top1"],
                         "lin_rel_drop_%": 100 * (b["lin_top1"] - r["lin_top1"]) / b["lin_top1"]})
        bs = pd.DataFrame(rows)
        if not bs.empty:
            bs.to_csv(out / "batch_sensitivity.csv", index=False)
            plots.batch_sensitivity(pd.DataFrame(both), out / "batch_sensitivity.png")
            most = bs.loc[bs["knn_rel_drop_%"].idxmax()]
            summary["most_batch_sensitive"] = {"loss": most["loss"], "knn_rel_drop_%": float(most["knn_rel_drop_%"])}
            _print_df(bs)
    save_json(summary, out / "summary.json")
    _print_df(df[[c for c in cols if c in df]])
    print("summary:", json.dumps(summary, indent=1, default=str))
    return summary


def analyze_augs(cfg):
    """B2: heatmaps (diagonal = one augmentation alone, off-diagonal = the pair), every recipe ranked by validation
    k-NN (grid + greedy search), the best recipe, and example views of a few recipes."""
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    grid = pd.read_csv(cfg["grid_csv"], float_precision="round_trip")
    grid["source"] = "grid"
    frames = [grid]
    gpath = Path(cfg.get("greedy_csv", ""))
    if cfg.get("greedy_csv") and gpath.exists():
        greedy = pd.read_csv(gpath, float_precision="round_trip")
        greedy["source"] = "greedy round " + greedy["round"].astype(str)
        frames.append(greedy)
    allr = pd.concat(frames, ignore_index=True)
    allr["ops"] = allr["aug.ops"].map(parse_cell)
    allr["recipe"] = allr["ops"].map(recipe_name)
    allr = allr.drop_duplicates("recipe", keep="first").sort_values("knn_top1", ascending=False)
    keep = ["recipe", "aug.ops", "knn_top1", "lin_top1", "align", "uniform", "z_std", "source", "selected_ckpt"]
    allr[[c for c in keep if c in allr]].to_csv(out / "recipes_ranked.csv", index=False)

    pool = canonical(cfg.get("pool", ORDER))
    by = {r["recipe"]: r for _, r in allr.iterrows()}
    best = allr.iloc[0]
    extra = []
    for name in ("none", recipe_name(SIMCLR_DEFAULT)):
        if name in by:
            extra.append(f"{'no augmentation' if name == 'none' else 'SimCLR default'}: {by[name]['knn_top1']:.1f}")
    extra.append(f"best: {best['recipe']} {best['knn_top1']:.1f}")
    for metric, label in [("knn_top1", "validation k-NN top-1 (%)"), ("lin_top1", "validation linear probe top-1 (%)")]:
        mat = np.full((len(pool), len(pool)), np.nan)
        for i, a in enumerate(pool):
            for j, b in enumerate(pool):
                name = recipe_name([a] if a == b else [a, b])
                if name in by:
                    mat[i, j] = by[name][metric]
        plots.aug_heatmap(mat, pool, out / f"aug_heatmap_{metric.split('_')[0]}.png",
                          f"B2 augmentation ablation (NT-Xent, proxy): {label}", " | ".join(extra))
    save_json({"best_recipe": best["recipe"], "ops": parse_cell(best["aug.ops"]), "knn_top1": float(best["knn_top1"]),
               "lin_top1": float(best["lin_top1"]), "source": best["source"]}, out / "best_recipe.json")

    # Example views: original + two views for the SimCLR default, the best recipe and each single augmentation.
    s = tiny_splits(cfg["data"])
    torch.manual_seed(0)
    x = s["X_val"][torch.linspace(0, len(s["X_val"]) - 1, 8).long()].float() / 255
    recipes = [list(SIMCLR_DEFAULT), parse_cell(best["aug.ops"])] + [[o] for o in pool]
    views = []
    for ops in recipes:
        a = Augment(ops)
        views.append((recipe_name(ops), a(x)))
    plots.views_grid(x, views, out / "aug_examples.png", "One random view per recipe (rows)")
    _print_df(allr[[c for c in ["recipe", "knn_top1", "lin_top1", "align", "uniform", "source"] if c in allr]])
    print(f"BEST RECIPE (val k-NN): {best['recipe']} = {best['knn_top1']:.2f}", flush=True)
    return allr


# ----------------------------------------------------------------------------- evaluate (frozen protocol)
def _resolve_models(cfg):
    cfg["models"] = [resolve_spec(s) for s in cfg["models"]]
    return cfg


def _feats(enc, ds, splits, cache_file):
    """Extract/cache only the requested split(s): the test features are created only after validation-only choices."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    result = {}
    for sp in splits:
        split_file = cache_file.with_name(f"{cache_file.stem}__{sp}.pt")
        result[sp] = _try_load(split_file) if split_file.exists() else None
        if result[sp] is None:
            result[sp] = extract_features(enc, ds[f"X_{sp}"])
            _safe_save(result[sp], split_file)
    return result


def run_protocol(feats, ds, split, cfg, encoder=None, cache_file=None):
    """Frozen protocol (as Part A): probe lr chosen on validation; test features extracted only after that choice."""
    ncls, p = ds["num_classes"], cfg.get("probe", {})
    best = None
    for lr in p.get("lr_grid", [1e-3]):
        bundle = fit_linear_probe(feats["train"], ds["y_train"], ncls, epochs=2 if cfg.get("smoke") else p.get("epochs", 100),
                                  lr=lr, wd=p.get("wd", 1e-4), seed=cfg.get("seed", 0))
        val_result = evaluate_linear_probe(bundle, feats["val"], ds["y_val"])
        if best is None or val_result["top1"] > best["val"]["top1"]:
            best = {"bundle": bundle, "val": val_result, "lr": lr}
        del bundle
        _free()
    if split == "test":
        if encoder is None or cache_file is None:
            raise ValueError("Test evaluation requires encoder and feature cache path.")
        target_feats, target_labels = _feats(encoder, ds, ["test"], cache_file)["test"], ds["y_test"]
    elif split == "val":
        target_feats, target_labels = feats["val"], ds["y_val"]
    else:
        raise ValueError(f"Unsupported evaluation split: {split!r}")
    knn_s = knn_scores(feats["train"], ds["y_train"], target_feats, ncls, **_knn_kw(cfg))
    knn = topk_acc(knn_s, target_labels)
    lin = best["val"] if split == "val" else evaluate_linear_probe(best["bundle"], target_feats, target_labels)
    return {"knn_top1": knn["top1"], "knn_top5": knn["top5"], "lin_top1": lin["top1"], "lin_top5": lin["top5"],
            "probe_lr": best["lr"], "knn_correct": correct_top1(knn_s, target_labels), "lin_correct": lin.get("correct")}


def _pairwise(correct, extra_cols, n_boot=1000):
    rows = []
    for a, b in itertools.permutations(list(correct), 2):
        if correct[a] is None or correct[b] is None:
            continue
        rows.append({**extra_cols, "model_a": a, "model_b": b, **paired_bootstrap(correct[a], correct[b], n_boot)})
    return rows


def evaluate(cfg):
    cfg = _resolve_models(cfg)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    feat_dir = Path(cfg.get("features_dir", out / "features"))
    split = cfg.get("split", "val")
    n_boot = 100 if cfg.get("smoke") else cfg.get("n_boot", 1000)
    if split == "test":
        print("!!! evaluating on the TEST split: use this only for final numbers !!!")
    rows, correct = [], {}
    for spec in cfg["models"]:
        fp = encoder_fingerprint(spec)
        enc = load_encoder(spec)
        row = {"model": spec["name"], "encoder_id": fp, "path": spec.get("path", "")}
        if cfg.get("contrastive_stats", True) and spec.get("type", "ckpt") == "ckpt":
            # Alignment / uniformity / z_hat std are properties of the trained model: always on VALIDATION images.
            module = load_simclr(spec)
            row.update({f"val_{k}": v for k, v in
                        contrastive_stats(module, tiny_splits(cfg["data"])["X_val"], n_max=cfg.get("stats_n", 10000)).items()})
            row.update({"loss": module.hparams.loss, "temperature": module.hparams.temperature,
                        "lam": module.hparams.lam, "recipe": recipe_name(module.hparams.aug.get("ops", []))})
            del module
        for dn in cfg.get("datasets", ["tiny", "transfer"]):
            ds = get_dataset(dn, cfg)
            cache = feat_dir / f"{spec['name']}__{fp}__{ds['name']}__{_data_key(cfg, dn)}.pt"
            feats = _feats(enc, ds, ["train", "val"], cache)
            res = run_protocol(feats, ds, split, cfg, encoder=enc, cache_file=cache)
            for m in ("knn", "lin"):
                c = res.pop(f"{m}_correct")
                correct.setdefault((ds["name"], m), {})[spec["name"]] = c
                if c is not None:
                    lo, hi = bootstrap_ci(c, n_boot)
                    res[f"{m}_top1_ci_lo"], res[f"{m}_top1_ci_hi"] = lo, hi
            row.update({f"{ds['name']}_{k}": v for k, v in res.items()})
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
        del enc
        _free()
    df = pd.DataFrame(rows)
    pair_rows = []
    for (dsn, method), c in correct.items():
        pair_rows += _pairwise(c, {"dataset": dsn, "method": method, "split": split}, n_boot)
    pd.DataFrame(pair_rows).to_csv(out / "paired_bootstrap.csv", index=False)
    _print_df(df)
    print(f"paired differences with 95% CIs: {out / 'paired_bootstrap.csv'}")
    return df


# ----------------------------------------------------------------------------- finetune (same protocol as Part A)
def label_subsets(y, num_classes, fractions, seed=0):
    """Class-balanced, NESTED subsets, identical for every model. floor(f * n_c + 0.5) per class (round half UP):
    with 450 images/class 1% -> 5/class, 10% -> 45, 100% -> 450."""
    rng = np.random.RandomState(seed)
    y = y.numpy() if torch.is_tensor(y) else np.asarray(y)
    perm = {c: rng.permutation(np.where(y == c)[0]) for c in range(num_classes)}
    return {f: np.concatenate([perm[c][:max(1, int(math.floor(f * len(perm[c]) + 0.5)))] for c in range(num_classes)])
            for f in fractions}


def ft_schedule(n_train, ft, smoke=False):
    """Steps = `epochs` passes over the labelled subset, clipped to [min_steps, max_steps]; validation n_evals times."""
    if smoke:
        return 2, 1
    bs = ft.get("batch_size", 128)
    if ft.get("steps"):
        steps = int(ft["steps"])
    else:
        steps = math.ceil(ft.get("epochs", 30) * n_train / bs)
        steps = int(min(max(steps, ft.get("min_steps", 500)), ft.get("max_steps", 5000)))
    eval_every = max(1, math.ceil(steps / ft.get("n_evals", 10)))
    return eval_every * math.ceil(steps / eval_every), eval_every


@torch.no_grad()
def _eval_clf(model, X, y, bs=512):
    model = model.to(DEVICE).eval()
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
            out.append(model(X[i:i + bs].to(DEVICE).float() / 255).float().cpu())
    scores = torch.cat(out)
    return {**topk_acc(scores, y), "correct": correct_top1(scores, y)}


def _make_clf(enc0, ncls, lr, ft, steps):
    return Classifier(copy.deepcopy(enc0), ncls, lr=lr, wd=ft.get("wd", 5e-4), total_steps=steps,
                      warmup_frac=ft.get("warmup_frac", 0.05), crop_pad=ft.get("crop_pad", 4))


def _fine_tune_one(enc0, X, y, Xv, yv, ncls, steps, eval_every, lr, ft, seed):
    L.seed_everything(seed, workers=True)
    model = _make_clf(enc0, ncls, lr, ft, steps)
    keep = KeepBestState("val_top1")
    bs = ft.get("batch_size", 128)
    trainer = L.Trainer(max_steps=steps, max_epochs=-1, accelerator="auto", devices=1,
                        precision=32 if not USE_AMP else "16-mixed",
                        val_check_interval=eval_every, check_val_every_n_epoch=None, num_sanity_val_steps=0,
                        callbacks=[keep], logger=False, enable_checkpointing=False, enable_progress_bar=False,
                        enable_model_summary=False, log_every_n_steps=1)
    trainer.fit(model, train_dataloaders=make_loader(X, y, bs, shuffle=True, drop_last=len(X) > bs),
                val_dataloaders=make_loader(Xv, yv, 512, shuffle=False, drop_last=False))
    if keep.state is not None:
        model.load_state_dict(keep.state)
    return model, keep.best_step


def _ft_fingerprint(cfg, dn, spec, frac):
    return _hash({"ft": cfg["ft"], "seed": cfg.get("seed", 0), "data": _data_key(cfg, dn), "frac": float(frac),
                  "encoder": encoder_fingerprint(spec), "smoke": bool(cfg.get("smoke"))})


def finetune(cfg):
    cfg = _resolve_models(cfg)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    csv = out / "results.csv"
    f = cfg["ft"]
    split, fractions = cfg.get("split", "val"), cfg["fractions"]
    reuse = cfg.get("reuse_selected_from") if split == "test" else None
    n_boot = 100 if cfg.get("smoke") else cfg.get("n_boot", 1000)
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    fps = {(dn, spec["name"], float(frac)): _ft_fingerprint(cfg, dn, spec, frac)
           for dn in cfg.get("datasets", ["tiny", "transfer"]) for spec in cfg["models"] for frac in fractions}
    valid_fps = set(fps.values())
    stale = [r for r in rows if r.get("fp") not in valid_fps]
    if stale:
        print(f"[finetune] dropping {len(stale)} stale row(s) produced with other settings/checkpoints")
    rows = [r for r in rows if r.get("fp") in valid_fps]
    done = {r["fp"] for r in rows}

    for dn in cfg.get("datasets", ["tiny", "transfer"]):
        ds = get_dataset(dn, cfg)
        subsets = label_subsets(ds["y_train"], ds["num_classes"], fractions)
        for spec in cfg["models"]:
            enc0 = None
            for frac in fractions:
                fp = fps[(dn, spec["name"], float(frac))]
                tag = f"{ds['name']}__{spec['name']}__{frac}"
                if fp in done:
                    continue
                idx = subsets[frac]
                steps, eval_every = ft_schedule(len(idx), f, cfg.get("smoke"))
                if reuse:
                    # Final test: the model was already selected on VALIDATION by the val config; evaluate it once.
                    sel_path = Path(reuse) / "selected" / f"{tag}.pt"
                    if not sel_path.exists():
                        raise FileNotFoundError(f"{sel_path} missing: run the validation fine-tuning config first.")
                    sel = _try_load(sel_path)
                    if sel is None:
                        raise RuntimeError(f"{sel_path} is unreadable: delete it and re-run the validation config.")
                    if sel["fp"] != fp:
                        raise RuntimeError(f"{sel_path} was selected with other settings/checkpoint; re-run it first.")
                    best = {k: sel[k] for k in ("lr", "val", "best_step")}
                    enc0 = enc0 if enc0 is not None else load_encoder(spec)
                    model = _make_clf(enc0, ds["num_classes"], sel["lr"], f, steps)
                    model.load_state_dict(sel["state_dict"])
                else:
                    enc0 = enc0 if enc0 is not None else load_encoder(spec)
                    best, model = None, None
                    for lr in f["lr_grid"]:
                        cand, step = _fine_tune_one(enc0, ds["X_train"][idx], ds["y_train"][idx], ds["X_val"],
                                                    ds["y_val"], ds["num_classes"], steps, eval_every, lr, f,
                                                    cfg.get("seed", 0))
                        val = _eval_clf(cand, ds["X_val"], ds["y_val"])
                        print(f"  {tag} lr={lr:g}: best val top-1 {val['top1']:.2f} at step {step}/{steps}", flush=True)
                        if best is None or val["top1"] > best["val"]["top1"]:
                            best = {"val": {k: v for k, v in val.items() if k != "correct"}, "lr": lr,
                                    "best_step": step, "val_correct": val["correct"]}
                            model = cand.cpu()
                        else:
                            del cand
                        _free()
                    if split == "val":
                        (out / "selected").mkdir(exist_ok=True)
                        _safe_save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                                    "lr": best["lr"], "val": best["val"], "best_step": best["best_step"], "fp": fp},
                                   out / "selected" / f"{tag}.pt")
                if split == "test":
                    target = _eval_clf(model, ds["X_test"], ds["y_test"])            # Test is touched once
                elif split == "val":
                    target = {**best["val"], "correct": best["val_correct"]}
                else:
                    raise ValueError(f"Unsupported fine-tuning split: {split!r}")
                del model
                _free()
                lo, hi = bootstrap_ci(target["correct"], n_boot)
                (out / "predictions").mkdir(exist_ok=True)
                _safe_save({"correct": target["correct"], "fp": fp}, out / "predictions" / f"{tag}.pt")
                row = {"dataset": ds["name"], "model": spec["name"], "frac": float(frac), "n_labels": len(idx),
                       "labels_per_class": len(idx) // ds["num_classes"],
                       "top1": target["top1"], "top5": target["top5"], "top1_ci_lo": lo, "top1_ci_hi": hi,
                       "val_top1": best["val"]["top1"], "lr": best["lr"], "steps": steps,
                       "best_step": best["best_step"], "split": split, "fp": fp, "pred_file": f"{tag}.pt"}
                rows.append(row)
                done.add(fp)
                pd.DataFrame(rows).to_csv(csv, index=False)
                print(row, flush=True)

    df = pd.DataFrame(rows)
    pair_rows = []
    for (dsn, frac), g in df.groupby(["dataset", "frac"]):
        correct = {}
        for _, r in g.iterrows():
            p = out / "predictions" / str(r["pred_file"])
            pr = _try_load(p) if p.exists() else None
            if pr is not None:
                if pr["fp"] == r["fp"]:
                    correct[r["model"]] = pr["correct"]
        pair_rows += _pairwise(correct, {"dataset": dsn, "frac": frac, "split": split}, n_boot)
    pd.DataFrame(pair_rows).to_csv(out / "paired_bootstrap.csv", index=False)
    plots.label_efficiency(df, out / "label_efficiency.png")
    _print_df(df.drop(columns=["fp", "pred_file"]))
    return df


TASKS = {"pretrain": pretrain, "sweep": sweep, "augsearch": augsearch, "analyze_losses": analyze_losses,
         "analyze_augs": analyze_augs, "evaluate": evaluate, "finetune": finetune}
