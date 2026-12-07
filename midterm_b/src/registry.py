"""Build SimCLR modules from config, pick checkpoints from sweep results, load trained encoders."""
import ast
import hashlib
from pathlib import Path

import pandas as pd
import torch

from .backbone import make_encoder
from .simclr import SimCLR

MODEL_KEYS = ("loss", "temperature", "lam", "t", "proj_hidden", "proj_dim", "lr", "weight_decay", "warmup_frac",
              "ref_batch", "lr_scaling")


def build_module(cfg):
    m = dict(cfg["model"])
    name = m.pop("name", "simclr")
    if name != "simclr":
        raise ValueError(f"unknown model '{name}' (only 'simclr' in Part B)")
    unknown = set(m) - set(MODEL_KEYS)
    if unknown:
        raise ValueError(f"unknown model key(s) {sorted(unknown)}. Known: {list(MODEL_KEYS)}")
    return SimCLR(**m, batch_size=cfg["data"]["batch_size"], aug=cfg.get("aug"))


# ----------------------------------------------------------------------------- reading sweep results
def parse_cell(v):
    """CSV cells come back as strings: "['crop', 'flip']" -> list, numpy scalars -> python scalars."""
    if isinstance(v, str) and v.startswith("["):
        return ast.literal_eval(v)
    return v.item() if hasattr(v, "item") else v


def best_row(csv, where=None, metric="knn_top1"):
    """Best row of a results CSV by VALIDATION `metric`, optionally restricted to rows matching `where`."""
    csv = Path(csv)
    if not csv.exists():
        raise FileNotFoundError(f"{csv} not found: run the config that writes it first (see README).")
    df = pd.read_csv(csv, float_precision="round_trip")
    for k, v in (where or {}).items():
        df = df[df[k].astype(str) == str(v)]
    if df.empty:
        raise ValueError(f"no row of {csv} matches {where}")
    return df.loc[df[metric].idxmax()]


def apply_from_sweep(cfg):
    """`from_sweep:` (one source or a list) copies hyper-parameters of the best VALIDATION trial into the config:
        from_sweep:
          - {csv: results/b1_losses/results.csv, where: {model.loss: nt_xent}, keys: [model.temperature]}
          - {csv: results/b2_analysis/recipes_ranked.csv, keys: [aug.ops]}"""
    from .common import set_by_path
    sources = cfg.get("from_sweep") or []
    if isinstance(sources, dict):
        sources = [sources]
    for fs in sources:
        row = best_row(fs["csv"], fs.get("where"), fs.get("metric", "knn_top1"))
        chosen = {}
        for key in fs.get("keys", []):
            v = parse_cell(row[key])
            if isinstance(v, float) and v != v:                               # NaN (key unused by that loss) -> skip
                continue
            set_by_path(cfg, key, v)
            chosen[key] = v
        tag = row.get("tag", row.get("trial", "?"))
        print(f"[from_sweep] {fs['csv']} best {tag} (val {fs.get('metric', 'knn_top1')} "
              f"{float(row[fs.get('metric', 'knn_top1')]):.2f}): {chosen}", flush=True)
    return cfg


def resolve_spec(spec):
    """A model spec names its checkpoint directly (`path`), through a finished pretrain run (`run_dir`, which uses the
    checkpoint that run selected), or as the best VALIDATION trial of a sweep:
        {name: dcl, from_sweep: {csv: results/b1_losses/results.csv, where: {model.loss: dcl}}}"""
    spec = dict(spec)
    run_dir = spec.pop("run_dir", None)
    if run_dir:                                                               # the checkpoint a pretrain run selected
        mfile = Path(run_dir) / "metrics.json"
        if not mfile.exists():
            raise FileNotFoundError(f"{mfile} not found: train {run_dir} first (see README).")
        import json
        spec["path"] = json.loads(mfile.read_text())["metrics"]["selected_ckpt"]
        spec.setdefault("type", "ckpt")
    fs = spec.pop("from_sweep", None)
    if fs:
        row = best_row(fs["csv"], fs.get("where"), fs.get("metric", "knn_top1"))
        spec["path"] = str(row["selected_ckpt"])
        spec.setdefault("type", "ckpt")
        print(f"[model] {spec['name']} = {spec['path']} (val k-NN {float(row['knn_top1']):.2f})", flush=True)
    return spec


# ----------------------------------------------------------------------------- loading
_FP_CACHE = {}


def ckpt_fingerprint(path) -> str:
    """Short id of a checkpoint = hash of its CONTENT: cached features / fine-tuning results of another checkpoint are
    never reused, and the id stays the same across Colab sessions (Drive does not keep file times exactly)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"checkpoint not found: {p}. Train it first (see README).")
    st = p.stat()
    key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _FP_CACHE:
        h = hashlib.sha1()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 23), b""):
                h.update(chunk)
        _FP_CACHE[key] = h.hexdigest()[:10]
    return _FP_CACHE[key]


def encoder_fingerprint(spec) -> str:
    spec = {"type": "ckpt", **resolve_spec(spec)}
    if spec["type"] == "random":
        return f"random{spec.get('seed', 0)}"
    return ckpt_fingerprint(spec["path"])


def load_simclr(spec):
    """Full SimCLR module (encoder + head + its augmentation recipe); None for the random-init encoder."""
    spec = {"type": "ckpt", **resolve_spec(spec)}
    if spec["type"] != "ckpt":
        return None
    return SimCLR.load_from_checkpoint(spec["path"], map_location="cpu")


def load_encoder(spec):
    """{type: random, seed: 0} -> untrained ResNet-18;  {type: ckpt, path: ...} or {from_sweep: ...} -> trained."""
    spec = {"type": "ckpt", **resolve_spec(spec)}
    if spec["type"] == "random":
        torch.manual_seed(spec.get("seed", 0))
        return make_encoder()
    if spec["type"] == "ckpt":
        return SimCLR.load_from_checkpoint(spec["path"], map_location="cpu").encoder
    raise ValueError(f"unknown model type '{spec['type']}'")
