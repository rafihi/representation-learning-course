# Midterm – Part B: contrastive losses and augmentations in SimCLR (Tiny-ImageNet)

Fork of the course repository (<https://github.com/SivanSchwartz/representation-learning-course>). All Part-B code lives in this
folder and builds on the course SimCLR pipeline (`lec4/`: the `SimCLR` LightningModule, `nt_xent_loss`, two-view training).
Every run is launched by `train.py` with its own YAML config:

```bash
cd midterm_b
python train.py --config configs/<name>.yaml            # override anything: --set trainer.max_epochs=40
```

* Methods are `LightningModule`s (`src/simclr.py`, `src/classifier.py`); data is the `TinyImageNetDM` `LightningDataModule` (`src/data.py`).
* `train.py` parses the config, applies `--set` overrides, calls `L.seed_everything(seed)` and dispatches to the task in `src/tasks.py`.
* Same data, splits, backbone and evaluation protocol as Part A (`../midterm_a`), so the two parts compare directly.
* **Logs and results (TensorBoard event files of every run in `runs/`, metrics and CSVs in `results/`): <https://drive.google.com/drive/folders/1v1gI_25g_BcyS9mtSr2yDUz0DMdcWGcM>**
* Datasets, checkpoints and cached features are never committed (`.gitignore`).

## 1. Setup
```bash
cd midterm_b
pip install -r requirements.txt        # same pinned versions as Part A; torch/torchvision: the CUDA build preinstalled in Colab
pip freeze > requirements.lock.txt     # exact environment of the runs (torch included) - commit this file
```
Tiny-ImageNet (HF `zh-plus/tiny-imagenet`) and CIFAR-100 (resized to 64×64) download on first use into `data.cache_dir`.
The Colab launcher points `data_cache/` to Part A's Drive cache, so nothing is downloaded twice.

**Splits** (identical to Part A). 50 images/class (10k) of the HF `train` split are **validation** and used for *all* tuning and
selection. Pre-training uses the remaining 450/class (90k); proxy runs use the first 100/class of them (20k). The official `valid`
split (10k) is the **test** set, touched only by the `*_test.yaml` configs.

## 2. Check that everything works (no downloads, no GPU)
```bash
SSL_FAKE_DATA=1 SSL_TINY_BACKBONE=1 python -m pytest -q tests     # unit tests (incl. NT-Xent == course nt_xent_loss)
SSL_TINY_BACKBONE=1 bash scripts/smoke_all.sh                       # every config below, end-to-end, on synthetic data
```

## 3. Commands that reproduce every table and figure (run in this order)

| Item | What it does | Command | Output |
|---|---|---|---|
| **B1** losses | NT-Xent, DCL, Align+Uniform in the proxy setting (30 epochs); only τ ∈ {0.05, 0.1, 0.2, 0.5} (NT-Xent, DCL) or λ ∈ {0.5, 1, 2} (Align+Uniform) varies; selection by **validation k-NN** | `python train.py --config configs/b1_losses.yaml` | `results/b1_losses/results.csv` (val k-NN, val linear probe, alignment, uniformity, ẑ std per trial) |
| B1 batch size | best trial of each loss re-run as a short run at batch **64** (vs 256) | `python train.py --config configs/b1_batch64.yaml` | `results/b1_batch64/results.csv` |
| **B1** figures | **alignment–uniformity figure**, Spearman of alignment / uniformity vs linear probe, collapse check, batch-size sensitivity | `python train.py --config configs/b1_analysis.yaml` | `results/b1_analysis/align_uniform.png`, `b1_table.csv`, `batch_sensitivity.{csv,png}`, `summary.json` |
| **B2** grid | NT-Xent (best τ of B1), 6 augmentations: none, each alone, all 15 pairs, SimCLR default (23 runs, 20 proxy epochs each) | `python train.py --config configs/b2_aug_grid.yaml` | `results/b2_aug_grid/results.csv` |
| B2 greedy | from the best pair, add the one augmentation that helps most (best 3-augmentation recipe; 20 proxy epochs) | `python train.py --config configs/b2_aug_greedy.yaml` | `results/b2_aug_greedy/results.csv`, `path.json` |
| **B2** figures | **augmentation heatmap** (as SimCLR Fig. 5), all recipes ranked, best recipe, example views | `python train.py --config configs/b2_analysis.yaml` | `results/b2_analysis/aug_heatmap_knn.png`, `aug_heatmap_lin.png`, `recipes_ranked.csv`, `best_recipe.json`, `aug_examples.png` |
| Final model | **best loss + best recipe**, full setting (90k images, 50 epochs) | `python train.py --config configs/b3_final_best.yaml` | `runs/b3_final_best/` |
| SimCLR default | same loss, full setting, **SimCLR default recipe** (re-uses the run above if the best recipe *is* the default) | `python train.py --config configs/b3_final_default.yaml` | `runs/b3_final_default/` |
| B1 table | frozen protocol (k-NN + linear probe, top-1/top-5, 95% CIs) on Tiny-ImageNet and CIFAR-100 for the best model of each loss (+ random init) and their alignment / uniformity / ẑ std | `python train.py --config configs/b4_eval_losses.yaml` | `results/b4_eval_losses/results.csv`, `paired_bootstrap.csv` |
| B2 table | frozen protocol: best recipe vs SimCLR default, Tiny-ImageNet **and transfer** (does the ranking hold?) | `python train.py --config configs/b4_eval_final.yaml` | `results/b4_eval_final/results.csv`, `paired_bootstrap.csv` |
| Fine-tuning | 1 / 10 / 100 % labels for both final models, exactly the Part A protocol; label-efficiency figure | `python train.py --config configs/b5_finetune.yaml` | `results/b5_finetune/results.csv`, `label_efficiency.png`, `paired_bootstrap.csv` |

Every later config reads the earlier choices **automatically** from the validation results (`from_sweep` / `run_dir` in the
configs); the chosen trial is printed as a `[from_sweep]` / `[model]` line.

**Final (test) numbers for the report**, after every decision has been made on validation:

| Final test item | Command | Output |
|---|---|---|
| B1 frozen protocol | `python train.py --config configs/b4_eval_losses_test.yaml` | `results/final_test/b4_eval_losses/` |
| B2 frozen protocol | `python train.py --config configs/b4_eval_final_test.yaml` | `results/final_test/b4_eval_final/` |
| Fine-tuning | `python train.py --config configs/b5_finetune_test.yaml` | `results/final_test/b5_finetune/` |

or all three: `bash scripts/run_final_test.sh`. The test configs extend the validation configs and change only `split`/`out_dir`
(+ `reuse_selected_from` for fine-tuning: the val-selected models are evaluated once, not re-trained).

**Report figures** 1, B1 and D1 are drawn from these result files by `python scripts/report_figures.py` (output: `results/report_figures/`).

Runs are **resumable** (re-run the same command after a Colab disconnect): finished runs are skipped, interrupted ones resume from
`ckpt/last.ckpt`, and a run is reused only if it was made with the same settings (explicit error otherwise). `ModelCheckpoint(save_last=True)`
writes `last.ckpt` when training ends; because Lightning 2.6 does not write it after each epoch when `save_top_k=0`,
`PeriodicLastCheckpoint` (`src/callbacks.py`) also writes it every `trainer.ckpt_every` epochs (1 in the proxy runs, 5 in the final runs).
Cached features, selected fine-tuned models and predictions are keyed by a hash of the checkpoint's content, and are written
to a temporary file and then renamed, so a file cut off by a disconnect is recomputed instead of being read.

## 4. Design decisions
* **Encoder / representation**: the Part A ResNet-18 (3×3 stride-1 stem, no max-pool); **h** = 512-d pooled output. All
  evaluation uses h. **Projection head** g: Linear(512, 512) → ReLU → Linear(512, 128), as the course SimCLR; the loss uses z = g(h)
  and the head is discarded after pre-training. Both views of a batch go through the encoder in one pass (BatchNorm sees all 2N views).
* **Losses** (`src/losses.py`, all on ẑ = z/‖z‖, computed in float32 because exp(s/τ) overflows fp16):
  * NT-Xent: ℓ_ij = −log( exp(s_ij/τ) / Σ_{k≠i} exp(s_ik/τ) ), mean over the 2N anchors. The course `nt_xent_loss`, written as a
    cross-entropy (log-sum-exp, numerically stable); a unit test checks the two agree.
  * DCL: L_i = −s_ij/τ + log Σ_{k∈N(i)} exp(s_ik/τ) — the positive is removed from the denominator.
  * Alignment + uniformity: E‖ẑ_i − ẑ_j‖² + λ log E e^{−t‖ẑ_i − ẑ_k‖²}, t = 2; as in the authors' code the uniformity term is
    computed within each view and averaged over the two views.
* **Fair comparison (B1)**: encoder, head, augmentations (SimCLR default), batch 256, 30 proxy epochs, optimiser and seed are
  identical across losses; only τ ∈ {0.05, 0.1, 0.2, 0.5} (NT-Xent, DCL) or λ ∈ {0.5, 1, 2} (Align+Uniform) changes
  (τ = 0.05 was added after the first grid because τ = 0.1, its edge, was best for both losses). Model selection =
  **validation k-NN** (same rule as Part A).
* **Optimisation**: AdamW (the course SimCLR uses Adam), lr 1e-3 at batch 256, weight decay 1e-6 (SimCLR), 5 % linear warm-up then
  cosine decay to 0, 16-bit mixed precision. For the batch-64 runs the lr is scaled by √(64/256) (square-root rule for Adam-type
  optimisers); the number of epochs is unchanged.
* **Diagnostics of every model (B1)**, on 10k validation images with the model's own augmentations: alignment E‖ẑ_i − ẑ_j‖²,
  uniformity log E e^{−2‖ẑ_i − ẑ_k‖²}, and the per-dimension std of ẑ averaged over dimensions (collapse check: ≈ 1/√128 ≈ 0.088
  when the embeddings spread over the sphere, → 0 at collapse).
* **Augmentations (B2)**, made on the GPU with new random parameters for every image (`src/augment.py`; Colab has 2 CPU cores):
  crop (random resized crop, scale 0.08–1), flip, color (jitter 0.4/0.4/0.4/0.1, p = 0.8), gray (p = 0.2), blur (σ 0.1–2, 7×7, p = 0.5),
  cutout (one square of 2–25 % of the image, mean-colour fill, p = 0.5; not in SimCLR). The SimCLR default recipe = crop + flip +
  color + gray + blur with the colour strength SimCLR uses for small images (s = 0.5). Each op keeps the same parameters in every
  recipe, so recipes differ only in which ops are present; ops are applied in a fixed order (geometric → photometric → erase), so a
  pair is one recipe and the heatmap is symmetric. Why each op is in the pool: docstring of `src/augment.py`.
* **B2 budget**: every B2 run (grid and greedy) trains 20 proxy epochs (B1: 30), the same for every recipe.
* **Beyond the minimum design**: one round of greedy forward selection from the best pair (`b2_aug_greedy.yaml`). The best recipe = the recipe
  with the highest validation k-NN among all recipes tried (grid + greedy + SimCLR default).
* **Final runs**: full setting (90k images), 50 epochs, last epoch (cosine schedule; no epoch selection), val k-NN logged every
  10 epochs. Evaluated with the Part A protocol: k-NN (cosine, k = 20, weight exp(sim/0.1)), linear probe (lr ∈ {1e-3, 3e-3} chosen
  on validation), fine-tuning 1/10/100 % (same subsets, recipe and budget as Part A), 95 % bootstrap CIs and paired differences.
* **Test hygiene**: test features are extracted only after the validation-only probe lr choice; fine-tuning test numbers evaluate
  the val-selected weights once.

## 5. Compute (measured on a Colab T4: 51 s per proxy epoch at batch 256; about 25 GPU hours in total)
| Stage | Runs | Setting |
|---|---|---|
| B1 losses + batch 64 | 11 + 3 | proxy (20k images, 30 epochs) |
| B2 grid + greedy | 23 + ≤ 4 (grid recipes are re-used) | proxy (20k images, 20 epochs) |
| Final | 2 | full (90k images, 50 epochs) |
| Evaluation + fine-tuning | 2 × 3 fractions × 2 lr × 2 datasets | as Part A |

If time is short, change the budget **for every run of a comparison alike** and say so in the report, e.g.
`--set trainer.max_epochs=20` for all proxy runs (fresh `out_dir`s), or `ft.max_steps=3000` for fine-tuning.

## 6. Layout
```
train.py                 entry point (config -> seed -> task)
configs/                 one YAML per run / table / figure (+ *_test.yaml for the final numbers)
src/                     simclr (LightningModule), losses, augment (GPU), backbone, data, evaluation, classifier,
                         tasks, plots, callbacks, registry, common
tests/  scripts/         unit tests, end-to-end smoke test, final-test runner
colab_midterm_b.ipynb    thin Colab launcher (clone, install, run train.py)
```
