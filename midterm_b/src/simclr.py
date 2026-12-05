"""SimCLR LightningModule (B1/B2), built from the course SimCLR (lec4/model.py): two augmented views per image,
encoder f_theta -> h, projection head g_psi -> z, contrastive loss on z. Here f_theta is the Part-A ResNet-18 and the
views are made on the GPU (src/augment.py). Only the encoder is evaluated; the head is discarded after pre-training."""
import math

import lightning as L
import torch
import torch.nn.functional as F
import torchvision

from .augment import SIMCLR_DEFAULT, Augment, recipe_name
from .backbone import make_encoder, make_projector
from .losses import alignment, contrastive_loss, uniformity


class SimCLR(L.LightningModule):
    def __init__(self, loss="nt_xent", temperature=0.2, lam=1.0, t=2.0, proj_hidden=512, proj_dim=128,
                 lr=1e-3, weight_decay=1e-6, warmup_frac=0.05, batch_size=256, ref_batch=256, lr_scaling="sqrt",
                 aug=None):
        super().__init__()
        aug = dict(aug or {"ops": list(SIMCLR_DEFAULT)})
        self.save_hyperparameters({"loss": loss, "temperature": temperature, "lam": lam, "t": t,
                                   "proj_hidden": proj_hidden, "proj_dim": proj_dim, "lr": lr,
                                   "weight_decay": weight_decay, "warmup_frac": warmup_frac,
                                   "batch_size": batch_size, "ref_batch": ref_batch, "lr_scaling": lr_scaling,
                                   "aug": aug})
        self.encoder = make_encoder().to(memory_format=torch.channels_last)
        self.projector = make_projector(512, proj_hidden, proj_dim)
        self.augment = Augment(aug.get("ops", SIMCLR_DEFAULT), **{k: v for k, v in aug.items() if k != "ops"})
        self._logged_views = False

    # ------------------------------------------------------------------ forward
    def forward(self, x):
        return self.encoder(x.contiguous(memory_format=torch.channels_last))           # h (512-d)

    def project(self, x):
        return self.projector(self(x))                                                  # z = g(f(x))

    def views(self, x_uint8):
        """Two independent random views of the same batch (labels are never used)."""
        x = x_uint8.float() / 255
        return self.augment(x), self.augment(x)

    def _step(self, batch, stage):
        v1, v2 = self.views(batch[0])
        z = self.project(torch.cat([v1, v2]))                                           # one pass: BN sees all 2N views
        z1, z2 = z.chunk(2)
        hp = self.hparams
        loss = contrastive_loss(hp.loss, z1, z2, hp.temperature, hp.lam, hp.t)
        n = v1.shape[0]
        self.log(f"{stage}_loss", loss, prog_bar=True, batch_size=n, on_step=stage == "train", on_epoch=True)
        with torch.no_grad():                                                           # monitoring only
            a, b = F.normalize(z1.float(), dim=1), F.normalize(z2.float(), dim=1)
            self.log_dict({f"{stage}_pos_sim": (a * b).sum(1).mean(),
                           f"{stage}_align": alignment(a, b),
                           f"{stage}_uniform": uniformity(a, hp.t),
                           f"{stage}_z_std": a.std(dim=0).mean()},
                          batch_size=n, on_step=False, on_epoch=True)
        if stage == "train" and not self._logged_views:
            self._log_views(v1, v2)
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def _log_views(self, v1, v2):
        """First training batch: top row view 1, bottom row view 2 (shows what the recipe does)."""
        self._logged_views = True
        exp = getattr(self.logger, "experiment", None)
        if exp is None or not hasattr(exp, "add_image"):
            return
        n = min(8, v1.shape[0])
        grid = torchvision.utils.make_grid(torch.cat([v1[:n], v2[:n]]).detach().float().cpu(), nrow=n)
        exp.add_image(f"views/{recipe_name(self.augment.ops)}", grid, self.global_step)

    # ------------------------------------------------------------------ optimisation
    def effective_lr(self):
        """lr is given for ref_batch; other batch sizes rescale it (sqrt rule for Adam-type optimisers)."""
        hp = self.hparams
        ratio = hp.batch_size / hp.ref_batch
        scale = {"sqrt": math.sqrt(ratio), "linear": ratio, "none": 1.0}[hp.lr_scaling]
        return hp.lr * scale

    def configure_optimizers(self):
        """AdamW (the course SimCLR uses Adam) + linear warm-up + cosine decay to 0 over the whole run."""
        hp = self.hparams
        opt = torch.optim.AdamW(self.parameters(), lr=self.effective_lr(), weight_decay=hp.weight_decay)
        total = max(1, int(self.trainer.estimated_stepping_batches))
        warm = max(1, int(hp.warmup_frac * total))

        def schedule(step):
            if step < warm:
                return (step + 1) / warm
            return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


@torch.no_grad()
def contrastive_stats(module, X, n_max=10000, batch_size=512, seed=0, device=None):
    """B1 diagnostics on held-out images, with the model's OWN augmentation recipe:
      align   = E ||z_i - z_j||^2 over the two views of an image (lower = more invariant)
      uniform = log E exp(-t ||z_i - z_k||^2) over different images (lower = more uniform on the sphere)
      z_std   = per-dimension std of z_hat, averaged over dimensions (collapse check: about 1/sqrt(d) when spread out,
                near 0 when every image maps to the same point)
    z_hat = z / ||z||. Same seed for every model -> same images and comparable augmentation draws."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    was_training = module.training
    module = module.to(device).eval()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(X), generator=g)[:n_max]
    torch.manual_seed(seed)
    z1s, z2s = [], []
    for i in range(0, len(idx), batch_size):
        xb = X[idx[i:i + batch_size]].to(device)
        v1, v2 = module.views(xb)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            z = module.project(torch.cat([v1, v2]))
        z = F.normalize(z.float(), dim=1)
        a, b = z.chunk(2)
        z1s.append(a.cpu())
        z2s.append(b.cpu())
    module.train(was_training)
    z1, z2 = torch.cat(z1s).double(), torch.cat(z2s).double()
    t = float(module.hparams.t)

    def unif(z, chunk=2048):                                                       # exact, chunked (10k x 10k pairs)
        total, n = 0.0, z.shape[0]
        for i in range(0, n, chunk):
            sq = (2 - 2 * z[i:i + chunk] @ z.t()).clamp(min=0)
            e = torch.exp(-t * sq)
            e[torch.arange(e.shape[0]), torch.arange(i, i + e.shape[0])] = 0        # drop i == k
            total += float(e.sum())
        return math.log(total / (n * (n - 1)))

    d = z1.shape[1]
    return {"align": float((z1 - z2).pow(2).sum(1).mean()),
            "uniform": (unif(z1) + unif(z2)) / 2,
            "z_std": float(z1.std(dim=0).mean()),
            "z_std_ref": 1 / math.sqrt(d),
            "pos_cos": float((z1 * z2).sum(1).mean())}
