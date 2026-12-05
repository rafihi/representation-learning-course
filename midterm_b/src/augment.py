"""B2 augmentations, applied on the GPU to a whole batch with NEW random parameters for every image.

Colab has 2 CPU cores, so the views are made on the GPU (as the assignment suggests). torchvision.transforms.v2 would
draw one set of random parameters per call, i.e. the same crop for the whole batch, so each op is written for a
batch here. Input and output: float images in [0, 1], shape [B, 3, H, W].

The candidate pool (B2) and why each op is in it:
  crop    random resized crop: scale and local/global invariance; the strongest single op in SimCLR (Fig. 5).
  flip    horizontal flip: mirror invariance, cheap geometric variation.
  color   colour jitter (brightness, contrast, saturation, hue): blocks the shortcut of matching two views by their
          colour histogram, which SimCLR shows the network otherwise uses.
  gray    random grayscale: removes colour from some views, pushes the encoder toward shape and texture.
  blur    Gaussian blur: invariance to high-frequency detail / focus.
  cutout  erase one random square (not in the SimCLR recipe): occlusion, recognise the object from partial evidence.

The SimCLR default recipe = crop + flip + color + gray + blur, with SimCLR's probabilities and the colour strength
s = 0.5 that SimCLR uses for small (CIFAR) images. In the ablation every op keeps these probabilities, so "crop alone"
means exactly the crop of the default recipe, and the recipes differ only in which ops are present.
"""
import math

import torch
import torch.nn.functional as F
from torchvision.ops import roi_align

ORDER = ("crop", "flip", "color", "gray", "blur", "cutout")         # canonical order: geometric -> photometric -> erase
SIMCLR_DEFAULT = ("crop", "flip", "color", "gray", "blur")

DEFAULTS = dict(
    crop_scale=(0.08, 1.0), crop_ratio=(3 / 4, 4 / 3),               # SimCLR / torchvision RandomResizedCrop
    flip_p=0.5,
    color_p=0.8, color_strength=0.5,                                  # jitter (0.8s, 0.8s, 0.8s, 0.2s), applied w.p. 0.8
    gray_p=0.2,
    blur_p=0.5, blur_sigma=(0.1, 2.0), blur_kernel=7,                 # kernel ~10% of the 64-px image, odd
    cutout_p=0.5, cutout_area=(0.02, 0.25),                           # erased square covers 2-25% of the image
)


def canonical(ops):
    """Validated, de-duplicated ops in the canonical order (so crop+color and color+crop are the same recipe)."""
    ops = list(ops or [])
    bad = [o for o in ops if o not in ORDER]
    if bad:
        raise ValueError(f"unknown augmentation(s) {bad}. Available: {list(ORDER)}")
    return [o for o in ORDER if o in ops]


def recipe_name(ops):
    ops = canonical(ops)
    return "+".join(ops) if ops else "none"


def _uniform(lo, hi, n, device):
    return torch.empty(n, device=device).uniform_(float(lo), float(hi))


def _gray(x):
    """Luminance (ITU-R 601), [B, 1, H, W]."""
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def _pick(p, x, y):
    """Per image: y with probability p, else x."""
    m = torch.rand(x.shape[0], device=x.device) < p
    return torch.where(m[:, None, None, None], y, x)


def random_resized_crop(x, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3)):
    """Crop a random box (area fraction ~ U(scale), aspect ~ log-U(ratio)) and resize it back to H x W, per image.
    roi_align does the crop + bilinear resize of all boxes in one call."""
    B, _, H, W = x.shape
    area = _uniform(*scale, B, x.device) * H * W
    r = torch.exp(_uniform(math.log(ratio[0]), math.log(ratio[1]), B, x.device))
    w = torch.sqrt(area * r).clamp(1, W)
    h = torch.sqrt(area / r).clamp(1, H)
    x0 = torch.rand(B, device=x.device) * (W - w)
    y0 = torch.rand(B, device=x.device) * (H - h)
    boxes = torch.stack([torch.arange(B, device=x.device, dtype=x.dtype), x0, y0, x0 + w, y0 + h], dim=1)
    return roi_align(x, boxes.to(x.dtype), output_size=(H, W), spatial_scale=1.0, sampling_ratio=1, aligned=True)


def hflip(x, p=0.5):
    return _pick(p, x, x.flip(3))


def _hue_rotate(x, theta):
    """Rotate the hue of every image by its own angle theta (radians): a rotation of the chroma plane in YIQ space
    (the standard linear approximation of an HSV hue shift)."""
    T = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=x.device)
    c, s = torch.cos(theta), torch.sin(theta)
    R = torch.zeros(theta.shape[0], 3, 3, device=x.device)
    R[:, 0, 0] = 1
    R[:, 1, 1], R[:, 1, 2], R[:, 2, 1], R[:, 2, 2] = c, -s, s, c
    M = torch.linalg.inv(T) @ R @ T                                          # [B, 3, 3]
    return torch.einsum("bij,bjhw->bihw", M, x)


def color_jitter(x, p=0.8, strength=0.5):
    """SimCLR colour distortion: brightness, contrast, saturation (each factor ~ U[1 - 0.8s, 1 + 0.8s]) and hue
    (shift ~ U[-0.2s, 0.2s] of a full turn), in a random order, applied to an image with probability p."""
    B = x.shape[0]
    b = c = sat = 0.8 * strength
    hue = 0.2 * strength
    y = x
    for op in torch.randperm(4).tolist():                                    # random order, as torchvision ColorJitter
        if op == 0:
            y = y * _uniform(1 - b, 1 + b, B, x.device)[:, None, None, None]
        elif op == 1:
            m = _gray(y).mean(dim=(1, 2, 3), keepdim=True)
            y = (y - m) * _uniform(1 - c, 1 + c, B, x.device)[:, None, None, None] + m
        elif op == 2:
            g = _gray(y)
            y = g + (y - g) * _uniform(1 - sat, 1 + sat, B, x.device)[:, None, None, None]
        else:
            y = _hue_rotate(y, _uniform(-hue, hue, B, x.device) * 2 * math.pi)
        y = y.clamp(0, 1)
    return _pick(p, x, y)


def grayscale(x, p=0.2):
    return _pick(p, x, _gray(x).expand_as(x))


def gaussian_blur_batch(x, sigma, k=7):
    """Separable Gaussian blur with one sigma per image (sigma: [B]), reflect padding (as in Part A)."""
    B, C, H, W = x.shape
    t = torch.arange(k, device=x.device).float() - k // 2
    ker = torch.exp(-t[None, :] ** 2 / (2 * sigma[:, None] ** 2))
    ker = (ker / ker.sum(1, keepdim=True)).repeat_interleave(C, 0)          # [B*C, k]
    y = x.reshape(1, B * C, H, W)
    p = k // 2
    y = F.conv2d(F.pad(y, (p, p, 0, 0), mode="reflect"), ker.view(B * C, 1, 1, k), groups=B * C)
    y = F.conv2d(F.pad(y, (0, 0, p, p), mode="reflect"), ker.view(B * C, 1, k, 1), groups=B * C)
    return y.view(B, C, H, W)


def blur(x, p=0.5, sigma=(0.1, 2.0), k=7):
    return _pick(p, x, gaussian_blur_batch(x, _uniform(*sigma, x.shape[0], x.device), k))


def cutout(x, p=0.5, area=(0.02, 0.25)):
    """Erase one random square per image (it may stick out of the image) and fill it with the image's mean colour."""
    B, _, H, W = x.shape
    side = torch.sqrt(_uniform(*area, B, x.device) * H * W)
    cy, cx = torch.rand(B, device=x.device) * H, torch.rand(B, device=x.device) * W
    yy = torch.arange(H, device=x.device)[None, :, None]
    xx = torch.arange(W, device=x.device)[None, None, :]
    inside = ((yy - cy[:, None, None]).abs() < side[:, None, None] / 2) & ((xx - cx[:, None, None]).abs() < side[:, None, None] / 2)
    erased = torch.where(inside[:, None], x.mean(dim=(2, 3), keepdim=True), x)
    return _pick(p, x, erased)


class Augment:
    """One random view of a batch. ops: any subset of ORDER (applied in ORDER); params: overrides of DEFAULTS."""

    def __init__(self, ops=SIMCLR_DEFAULT, **params):
        self.ops = canonical(ops)
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown augmentation parameter(s) {sorted(unknown)}. Known: {sorted(DEFAULTS)}")
        self.p = {**DEFAULTS, **params}

    def __call__(self, x):
        x = x.float()
        p = self.p
        for op in self.ops:
            if op == "crop":
                x = random_resized_crop(x, p["crop_scale"], p["crop_ratio"])
            elif op == "flip":
                x = hflip(x, p["flip_p"])
            elif op == "color":
                x = color_jitter(x, p["color_p"], p["color_strength"])
            elif op == "gray":
                x = grayscale(x, p["gray_p"])
            elif op == "blur":
                x = blur(x, p["blur_p"], p["blur_sigma"], p["blur_kernel"])
            elif op == "cutout":
                x = cutout(x, p["cutout_p"], p["cutout_area"])
        return x.clamp(0, 1)

    def __repr__(self):
        return f"Augment({recipe_name(self.ops)})"
