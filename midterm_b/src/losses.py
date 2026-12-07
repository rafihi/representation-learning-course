"""Contrastive losses for B1. Every loss takes the two projected views z1, z2 ([N, D], row i of z1 and row i of z2
come from the same image) and returns a scalar. The 2N vectors are L2-normalised inside, so
s_ik = cos(z_i, z_k) as in the assignment.

Notation: stacking z1 and z2 gives 2N rows. For anchor i, j is its positive (the other view of the same image) and
N(i) are the other 2N - 2 rows, the negatives.

All losses are computed in float32: under 16-bit mixed precision exp(s / tau) overflows for small tau
(exp(1 / 0.07) > 65504, the fp16 maximum).
"""
import math

import torch
import torch.nn.functional as F


def _logits(z1, z2, temperature):
    """Normalised similarity matrix s / tau of the 2N stacked views ([2N, 2N]) and the index of each row's positive."""
    z = F.normalize(torch.cat([z1, z2], dim=0).float(), dim=1)
    n2 = z.shape[0]
    logits = z @ z.t() / temperature
    pos = (torch.arange(n2, device=z.device) + n2 // 2) % n2                  # row i < N pairs with i + N, and back
    return logits, pos


def nt_xent(z1, z2, temperature=0.2):
    """NT-Xent (Chen et al., 2020), the course loss (lec4/losses.py nt_xent_loss) written as a cross-entropy:

        l_ij = -log( exp(s_ij / tau) / sum_{k != i} exp(s_ik / tau) ),   L = mean over the 2N anchors.

    The positive stays in the denominator. cross_entropy uses log-sum-exp, so it is numerically stable
    (tests/test_units.py checks it equals the course formula)."""
    logits, pos = _logits(z1, z2, temperature)
    self_mask = torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(self_mask, float("-inf"))                    # k != i
    return F.cross_entropy(logits, pos)


def dcl(z1, z2, temperature=0.2):
    """Decoupled contrastive loss (Yeh et al., 2022):

        L_i = -s_ij / tau + log sum_{k in N(i)} exp(s_ik / tau)

    Same as NT-Xent but the positive is REMOVED from the denominator, so a well-aligned positive no longer
    shrinks the gradient of the negatives (the 'negative-positive coupling' that hurts at small batch size)."""
    logits, pos = _logits(z1, z2, temperature)
    n2 = logits.shape[0]
    idx = torch.arange(n2, device=logits.device)
    positive = logits[idx, pos]
    mask = torch.eye(n2, dtype=torch.bool, device=logits.device)
    mask[idx, pos] = True                                                     # drop self AND positive -> N(i)
    negatives = torch.logsumexp(logits.masked_fill(mask, float("-inf")), dim=1)
    return (-positive + negatives).mean()


def _sq_dists(z):
    """Squared Euclidean distances between distinct unit vectors (upper triangle), via ||a-b||^2 = 2 - 2 a.b.
    (No sqrt, so no NaN gradient when two vectors coincide.)"""
    sim = z @ z.t()
    iu = torch.triu_indices(z.shape[0], z.shape[0], offset=1, device=z.device)
    return (2 - 2 * sim[iu[0], iu[1]]).clamp(min=0)


def alignment(z1, z2):
    """E ||z_i - z_j||^2 over positive pairs (Wang & Isola, 2020; alpha = 2). z must be unit vectors."""
    return (z1 - z2).pow(2).sum(dim=1).mean()


def uniformity(z, t=2.0):
    """log E exp(-t ||z_i - z_k||^2) over distinct pairs of one set of unit vectors (Wang & Isola, 2020)."""
    d = _sq_dists(z)
    return torch.logsumexp(-t * d, dim=0) - math.log(d.numel())


def align_uniform(z1, z2, lam=1.0, t=2.0):
    """Alignment + uniformity loss (Wang & Isola, 2020), with z_hat = z / ||z|| and t = 2:

        L = E ||z_i - z_j||^2 + lam * log E exp(-t ||z_i - z_k||^2)

    As in the authors' code, uniformity is computed within each view and averaged over the two views.
    It has no temperature; lam is the tuned hyper-parameter."""
    a = F.normalize(z1.float(), dim=1)
    b = F.normalize(z2.float(), dim=1)
    return alignment(a, b) + lam * (uniformity(a, t) + uniformity(b, t)) / 2


LOSSES = {"nt_xent": nt_xent, "dcl": dcl, "align_uniform": align_uniform}


def contrastive_loss(name, z1, z2, temperature=0.2, lam=1.0, t=2.0):
    if name == "nt_xent":
        return nt_xent(z1, z2, temperature)
    if name == "dcl":
        return dcl(z1, z2, temperature)
    if name == "align_uniform":
        return align_uniform(z1, z2, lam, t)
    raise ValueError(f"unknown loss {name!r}. Available: {list(LOSSES)}")
