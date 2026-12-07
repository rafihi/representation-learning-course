"""ResNet-18 encoder with a small-image stem (same f_theta as Part A) and the SimCLR projection head g_psi."""
import os

import torch.nn as nn
import torchvision


def make_encoder():
    """f_theta. Output h = global-average-pooled 512-d feature (before any head)."""
    if os.environ.get("SSL_TINY_BACKBONE"):                                    # unit/smoke tests on CPU only; never set for real runs
        return nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
                             nn.Conv2d(32, 512, 3, 4, 1), nn.BatchNorm2d(512), nn.ReLU(),
                             nn.AdaptiveAvgPool2d(1), nn.Flatten())
    m = torchvision.models.resnet18(weights=None)                              # random init, NO pretrained weights
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)  # 3x3 stride 1 (instead of 7x7 stride 2)
    m.maxpool = nn.Identity()                                                  # no max-pool
    m.fc = nn.Identity()                                                       # remove ImageNet classifier -> h in R^512
    return m


def make_projector(h_dim=512, hidden=512, out_dim=128):
    """g_psi(h): Linear -> ReLU -> Linear, as in the course SimCLR (lec4/model.py).
    The loss is computed on z = g(h); h (before the head) is the representation that is evaluated."""
    return nn.Sequential(nn.Linear(h_dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, out_dim))
