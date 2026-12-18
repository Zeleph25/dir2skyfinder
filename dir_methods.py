"""Temperature adaptation of AgeDB-DIR (Yuzhe Yang, 2021, MIT).

Derived from agedb-dir/{datasets,fds,utils}.py in
https://github.com/YyzHarry/imbalanced-regression at a6fdc45.
"""
import torch
from scipy.ndimage import gaussian_filter1d
from torch import nn
from torch.nn import functional as F


def bins_for(y):
    """Zero-based [k, k+1) °C bins, retaining gaps and the sign below zero."""
    degrees = y.floor().long()
    return degrees - degrees.min()


def kernel(device):
    # Match the five-tap, sigma=2 Gaussian window from AgeDB-DIR.
    k = gaussian_filter1d([0., 0., 1., 0., 0.], sigma=2)
    return torch.as_tensor(k, dtype=torch.float32, device=device)


def loss_weights(bins, method):
    """Mean-one sample weights. Only pass training bin indices."""
    if method in ("plain", "fds"):
        return torch.ones_like(bins, dtype=torch.float32)
    density = bins.bincount().float().sqrt()
    if method in ("lds", "both"):
        # AgeDB-DIR applies SQINV's square root before convolution.
        k = kernel(bins.device)
        density = F.conv1d(density[None, None], k[None, None], padding=2).flatten()
    elif method != "sqrt_inv":
        raise ValueError(f"Unknown method {method}")
    weights = density[bins].reciprocal()
    return weights / weights.mean()


class FDS(nn.Module):
    """Fit a per-bin, per-channel affine map for use in the next training epoch."""

    def __init__(self, bins, width, momentum=0.9):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("counts", bins.bincount().float()[:, None])
        size = self.counts.shape[0]
        initial = torch.zeros(size, width, device=bins.device)
        self.register_buffer("mean", initial.clone())
        self.register_buffer("var", initial.clone())
        self.register_buffer("shift", initial.clone())
        self.register_buffer("scale", torch.ones_like(initial))
        k = kernel(bins.device)
        b = torch.arange(size, device=bins.device)
        distance = (b[:, None] - b[None, :]).abs()
        window = torch.where(distance <= 2, k[2 - distance.clamp(max=2)], 0.)
        # Renormalize at edges and across gaps. A singleton has no sample variance.
        for name, minimum in (("mean_window", 1), ("var_window", 2)):
            w = window * (self.counts.T >= minimum)
            self.register_buffer(name, w / w.sum(1, keepdim=True).clamp_min(1e-8))

    @torch.no_grad()
    def update(self, features, bins, *, first):
        """Measure uncalibrated hidden features over the complete training set."""
        mean = torch.zeros_like(self.mean).index_add_(0, bins, features)
        mean /= self.counts.clamp_min(1)
        squared = (features - mean[bins]).square_()
        var = torch.zeros_like(self.var).index_add_(0, bins, squared)
        var /= (self.counts - 1).clamp_min(1)
        rate = 1. if first else 1. - self.momentum
        self.mean.lerp_(mean, rate)
        self.var.lerp_(var, rate)

        # Diagonal whitening and recoloring. Leave degenerate channels alone.
        valid = self.var > 1e-8
        ratio = (self.var_window @ self.var) / self.var.clamp_min(1e-8)
        self.scale.copy_(torch.where(valid, ratio.clamp(0.1, 10.).sqrt(), 1.))
        offset = self.mean_window @ self.mean - self.scale * self.mean
        self.shift.copy_(torch.where(valid, offset, 0.))

    def forward(self, features, bins):
        if not self.training:
            return features
        return features * self.scale[bins] + self.shift[bins]
