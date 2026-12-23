"""Hider's best response: a texture that minimises the detectors' log_found, averaged over the seeker's mixture y and over
random placements (EOT)."""
from __future__ import annotations
import torch
from .detector import log_found
from .scenes import TEX, composite, sample_params


def best_response_texture(dets, y, bank, masks, steps=300, batch=32, lr=0.05, gen=None):
    z = (0.5 * torch.randn(3, TEX, TEX, generator=gen)).to(bank.device).requires_grad_()   # sigmoid(z) = texture
    opt = torch.optim.Adam([z], lr=lr)
    support = [(d, w) for d, w in zip(dets, y) if w > 1e-3]       # detectors outside the support cost nothing
    for d, _ in support:
        d.eval().requires_grad_(False)
    for _ in range(steps):
        p = sample_params(batch, gen, n_bg=len(bank), n_shapes=len(masks))
        img, m = composite(bank, torch.sigmoid(z), p, masks)
        opt.zero_grad()
        for d, w in support:          # one backward per detector: memory of one detector, not of the whole support (OOM at ~15)
            (w * log_found(d(img), m).mean()).backward(retain_graph=True)
        opt.step()
    for d, _ in support:
        d.requires_grad_(True)
    return torch.sigmoid(z).detach()
