"""Hand-designed camouflage patterns (static baselines, and random textures for the augmented detector).  Colours come
from the backgrounds, as in real camouflage design: 4 colours = mean colour of each luminance quartile of the pixels."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from .scenes import TEX


def palette(images, gen, n_pix=4096):
    """(4, 3) colours, dark to light, from random pixels of images (k, 3, H, W)."""
    px = images.permute(0, 2, 3, 1).reshape(-1, 3)
    px = px[torch.randint(0, len(px), (n_pix,), generator=gen).to(px.device)]
    order = px.sum(1).argsort()
    return torch.stack([q.mean(0) for q in px[order].chunk(4)])


def woodland(pal, gen, blobs=6):
    """Smooth random blobs, 4 colours in equal proportions (pal: (4, 3)).  (3, TEX, TEX)."""
    z = F.interpolate(torch.rand(1, 1, blobs, blobs, generator=gen), size=TEX, mode="bicubic", align_corners=False)
    level = (z.flatten()[:, None] > z.flatten().quantile(torch.tensor([0.25, 0.5, 0.75]))).sum(1)
    return pal[level.to(pal.device)].T.reshape(3, TEX, TEX)


def digital(pal, gen, cells=16):
    """Pixelated "digital" camouflage: random colour per square cell.  (3, TEX, TEX)."""
    idx = torch.randint(0, 4, (1, 1, cells, cells), generator=gen).float()
    level = F.interpolate(idx, size=TEX, mode="nearest").long().flatten()
    return pal[level.to(pal.device)].T.reshape(3, TEX, TEX)


def random_textures(n, bank, gen):
    """n textures, a third each of uniform noise, woodland and digital, with palettes from random backgrounds."""
    out = []
    for i in range(n):
        if i % 3 == 0:
            out.append(torch.rand(3, TEX, TEX, generator=gen).to(bank.device))
        else:
            pal = palette(bank[torch.randint(0, len(bank), (1,), generator=gen)], gen)
            out.append((woodland if i % 3 == 1 else digital)(pal, gen))
    return torch.stack(out)
