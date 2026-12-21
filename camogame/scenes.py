"""Scenes: an object (silhouette mask) wearing a texture, composited onto a natural background.  Fully differentiable in
the texture.  Placement parameters are drawn at random (expectation over transformation, EOT [Athalye et al. 2018]):
position, scale, rotation, brightness and camera blur."""
from __future__ import annotations
import math
from pathlib import Path
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image

TEX = 64                                            # texture tile and canonical mask resolution
BLUR_SIGMAS = (0.0, 0.6, 1.2, 1.8)


def shape_masks():
    """Canonical silhouettes in [-1, 1]^2: ellipse, box, vehicle (body + cabin), person (head + body). (4, 1, TEX, TEX)."""
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, TEX), torch.linspace(-1, 1, TEX), indexing="ij")
    ellipse = xx ** 2 + (yy / 0.6) ** 2 <= 1
    box = (xx.abs() <= 0.8) & (yy.abs() <= 0.8)
    vehicle = ((xx.abs() <= 0.95) & (yy >= 0) & (yy <= 0.5)) | ((xx.abs() <= 0.5) & (yy >= -0.4) & (yy < 0))
    person = ((xx ** 2 + (yy + 0.7) ** 2) <= 0.06) | ((xx.abs() <= 0.3) & (yy >= -0.45) & (yy <= 0.95))
    return torch.stack([ellipse, box, vehicle, person]).float().unsqueeze(1)


def sample_params(n, gen, scale=(0.18, 0.32), n_bg=1, n_shapes=4):
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=gen)
    return dict(bg=torch.randint(0, n_bg, (n,), generator=gen), shape=torch.randint(0, n_shapes, (n,), generator=gen),
                cx=u(-0.6, 0.6), cy=u(-0.6, 0.6), s=u(*scale), angle=u(-math.pi, math.pi), bright=u(0.7, 1.3),
                blur=torch.randint(0, len(BLUR_SIGMAS), (n,), generator=gen))


def place(img, p, size):
    """Warp canonical images (n, C, TEX, TEX) into the scene: scene point = c + s R q, so q = R^T (point - c) / s."""
    c, si, s = torch.cos(p["angle"]), torch.sin(p["angle"]), p["s"]
    cx, cy = p["cx"], p["cy"]
    theta = torch.stack([torch.stack([c, si, -(c * cx + si * cy)], 1),
                         torch.stack([-si, c, si * cx - c * cy], 1)], 1) / s[:, None, None]
    grid = F.affine_grid(theta.to(img), (img.shape[0], img.shape[1], size, size), align_corners=False)
    return F.grid_sample(img, grid, align_corners=False)          # zeros outside the object


def composite(bank, tex, p, masks):
    """bank: (N, 3, S, S) backgrounds; tex: (3, TEX, TEX) or (n, 3, TEX, TEX) in [0, 1].  Returns images and masks."""
    p = {k: v.to(bank.device) for k, v in p.items()}
    bg = bank[p["bg"]]
    n, S = bg.shape[0], bg.shape[-1]
    tex = tex.expand(n, -1, -1, -1) if tex.dim() == 3 else tex
    m = place(masks.to(bank.device)[p["shape"]], p, S)
    obj = (place(tex, p, S) * p["bright"].view(-1, 1, 1, 1)).clamp(0, 1)
    img = bg * (1 - m) + obj * m
    out = img.clone()
    for level, sigma in enumerate(BLUR_SIGMAS[1:], 1):            # camera blur on the whole image
        sel = p["blur"] == level
        if sel.any():
            out[sel] = TF.gaussian_blur(img[sel], kernel_size=2 * math.ceil(3 * sigma) + 1, sigma=sigma)
    return out, m


def load_backgrounds(source, n, size, seed=0, split="train", root="data"):
    """n random crops (size x size, in [0, 1]) from DTD (source='dtd', torchvision download) or from any folder of
    images (source=path, e.g. an unzipped COCO val2017)."""
    if source == "dtd":
        ds = torchvision.datasets.DTD(root, split=split, download=True)
        get, total = (lambda i: ds[i][0]), len(ds)
    else:
        files = sorted(f for f in Path(source).iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
        get, total = (lambda i: Image.open(files[i]).convert("RGB")), len(files)
    torch.manual_seed(seed)
    crop = T.Compose([T.RandomResizedCrop(size, scale=(0.3, 1.0), antialias=True), T.ToTensor()])
    return torch.stack([crop(get(i)) for i in torch.randperm(total)[:n].tolist()])


def cached_backgrounds(source, size, n_train, n_eval, out):
    """Train / evaluation background banks from disjoint images (DTD train vs test split, or disjoint files of a folder),
    cached as uint8 in `out` and always read back from the cache, so every run sees identical images."""
    cache = Path(out) / f"bg_{Path(source).name}_{size}.pt"
    if not cache.exists():
        if source == "dtd":
            train, ev = load_backgrounds("dtd", n_train, size, split="train"), load_backgrounds("dtd", n_eval, size, split="test")
        else:
            both = load_backgrounds(source, n_train + n_eval, size)
            train, ev = both[:n_train], both[n_train:]
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(((train * 255).round().byte(), (ev * 255).round().byte()), cache)     # uint8: 4x smaller
    return tuple(t.float() / 255 for t in torch.load(cache, map_location="cpu"))
