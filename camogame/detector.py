"""Seeker: ResNet-18 up to layer3 + 1x1 heatmap head on [layer2 (stride 8), upsampled layer3 (stride 16)], upsampled to
the image; the stride-8 skip is needed for thin objects (the pilot missed 27% of "person" silhouettes at stride 16).  The detector's guess is the
heatmap argmax; a hit is a guess inside the object.  Training and attack use the same differentiable score:
log P(spatial softmax of the heatmap falls on the object) -- the seeker maximises it, the hider minimises it."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from .scenes import TEX, composite, sample_params

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Detector(nn.Module):
    """arch='resnet18' (the players of the game) or 'mobilenet_v3' (unseen architecture, for the transfer test):
    same design, features at strides 8 (body) and 16 (layer3)."""
    def __init__(self, pretrained=True, arch="resnet18"):
        super().__init__()
        w = "DEFAULT" if pretrained else None
        if arch == "resnet18":
            r = torchvision.models.resnet18(weights=w)
            self.body = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2)
            self.layer3, ch = r.layer3, 128 + 256
        else:
            f = torchvision.models.mobilenet_v3_large(weights=w).features
            self.body, self.layer3, ch = f[:7], f[7:13], 40 + 112
        self.head = nn.Conv2d(ch, 1, 1)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        f2 = self.body((x - self.mean) / self.std)
        f3 = F.interpolate(self.layer3(f2), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        h = self.head(torch.cat([f2, f3], 1))
        return F.interpolate(h, size=x.shape[-2:], mode="bilinear", align_corners=False)


def log_found(logits, m):
    """Per image: log of the heatmap's softmax mass on the object (<= 0; 0 = certainly found)."""
    l = logits.flatten(1)
    return torch.logsumexp(l + torch.log(m.flatten(1) + 1e-6), 1) - torch.logsumexp(l, 1)


def hits(logits, m):
    return m.flatten(1).gather(1, logits.flatten(1).argmax(1, keepdim=True)).squeeze(1) > 0.5


def plain_textures(n, gen, device):
    """Uncamouflaged objects: one random flat colour each."""
    return torch.rand(n, 3, 1, 1, generator=gen).to(device).expand(n, 3, TEX, TEX)


def train_detector(det, bank, masks, textures=None, x=None, steps=300, batch=32, lr=1e-4, plain_frac=0.3, gen=None):
    """Fine-tune det on scenes whose textures are drawn from the mixture x over `textures` (k, 3, TEX, TEX), or from
    plain colours with probability plain_frac (all plain when textures is None)."""
    dev = bank.device
    opt = torch.optim.AdamW(det.parameters(), lr=lr, weight_decay=1e-4)
    det.train()
    for _ in range(steps):
        p = sample_params(batch, gen, n_bg=len(bank), n_shapes=len(masks))
        tex = plain_textures(batch, gen, dev)
        if textures is not None:
            pick = torch.multinomial(torch.as_tensor(x, dtype=torch.float), batch, replacement=True, generator=gen)
            use = (torch.rand(batch, generator=gen) >= plain_frac).to(dev)
            tex = torch.where(use.view(-1, 1, 1, 1), textures[pick.to(dev)], tex)
        img, m = composite(bank, tex, p, masks)
        loss = -log_found(det(img), m).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    det.eval()
    return det


@torch.no_grad()
def misses(det, tex, bank, masks, p, batch=64):
    """Per evaluation scene (fixed placements p): 1.0 if det misses the object wearing tex, else 0.0.  tex is one
    texture (3, TEX, TEX) or one per scene (n, 3, TEX, TEX)."""
    out = []
    for i in range(0, len(p["bg"]), batch):
        q = {k: v[i:i + batch] for k, v in p.items()}
        img, m = composite(bank, tex[i:i + batch] if tex.dim() == 4 else tex, q, masks)
        out.append((~hits(det(img), m)).float().cpu())
    return torch.cat(out)


def miss_rate(det, tex, bank, masks, p):
    return misses(det, tex, bank, masks, p).mean().item()
