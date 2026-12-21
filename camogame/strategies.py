"""The strategies compared in evaluate.py and transfer.py, and their evaluation on fixed scenes.
A strategy is (list of pure strategies, mixture weights): textures for the hider, detectors for the seeker."""
from __future__ import annotations
import torch
from .detector import Detector, misses
from .nash import solve_meta
from .patterns import digital, palette, woodland


def load_det(sd, dev, arch="resnet18"):
    d = Detector(pretrained=False, arch=arch).to(dev)
    d.load_state_dict(sd)
    return d.eval()


def strategies(out, seed, size, solvers, train, dev, gen):
    """Hider strategies H and seeker strategies S of one seed: static patterns, baselines, final PSRO Nash mixtures."""
    psro = {s: torch.load(out / f"psro_{s}_s{seed}_{size}.pt", weights_only=False, map_location="cpu") for s in solvers}
    base = torch.load(out / f"baselines_s{seed}_{size}.pt", weights_only=False, map_location="cpu")
    lh, pal = psro["lh"], palette(train, gen)
    H = {"noise": ([lh["textures"][0]], [1.0]), "mean_bg": ([lh["textures"][1]], [1.0]),
         "woodland": ([woodland(pal, gen).cpu()], [1.0]), "digital": ([digital(pal, gen).cpu()], [1.0]),
         "adv_single": ([lh["textures"][2]], [1.0]),             # first best response = vs the plain detector only
         "alternating": ([base["alt_textures"][-1]], [1.0])}
    S = {"plain": ([load_det(lh["dets"][0], dev)], [1.0]), "augmented": ([load_det(base["aug_det"], dev)], [1.0]),
         "alternating": ([load_det(base["alt_dets"][-1], dev)], [1.0])}
    for name, st in psro.items():                                # final meta-game solution of each PSRO run
        x, y = solve_meta(st["M"], name)
        H[f"psro_{name}"] = (list(st["textures"]), x.tolist())
        S[f"psro_{name}"] = ([load_det(sd, dev) for sd in st["dets"]], y.tolist())
    return H, S, base


def scene_evaluator(ev, masks, p, dev):
    """per_scene(h, s): expected miss on each scene of p for hider strategy h vs seeker strategy s (pure pairs with
    weight <= 1e-3 skipped).  Pure-pair results are cached; the cache keeps t and d alive, so ids are never reused."""
    cache = {}

    def per_scene(h, s):
        (ts, xs), (ds, ys) = h, s
        total = torch.zeros(len(p["bg"]))
        for t, wx in zip(ts, xs):
            for d, wy in zip(ds, ys):
                if wx > 1e-3 and wy > 1e-3:
                    if (id(t), id(d)) not in cache:
                        cache[id(t), id(d)] = (t, d, misses(d, t.to(dev), ev, masks, p))
                    total += wx * wy * cache[id(t), id(d)][2]
        return total / (sum(w for w in xs if w > 1e-3) * sum(w for w in ys if w > 1e-3))

    return per_scene
