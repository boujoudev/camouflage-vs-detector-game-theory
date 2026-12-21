"""Transfer to an unseen detector architecture: MobileNetV3-Large detectors, never seen during the game, trained
(a) on plain objects, with the same budget as the game's initial detector, and (b) like the augmented baseline, on
random hand-designed camouflages.  Every hider strategy of evaluate.py is scored against them, on the same evaluation
scenes as evaluate.py.  Do the camouflages learned against ResNet-18 detectors fool a different network?
(Unseen backgrounds: run evaluate.py with --backgrounds <COCO val2017 folder>.)  Resumable."""
import argparse
import copy
import json
import os
import sys
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # Apple GPU lacks grid_sample backward; harmless elsewhere
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camogame.detector import Detector, train_detector
from camogame.patterns import random_textures
from camogame.scenes import cached_backgrounds, sample_params, shape_masks
from camogame.strategies import load_det, scene_evaluator, strategies

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--size", type=int, default=256)
ap.add_argument("--solvers", default="lh,hedge,uniform")
ap.add_argument("--n-eval", type=int, default=1000, help="same evaluation scenes as evaluate.py")
ap.add_argument("--init-det-steps", type=int, default=2000, help="= the game's initial detector")
ap.add_argument("--aug-steps", type=int, default=3600, help="= the augmented baseline (rounds x det_steps)")
ap.add_argument("--n-random-textures", type=int, default=300)
ap.add_argument("--n-train", type=int, default=1500)
ap.add_argument("--n-eval-bg", type=int, default=500)
ap.add_argument("--out", default="results")
a = ap.parse_args()

out = Path(a.out)
res_path = out / f"transfer_s{a.seed}_{a.size}.json"
if res_path.exists():
    sys.exit(f"{res_path} exists")
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
train, ev = (t.to(dev) for t in cached_backgrounds("dtd", a.size, a.n_train, a.n_eval_bg, a.out))
masks = shape_masks()
p = sample_params(a.n_eval, torch.Generator().manual_seed(50_000 + a.seed), n_bg=len(ev), n_shapes=len(masks))
H, _, _ = strategies(out, a.seed, a.size, a.solvers.split(","), train, dev,
                     torch.Generator().manual_seed(40_000 + a.seed))     # same static patterns as evaluate.py

ck, gen = out / f"transfer_dets_s{a.seed}_{a.size}.pt", torch.Generator().manual_seed(60_000 + a.seed)
torch.manual_seed(a.seed)
if ck.exists():
    st = torch.load(ck, weights_only=False, map_location="cpu")
    gen.set_state(st["gen"])
else:
    st = {}
for name in ["mobilenet_plain", "mobilenet_augmented"]:
    if name not in st:
        if name == "mobilenet_plain":
            d = train_detector(Detector(pretrained=True, arch="mobilenet_v3").to(dev), train, masks,
                               steps=a.init_det_steps, gen=gen)
        else:
            pool = random_textures(a.n_random_textures, train, gen)
            d = train_detector(copy.deepcopy(load_det(st["mobilenet_plain"], dev, "mobilenet_v3")), train, masks,
                               pool, torch.ones(len(pool)) / len(pool), steps=a.aug_steps, gen=gen)
        st[name] = d.state_dict()
        torch.save({**st, "gen": gen.get_state()}, ck)
        print(f"trained {name}", flush=True)

S = {n: ([load_det(st[n], dev, "mobilenet_v3")], [1.0]) for n in ["mobilenet_plain", "mobilenet_augmented"]}
per_scene = scene_evaluator(ev, masks, p, dev)
res, scenes = {}, {}
for hn, h in H.items():
    for sn, s in S.items():
        scenes[f"{hn}|{sn}"] = v = per_scene(h, s)
        res.setdefault(hn, {})[sn] = v.mean().item()
    print(f"{hn}: " + "  ".join(f"{sn} {res[hn][sn]:.3f}" for sn in S), flush=True)
np.savez_compressed(res_path.with_suffix(".npz"), **{k: v.numpy() for k, v in scenes.items()})
res_path.write_text(json.dumps(res, indent=1))
print(f"saved {res_path}")
