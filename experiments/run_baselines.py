"""Baselines, with the same compute per round as PSRO and the same initial (plain) detector as psro_lh for this seed:
  (a) naive self-play: alternating best responses, one texture vs one detector (GAN-style, no meta-game);
  (b) augmented detector: the plain detector fine-tuned on random hand-designed camouflages (noise, woodland, digital).
Run after run_psro.py (needs psro_lh_s{seed}_{size}.pt).  Resumable."""
import argparse
import copy
import os
import sys
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # Apple GPU lacks grid_sample backward; harmless elsewhere
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camogame.attack import best_response_texture
from camogame.detector import Detector, train_detector
from camogame.patterns import random_textures
from camogame.scenes import cached_backgrounds, shape_masks

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--size", type=int, default=256)
ap.add_argument("--rounds", type=int, default=12, help="= PSRO iterations")
ap.add_argument("--br-steps", type=int, default=300)
ap.add_argument("--det-steps", type=int, default=300)
ap.add_argument("--n-random-textures", type=int, default=300)
ap.add_argument("--n-train", type=int, default=1500)
ap.add_argument("--n-eval-bg", type=int, default=500)
ap.add_argument("--backgrounds", default="dtd")
ap.add_argument("--out", default="results")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
train, _ = cached_backgrounds(a.backgrounds, a.size, a.n_train, a.n_eval_bg, a.out)
train, masks = train.to(dev), shape_masks()
plain = Detector(pretrained=False).to(dev)
plain.load_state_dict(torch.load(Path(a.out) / f"psro_lh_s{a.seed}_{a.size}.pt", weights_only=False, map_location="cpu")["dets"][0])
plain.eval()

ck = Path(a.out) / f"baselines_s{a.seed}_{a.size}.pt"
gen = torch.Generator().manual_seed(30_000 + a.seed)
if ck.exists():
    st = torch.load(ck, weights_only=False, map_location="cpu")
    gen.set_state(st["gen"])
else:
    st = dict(alt_textures=[], alt_dets=[plain.state_dict()], aug_det=None)
save = lambda: torch.save({**st, "gen": gen.get_state()}, ck)

det = Detector(pretrained=False).to(dev)
det.load_state_dict(st["alt_dets"][-1]); det.eval()
while len(st["alt_textures"]) < a.rounds:                       # (a) alternating best responses
    tex = best_response_texture([det], [1.0], train, masks, steps=a.br_steps, gen=gen)
    det = train_detector(det, train, masks, tex[None], [1.0], steps=a.det_steps, gen=gen)
    st["alt_textures"].append(tex.cpu()); st["alt_dets"].append(copy.deepcopy(det.state_dict()))
    save()
    print(f"[alternating s{a.seed}] round {len(st['alt_textures'])}/{a.rounds}", flush=True)

if st["aug_det"] is None:                                        # (b) same seeker budget as PSRO: rounds x det_steps
    pool = random_textures(a.n_random_textures, train, gen)
    aug = train_detector(copy.deepcopy(plain), train, masks, pool, torch.ones(len(pool)) / len(pool),
                         steps=a.rounds * a.det_steps, gen=gen)
    st["aug_det"] = aug.state_dict()
    save()
    print(f"[augmented s{a.seed}] done", flush=True)
