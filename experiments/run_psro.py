"""PSRO on the camouflage game.  Pilot:  python experiments/run_psro.py --size 128 --iters 3 --n-eval 200
Main (Colab T4):  for s in lh hedge uniform; for seed in 0 1 2: python experiments/run_psro.py --solver $s --seed $seed
Resumable: rerun the same command after a disconnect."""
import argparse
import os
import sys
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # Apple GPU lacks grid_sample backward; harmless elsewhere
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camogame.psro import run
from camogame.scenes import cached_backgrounds

ap = argparse.ArgumentParser()
ap.add_argument("--solver", default="lh", choices=["lh", "hedge", "uniform"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--iters", type=int, default=12)
ap.add_argument("--size", type=int, default=256)
ap.add_argument("--n-train", type=int, default=1500)
ap.add_argument("--n-eval-bg", type=int, default=500)
ap.add_argument("--n-eval", type=int, default=500, help="evaluation scenes per payoff entry")
ap.add_argument("--br-steps", type=int, default=300)
ap.add_argument("--det-steps", type=int, default=300)
ap.add_argument("--init-det-steps", type=int, default=2000)
ap.add_argument("--backgrounds", default="dtd", help="'dtd' or a folder of images (e.g. COCO val2017)")
ap.add_argument("--out", default="results")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
train, ev = cached_backgrounds(a.backgrounds, a.size, a.n_train, a.n_eval_bg, a.out)
print(f"device {dev}; backgrounds train {tuple(train.shape)}, eval {tuple(ev.shape)}", flush=True)
run(train.to(dev), ev.to(dev), Path(a.out) / f"psro_{a.solver}_s{a.seed}_{a.size}.pt", solver=a.solver,
    iters=a.iters, seed=a.seed, n_eval=a.n_eval, br_steps=a.br_steps, det_steps=a.det_steps,
    init_det_steps=a.init_det_steps)
