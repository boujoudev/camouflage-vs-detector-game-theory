"""Evaluation of every hider strategy against every seeker strategy, on fresh evaluation scenes (unseen placements, eval
backgrounds), for one seed:
  cross[h][s]  = miss rate (mixtures: expectation under x and y);
  worst_seeker[s] = miss rate of a FRESH texture best response against s (red-team test: lower = more robust detector);
  worst_hider[h]  = miss rate of h against a FRESH detector fine-tuned against h (higher = more robust camouflage);
  alt_matrix[i, j] = miss of the i-th alternating texture vs the j-th alternating detector (shows cycling).
Per-scene results are saved for paired Wilcoxon tests (analyze.py).  Needs run_psro.py + run_baselines.py outputs."""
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
from camogame.attack import best_response_texture
from camogame.detector import train_detector
from camogame.strategies import load_det, scene_evaluator, strategies
from camogame.scenes import cached_backgrounds, sample_params, shape_masks

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--size", type=int, default=256)
ap.add_argument("--solvers", default="lh,hedge,uniform")
ap.add_argument("--n-eval", type=int, default=1000, help="fresh evaluation scenes (different from PSRO's)")
ap.add_argument("--attack-steps", type=int, default=1000, help="red-team budget: > PSRO's best responses")
ap.add_argument("--defense-steps", type=int, default=1000)
ap.add_argument("--n-train", type=int, default=1500)
ap.add_argument("--n-eval-bg", type=int, default=500)
ap.add_argument("--backgrounds", default="dtd")
ap.add_argument("--out", default="results")
a = ap.parse_args()

out = Path(a.out)
res_path = out / f"eval_s{a.seed}_{a.size}_{Path(a.backgrounds).name}.json"
if res_path.exists():
    sys.exit(f"{res_path} exists")
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
train, ev = (t.to(dev) for t in cached_backgrounds(a.backgrounds, a.size, a.n_train, a.n_eval_bg, a.out))
masks, gen = shape_masks(), torch.Generator().manual_seed(40_000 + a.seed)
p = sample_params(a.n_eval, torch.Generator().manual_seed(50_000 + a.seed), n_bg=len(ev), n_shapes=len(masks))

H, S, base = strategies(out, a.seed, a.size, a.solvers.split(","), train, dev, gen)
per_scene = scene_evaluator(ev, masks, p, dev)

scenes, res = {}, {"cross": {}, "worst_seeker": {}, "worst_hider": {}}
part = res_path.with_suffix(".part.pt")                          # resume after a Colab disconnect
if part.exists():
    st = torch.load(part, weights_only=False, map_location="cpu")
    scenes, res = st["scenes"], st["res"]
    gen.set_state(st["gen"])
save_part = lambda: torch.save(dict(scenes=scenes, res=res, gen=gen.get_state()), part)
for hn, h in H.items():
    for sn, s in S.items():
        scenes[f"cross|{hn}|{sn}"] = v = per_scene(h, s)
        res["cross"].setdefault(hn, {})[sn] = v.mean().item()
    print(f"cross {hn}: " + "  ".join(f"{sn} {res['cross'][hn][sn]:.3f}" for sn in S), flush=True)

for sn, (ds, ys) in S.items():                                   # red team: fresh camouflage vs each detector strategy
    if sn in res["worst_seeker"]:
        continue
    t = best_response_texture(ds, ys, train, masks, steps=a.attack_steps, gen=gen).cpu()
    scenes[f"worst_seeker|{sn}"] = v = per_scene(([t], [1.0]), (ds, ys))
    res["worst_seeker"][sn] = v.mean().item()
    print(f"worst-case miss vs detector {sn}: {v.mean():.3f}", flush=True)
    save_part()

for hn, (ts, xs) in H.items():                                   # fresh detector vs each camouflage strategy
    if hn in res["worst_hider"]:
        continue
    d = train_detector(copy.deepcopy(S["plain"][0][0]), train, masks, torch.stack(ts).to(dev), xs,
                       steps=a.defense_steps, gen=gen)
    scenes[f"worst_hider|{hn}"] = v = per_scene((ts, xs), ([d], [1.0]))
    res["worst_hider"][hn] = v.mean().item()
    print(f"miss of camouflage {hn} vs a fresh detector: {v.mean():.3f}", flush=True)
    save_part()

alt_t, alt_d = base["alt_textures"], [load_det(sd, dev) for sd in base["alt_dets"]]
res["alt_matrix"] = [[per_scene(([t], [1.0]), ([d], [1.0])).mean().item() for d in alt_d] for t in alt_t]
np.savez_compressed(res_path.with_suffix(".npz"), **{k: v.numpy() for k, v in scenes.items()})
res_path.write_text(json.dumps(res, indent=1))
part.unlink(missing_ok=True)
print(f"saved {res_path}")
