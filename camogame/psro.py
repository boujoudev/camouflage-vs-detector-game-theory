"""PSRO / Double Oracle [McMahan et al. 2003; Lanctot et al. 2017] on the camouflage game.
Pools of pure strategies grow by one best response per player and per iteration; the empirical meta-game
M[i, j] = miss rate of detector j on texture i (fixed evaluation scenes) is solved by the chosen meta-solver.
Exploitability of (x, y) = what each player gains by its new best response -- a lower bound of the true exploitability,
since the best responses are approximate."""
from __future__ import annotations
import copy
from pathlib import Path
import numpy as np
import torch
from .attack import best_response_texture
from .detector import Detector, miss_rate, plain_textures, train_detector
from .nash import solve_meta
from .scenes import TEX, sample_params, shape_masks


def run(train_bank, eval_bank, out, solver="lh", iters=12, seed=0, n_eval=500, br_steps=300, det_steps=300,
        init_det_steps=2000, pretrained=True, verbose=True):
    """Resumable: if `out` exists, the run continues from it.  Returns the final state dict."""
    dev, masks, out = train_bank.device, shape_masks(), Path(out)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    p_eval = sample_params(n_eval, torch.Generator().manual_seed(10_000 + seed), n_bg=len(eval_bank),
                           n_shapes=len(masks))
    new_det = lambda: Detector(pretrained).to(dev)
    payoff = lambda d, t: miss_rate(d, t, eval_bank, masks, p_eval)

    def save():
        torch.save(dict(textures=textures.cpu(), dets=[d.state_dict() for d in dets], M=M, log=log, plain_miss=plain_miss,
                        gen=gen.get_state(), solver=solver, seed=seed), out)

    if out.exists():
        st = torch.load(out, weights_only=False, map_location="cpu")
        textures, M, log, plain_miss = st["textures"].to(dev), st["M"], st["log"], st["plain_miss"]
        dets = []
        for sd in st["dets"]:
            dets.append(new_det()); dets[-1].load_state_dict(sd); dets[-1].eval()
        gen.set_state(st["gen"])
    else:
        noise = torch.rand(3, TEX, TEX, generator=gen)
        mean_bg = train_bank.mean((0, 2, 3)).cpu().view(3, 1, 1).expand(3, TEX, TEX)
        textures = torch.stack([noise, mean_bg]).to(dev)
        dets = [train_detector(new_det(), train_bank, masks, steps=init_det_steps, gen=gen)]
        M = np.array([[payoff(dets[0], t)] for t in textures])
        plain_miss = payoff(dets[0], plain_textures(n_eval, torch.Generator().manual_seed(20_000 + seed), dev))
        log = []
        if verbose:
            print(f"initial detector: miss rate on plain objects {plain_miss:.3f}, on M[:, 0] {M[:, 0].round(3)}", flush=True)
        save()

    while len(log) < iters:
        x, y = solve_meta(M, solver)
        v = float(x @ M @ y)
        t_new = best_response_texture(dets, y, train_bank, masks, steps=br_steps, gen=gen)
        d_new = train_detector(copy.deepcopy(dets[int(np.argmax(y))]), train_bank, masks, textures, x,
                               steps=det_steps, gen=gen)                           # warm start from the main detector
        textures = torch.cat([textures, t_new[None]])
        dets.append(d_new)
        row = np.array([payoff(d, t_new) for d in dets])
        col = np.array([payoff(d_new, t) for t in textures[:-1]])
        M = np.block([[M, col[:, None]], [row[None]]])
        gain_h, gain_s = float(M[-1, :-1] @ y) - v, v - float(x @ M[:-1, -1])
        log.append(dict(iter=len(log), value=v, expl=gain_h + gain_s, gain_hider=gain_h, gain_seeker=gain_s,
                        x=x.tolist(), y=y.tolist()))
        save()
        if verbose:
            print(f"[{solver} s{seed}] it {len(log):2d}  value {v:.3f}  expl {gain_h + gain_s:+.3f} "
                  f"(hider {gain_h:+.3f}, seeker {gain_s:+.3f})", flush=True)
    return torch.load(out, weights_only=False, map_location="cpu")
