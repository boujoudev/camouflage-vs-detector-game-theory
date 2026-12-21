"""Figures, tables and statistical tests from the outputs of run_psro.py, run_baselines.py and evaluate.py.
Writes to <out>/figures/: exploitability.png, metagame.png, cycling.png, gallery.png, tables.md.
Statistics as in P1: mean ± sd over seeds; paired Wilcoxon tests over evaluation scenes (per seed), Holm-corrected."""
import argparse
import os
import sys
from pathlib import Path
import json
import numpy as np
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import torch
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camogame.detector import Detector
from camogame.nash import exploitability, solve_meta
from camogame.scenes import cached_backgrounds, composite, sample_params, shape_masks

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, default=256)
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--solvers", default="lh,hedge,uniform")
ap.add_argument("--backgrounds", default="dtd", help="which evaluate.py results to tabulate")
ap.add_argument("--n-train", type=int, default=1500)
ap.add_argument("--n-eval-bg", type=int, default=500)
ap.add_argument("--out", default="results")
a = ap.parse_args()

out, seeds, solvers = Path(a.out), [int(s) for s in a.seeds.split(",")], a.solvers.split(",")
bg_name = Path(a.backgrounds).name
fig_dir = out / ("figures" if bg_name == "dtd" else f"figures_{bg_name}")      # COCO results do not overwrite DTD ones
fig_dir.mkdir(parents=True, exist_ok=True)
NAMES = {"lh": "PSRO + Lemke-Howson", "hedge": "PSRO + Hedge", "uniform": "PSRO uniforme (fictitious play)"}
runs = {(s, k): torch.load(f, weights_only=False, map_location="cpu") for s in solvers for k in seeds
        if (f := out / f"psro_{s}_s{k}_{a.size}.pt").exists()}
evals = {k: (json.loads(f.read_text()), np.load(f.with_suffix(".npz"))) for k in seeds
         if (f := out / f"eval_s{k}_{a.size}_{bg_name}.json").exists()}
transfers = {k: (json.loads(f.read_text()), np.load(f.with_suffix(".npz"))) for k in seeds
             if (f := out / f"transfer_s{k}_{a.size}.json").exists() and bg_name == "dtd"}
print(f"{len(runs)} PSRO runs, {len(evals)} evaluations")
md = []
def holm(ps):
    """Holm step-down adjusted p-values."""
    order, adj, run_max = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = run_max
    return adj


def wilcoxon_row(ref, others, sign):
    """'+ (p)' / '− (p)' / '= (p)' for ref vs each other per-scene vector; sign=+1 if higher is better for ref."""
    ps, signs = [], []
    for o in others:
        d = ref - o
        ps.append(wilcoxon(d).pvalue if np.any(d != 0) else 1.0); signs.append(sign * np.sign(d.mean()))
    return [f"{'+' if p < 0.05 and sg > 0 else '−' if p < 0.05 else '='} ({p:.3g})" for p, sg in zip(holm(np.array(ps)), signs)]


ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}" if len(v) > 1 else f"{np.mean(v):.3f}"

# 1. Exploitability and value along PSRO iterations (mean ± sd over seeds)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
md += ["## Convergence de PSRO", "", "| Méta-solveur | graines | exploitabilité finale | valeur finale | "
       "exploitabilité de (x, y) dans le méta-jeu final |", "|---|---|---|---|---|"]
for s in solvers:
    ks = [k for k in seeds if (s, k) in runs]
    if not ks:
        continue
    for ax, key in zip(axes, ["expl", "value"]):
        curves = [[e[key] for e in runs[s, k]["log"]] for k in ks]
        L = min(map(len, curves)); c = np.array([cv[:L] for cv in curves])
        ax.plot(range(1, L + 1), c.mean(0), marker="o", label=NAMES[s])
        ax.fill_between(range(1, L + 1), c.mean(0) - c.std(0), c.mean(0) + c.std(0), alpha=0.2)
    meta = [exploitability(runs[s, k]["M"], -runs[s, k]["M"], *solve_meta(runs[s, k]["M"], s)) for k in ks]
    md.append(f"| {NAMES[s]} | {len(ks)} | {ms([runs[s, k]['log'][-1]['expl'] for k in ks])} | "
              f"{ms([runs[s, k]['log'][-1]['value'] for k in ks])} | {ms(meta)} |")
axes[0].set(xlabel="itération PSRO", ylabel="exploitabilité (borne inférieure)", title="Exploitabilité")
axes[1].set(xlabel="itération PSRO", ylabel="valeur du méta-jeu (taux de non-détection)", title="Valeur")
for ax in axes:
    ax.grid(alpha=0.3); ax.legend(); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
fig.tight_layout(); fig.savefig(fig_dir / "exploitability.png", dpi=150); plt.close(fig)

# 2. Final meta-game of PSRO + Lemke-Howson, first seed, with the Nash mixtures in the margins
if ("lh", seeds[0]) in runs:
    M = runs["lh", seeds[0]]["M"]; x, y = solve_meta(M, "lh")
    fig = plt.figure(figsize=(7, 6.5))
    g = fig.add_gridspec(2, 2, width_ratios=[5, 1], height_ratios=[1, 5], wspace=0.05, hspace=0.05)
    ax = fig.add_subplot(g[1, 0]); im = ax.imshow(M, cmap="magma", vmin=0, vmax=1, aspect="auto")
    ax.set(xlabel="détecteur j (ordre d'ajout)", ylabel="camouflage i (ordre d'ajout)",
           xticks=range(M.shape[1]), yticks=range(M.shape[0]))
    top, right = fig.add_subplot(g[0, 0], sharex=ax), fig.add_subplot(g[1, 1], sharey=ax)
    top.bar(range(len(y)), y, color="tab:blue"); top.set_ylabel("y (détecteurs)")
    right.barh(range(len(x)), x, color="tab:red"); right.set_xlabel("x (camouflages)")
    top.tick_params(labelbottom=False); right.tick_params(labelleft=False)
    fig.colorbar(im, ax=ax, location="bottom", label="M[i, j] = taux de non-détection", shrink=0.8)
    fig.suptitle("Méta-jeu final (PSRO + Lemke-Howson) et équilibre de Nash (marges)")
    fig.savefig(fig_dir / "metagame.png", dpi=150, bbox_inches="tight"); plt.close(fig)

if evals:
    # 3. Cycling of naive alternating best responses
    A = np.array(evals[seeds[0]][0]["alt_matrix"])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(A, cmap="magma", vmin=0, vmax=1, aspect="auto")
    ax.set(xlabel="détecteur après le tour j (0 = initial)", ylabel="camouflage du tour i (1 = premier)",
           title="Alternance naïve : camouflage i contre détecteur j", xticks=range(A.shape[1]),
           yticks=range(len(A)), yticklabels=range(1, len(A) + 1))
    fig.colorbar(im, label="taux de non-détection"); fig.tight_layout()
    fig.savefig(fig_dir / "cycling.png", dpi=150); plt.close(fig)
    forget = [np.mean([row[-1] for row in evals[k][0]["alt_matrix"][:-1]]) for k in evals]   # last detector vs older textures

    # 4. Tables, mean ± sd over seeds
    res = [r for r, _ in evals.values()]
    hs, ss = list(res[0]["cross"]), list(res[0]["cross"][next(iter(res[0]["cross"]))])
    md += ["", "## Évaluation croisée : taux de non-détection (camouflage en ligne, détecteur en colonne)", "",
           "| camouflage \\ détecteur | " + " | ".join(ss) + " |", "|---" * (len(ss) + 1) + "|"]
    md += [f"| {h} | " + " | ".join(ms([r["cross"][h][s] for r in res]) for s in ss) + " |" for h in hs]
    md += ["", "## Test « red team » : nouvelle attaque contre chaque détecteur (plus bas = détecteur plus robuste)", "",
           "| détecteur | non-détection sous la pire attaque |", "|---|---|"]
    md += [f"| {s} | {ms([r['worst_seeker'][s] for r in res])} |" for s in ss]
    md += ["", "## Nouveau détecteur contre chaque camouflage (plus haut = camouflage plus robuste)", "",
           "| camouflage | non-détection par un détecteur entraîné contre lui |", "|---|---|"]
    md += [f"| {h} | {ms([r['worst_hider'][h] for r in res])} |" for h in hs]
    md += ["", f"Alternance naïve : le dernier détecteur manque en moyenne {ms(forget)} des camouflages "
           "des tours précédents (oubli, cycle)."]

    # 5. Paired Wilcoxon over scenes, PSRO + LH against every other strategy, Holm over the comparisons of a seed
    for kind, names, better in [("worst_seeker", ss, "moins"), ("worst_hider", hs, "plus")]:
        if "psro_lh" not in names:
            continue
        others = [n for n in names if n != "psro_lh"]
        md += ["", f"## Wilcoxon apparié sur les scènes : psro_lh contre les autres ({kind}; "
               f"+ = psro_lh significativement meilleur, − = moins bon, = : non significatif ; p corrigé de Holm)", "",
               "| contre | " + " | ".join(f"graine {k}" for k in evals) + " |", "|---" * (len(evals) + 1) + "|"]
        cells = {n: [] for n in others}
        for k, (_, sc) in evals.items():                         # lower miss = better detector; higher = better camouflage
            row = wilcoxon_row(sc[f"{kind}|psro_lh"], [sc[f"{kind}|{n}"] for n in others], -1 if kind == "worst_seeker" else 1)
            for n, c in zip(others, row):
                cells[n].append(c)
        md += [f"| {n} | " + " | ".join(cells[n]) + " |" for n in others]

if transfers:
    res = [r for r, _ in transfers.values()]
    hs, ts = list(res[0]), list(res[0][next(iter(res[0]))])
    md += ["", "## Transfert vers une architecture jamais vue (MobileNetV3) : taux de non-détection", "",
           "| camouflage | " + " | ".join(ts) + " |", "|---" * (len(ts) + 1) + "|"]
    md += [f"| {h} | " + " | ".join(ms([r[h][t] for r in res]) for t in ts) + " |" for h in hs]
    for t in ts:
        others = [h for h in hs if h != "psro_lh"]
        md += ["", f"Wilcoxon apparié, psro_lh contre les autres camouflages face à {t} (+ = psro_lh trompe "
               "significativement plus ; p corrigé de Holm)", "",
               "| contre | " + " | ".join(f"graine {k}" for k in transfers) + " |", "|---" * (len(transfers) + 1) + "|"]
        rows = [wilcoxon_row(sc[f"psro_lh|{t}"], [sc[f"{h}|{t}"] for h in others], 1) for _, sc in transfers.values()]
        md += [f"| {h} | " + " | ".join(r[i] for r in rows) + " |" for i, h in enumerate(others)]

# 6. Gallery: Nash camouflages of PSRO + LH (first seed) on evaluation scenes, with the main Nash detector's heatmap
if ("lh", seeds[0]) in runs:
    st = runs["lh", seeds[0]]; x, y = solve_meta(st["M"], "lh")
    sup = [i for i in np.argsort(-x) if x[i] > 1e-3][:6]
    det = Detector(pretrained=False); det.load_state_dict(st["dets"][int(np.argmax(y))]); det.eval()
    _, ev = cached_backgrounds(a.backgrounds, a.size, a.n_train, a.n_eval_bg, a.out)
    p = sample_params(len(sup), torch.Generator().manual_seed(7), n_bg=len(ev), scale=(0.28, 0.32))
    with torch.no_grad():
        img, m = composite(ev, st["textures"][sup], p, shape_masks())
        heat = torch.softmax(det(img).flatten(1), 1).view(len(sup), a.size, a.size)
    fig, axes = plt.subplots(3, len(sup), figsize=(2.6 * len(sup), 8), squeeze=False)
    for c, i in enumerate(sup):
        axes[0, c].imshow(st["textures"][i].permute(1, 2, 0)); axes[0, c].set_title(f"x = {x[i]:.2f}")
        axes[1, c].imshow(img[c].permute(1, 2, 0)); axes[1, c].contour(m[c, 0], [0.5], colors="lime", linewidths=0.6)
        axes[2, c].imshow(img[c].permute(1, 2, 0)); axes[2, c].imshow(heat[c], cmap="inferno", alpha=0.6)
    for ax in axes.flat:
        ax.axis("off")
    for r, t in enumerate(["camouflage (poids de Nash)", "scène (contour vert = objet)",
                           "carte de chaleur du détecteur principal"]):
        axes[r, 0].text(-0.1, 0.5, t, transform=axes[r, 0].transAxes, rotation=90, va="center", ha="right")
    fig.suptitle("Camouflages du support de l'équilibre (PSRO + Lemke-Howson)")
    fig.tight_layout(); fig.savefig(fig_dir / "gallery.png", dpi=150); plt.close(fig)

(fig_dir / "tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md)); print(f"\nfigures and tables in {fig_dir}")
