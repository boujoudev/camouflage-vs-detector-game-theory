"""Le jeu du camouflage : the demo app.  Three tabs:
  1. « Trouvez l'objet ! » — humans against the detectors: an object wears a camouflage drawn from the Nash mixture,
     the player clicks where it is, then the answer and the detectors' guesses are revealed; a scoreboard keeps count.
  2. « Cacher l'objet » — upload a photo (or take one with the webcam), click to place the camouflaged object, and see
     where each detector looks.
  3. « Comment le jeu a été résolu » — the Nash camouflages with their weights, exploitability along PSRO, figures.
Runs on CPU, offline once DTD is downloaded:
    python app.py --ckpt results/main/psro_lh_s0_256.pt --baselines results/main/baselines_s0_256.pt \
                  --figures results/main/figures          (--share on Colab prints a public link)"""
import argparse
import math
import os
import sys
from pathlib import Path
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from camogame.detector import Detector, hits
from camogame.nash import solve_meta
from camogame.patterns import digital, palette, woodland
from camogame.scenes import composite, load_backgrounds, shape_masks

SHAPES = ["ellipse", "boîte", "véhicule", "personne"]
PLAIN, NASH = "détecteur simple", "mélange de Nash des détecteurs (PSRO)"
GREEN, CYAN, RED, BLUE = (0, 1, 0), (0, 1, 1), (1, 0.2, 0.2), (0.3, 0.5, 1)


def load_det(sd):
    d = Detector(pretrained=False); d.load_state_dict(sd); return d.eval()


def load(ckpt, baselines=None):
    """Strategies of one PSRO run (+ baselines): camouflages {name: texture}, detectors {name: (dets, weights)},
    and the run itself (textures, final Nash mixtures x and y, log)."""
    st = torch.load(ckpt, weights_only=False, map_location="cpu")
    x, y = solve_meta(st["M"], st["solver"])
    gen = torch.Generator().manual_seed(0)
    pal = palette(st["textures"][1:2].expand(1, 3, 64, 64), gen)   # colours of the mean background (texture 1)
    pal = (pal + torch.linspace(-0.25, 0.25, 4)[:, None]).clamp(0, 1)  # spread into 4 tones, dark to light
    camos = {f"Nash n°{i} (poids x = {x[i]:.2f})": st["textures"][i] for i in np.argsort(-x) if x[i] > 1e-3}
    camos |= {"camouflage « woodland »": woodland(pal, gen), "camouflage « digital »": digital(pal, gen),
              "bruit aléatoire": st["textures"][0], "couleur unie (sans camouflage)": torch.full((3, 64, 64), 0.5)}
    dets = {PLAIN: ([load_det(st["dets"][0])], [1.0]), NASH: ([load_det(sd) for sd in st["dets"]], list(y))}
    if baselines:
        dets["détecteur augmenté"] = ([load_det(torch.load(baselines, weights_only=False, map_location="cpu")["aug_det"])], [1.0])
    return camos, dets, dict(textures=st["textures"], x=x, y=y, log=st["log"])


def to_scene(photo, size):
    """HxWx3 uint8 photo -> (1, 3, size, size) tensor: centre square, resized."""
    return TF.to_tensor(TF.resize(TF.center_crop(Image.fromarray(photo), min(photo.shape[:2])), [size, size],
                                  antialias=True))[None]


def params(shape, cx, cy, scale, angle_deg, bright=1.0):
    t = lambda v: torch.tensor([v])
    return dict(bg=t(0), shape=t(shape), cx=t(float(cx)), cy=t(float(cy)), s=t(float(scale)),
                angle=t(math.radians(angle_deg)), bright=t(bright), blur=t(0))


def outline(out, mask):
    edge = (mask > 0.5) ^ (torch.nn.functional.max_pool2d(mask[None, None].float(), 3, 1, 1)[0, 0] > 0.5)
    out[edge.numpy()] = GREEN


def cross(out, r, c, colour, k=6):
    out[max(r - k, 0):r + k + 1, max(c - 1, 0):c + 2] = colour
    out[max(r - 1, 0):r + 2, max(c - k, 0):c + k + 1] = colour


def overlay(img, prob, mask):
    """Scene blended with the heatmap (inferno), object outline in green, detector's guess as a white cross."""
    out = 0.45 * img + 0.55 * matplotlib.colormaps["inferno"]((prob / prob.max()).numpy())[..., :3]
    outline(out, mask)
    cross(out, *np.unravel_index(int(prob.argmax()), prob.shape), (1, 1, 1))
    return (out * 255).astype(np.uint8)


@torch.no_grad()
def render(camos, dets, photo, camo, shape, cx, cy, scale, angle, size=256):
    """Tab 2.  Returns the scene, one heatmap overlay per detector strategy, and a verdict text."""
    img, m = composite(to_scene(photo, size), camos[camo], params(SHAPES.index(shape), cx, cy, scale, angle),
                       shape_masks())
    scene, outs, lines = img[0].permute(1, 2, 0).numpy(), [], []
    for name, (ds, ws) in dets.items():
        prob, found = torch.zeros(size, size), 0.0
        for d, w in zip(ds, ws):
            if w > 1e-3:
                logits = d(img)
                prob += w * torch.softmax(logits.flatten(), 0).view(size, size)
                found += w * hits(logits, m).float().item()
        outs.append(overlay(scene, prob, m[0, 0]))
        lines.append(f"- **{name}** : objet trouvé avec probabilité **{found:.0%}**")
    return [(scene * 255).astype(np.uint8)] + outs + ["\n".join(lines)]


def click_to_position(photo, xy):
    """Pixel clicked on the uploaded photo -> object centre in the scene's [-1, 1] coordinates (centre square)."""
    h, w = photo.shape[:2]; side = min(h, w)
    to = lambda v, off: float(np.clip(2 * (v - off) / side - 1, -0.8, 0.8))
    return to(xy[0], (w - side) // 2), to(xy[1], (h - side) // 2)


@torch.no_grad()
def new_round(run, bank, rng, size=256):
    """Tab 1.  A random scene whose object wears a camouflage drawn from the Nash mixture x."""
    i = int(rng.choice(len(run["x"]), p=run["x"] / run["x"].sum()))
    p = params(int(rng.integers(4)), rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(0.18, 0.28),
               rng.uniform(-180, 180), rng.uniform(0.85, 1.15))
    img, m = composite(bank[int(rng.integers(len(bank)))][None], run["textures"][i], p, shape_masks())
    return dict(img=img, m=m, texture=i), (img[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)


@torch.no_grad()
def judge(rnd, dets, xy, rng, score):
    """Tab 1.  The player clicked xy = (column, row).  The simple detector and one detector drawn from the Nash mixture
    y (the seeker's mixed strategy) also guess.  Updates score {player: [found, rounds]} and returns the reveal."""
    img, m = rnd["img"], rnd["m"][0, 0]
    out = img[0].permute(1, 2, 0).numpy().copy()
    outline(out, m)
    (pd,), _ = dets[PLAIN]
    nd, ny = dets[NASH]
    j = int(rng.choice(len(ny), p=np.array(ny) / sum(ny)))
    guesses = {"Vous": (int(xy[1]), int(xy[0]), CYAN)}
    for name, d, colour in [("IA simple", pd, RED), ("IA de Nash", nd[j], BLUE)]:
        guesses[name] = (*np.unravel_index(int(d(img).flatten().argmax()), m.shape), colour)
    lines = []
    for name, (r, c, colour) in guesses.items():
        found = bool(m[min(r, m.shape[0] - 1), min(c, m.shape[1] - 1)] > 0.5)
        score.setdefault(name, [0, 0]); score[name][0] += found; score[name][1] += 1
        cross(out, r, c, colour)
        lines.append(f"- **{name}** : {'✅ trouvé' if found else '❌ raté'}")
    board = " · ".join(f"**{n}** {f}/{t}" for n, (f, t) in score.items())
    text = ("\n".join(lines) + f"\n\n(IA de Nash : détecteur n°{j} tiré selon le mélange y)\n\n"
            f"### Score : {board}\n\nCroix : cyan = vous, rouge = IA simple, bleu = IA de Nash ; contour vert = l'objet.")
    return (out * 255).astype(np.uint8), text


def game_figure(run):
    """Tab 3.  Exploitability and value along PSRO iterations."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    it = range(1, len(run["log"]) + 1)
    ax.plot(it, [e["expl"] for e in run["log"]], marker="o", label="exploitabilité")
    ax.plot(it, [e["value"] for e in run["log"]], marker="s", label="valeur (taux de non-détection)")
    ax.set(xlabel="itération PSRO", ylim=(0, 1)); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    return fig


def tex_image(t, k=4):
    return (t.permute(1, 2, 0).numpy().repeat(k, 0).repeat(k, 1) * 255).astype(np.uint8)


if __name__ == "__main__":
    import gradio as gr
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="psro_lh_s0_256.pt")
    ap.add_argument("--baselines", help="baselines_s0_256.pt: adds the augmented detector")
    ap.add_argument("--figures", help="figures folder written by analyze.py: shown in tab 3")
    ap.add_argument("--photos", default="dtd", help="backgrounds of tab 1: 'dtd' (test split) or a folder of photos")
    ap.add_argument("--size", type=int, default=256, help="image size used for training")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    camos, dets, run = load(a.ckpt, a.baselines)
    bank = load_backgrounds(a.photos, 80, a.size, seed=1, split="test")
    rng = np.random.default_rng()

    with gr.Blocks(title="Le jeu du camouflage") as demo:
        gr.Markdown("# 🎯 Le jeu du camouflage\n**Camoufleur contre détecteur** : un jeu à somme nulle, "
                    "résolu par PSRO et notre Lemke-Howson. Le camoufleur choisit la texture de l'objet, "
                    "le détecteur cherche l'objet ; à l'équilibre de Nash, chacun joue un *mélange*.")
        with gr.Tab("🔍 Trouvez l'objet !"):
            gr.Markdown("Un objet est caché avec un camouflage de l'équilibre de Nash. **Cliquez dessus.** "
                        "Deux IA cherchent aussi : le détecteur simple et le mélange de Nash des détecteurs.")
            rnd, score = gr.State(None), gr.State({})
            with gr.Row():
                play = gr.Image(label="Où est l'objet ?", interactive=False, height=520)
                with gr.Column():
                    result = gr.Markdown("Cliquez sur **Nouvelle manche**.")
                    nxt = gr.Button("Nouvelle manche", variant="primary")
                    gr.Button("Remettre le score à zéro").click(lambda: ({}, "Score remis à zéro."),
                                                                 outputs=[score, result])

            def start(_):
                r, scene = new_round(run, bank, rng, a.size)
                return r, scene, "**Cliquez sur l'objet caché.**"

            def guess(r, s, evt: gr.SelectData):
                if r is None or r.get("done"):
                    return r, gr.update(), "Cliquez sur **Nouvelle manche**.", s
                reveal, text = judge(r, dets, evt.index, rng, s)
                return {**r, "done": True}, reveal, text, s

            nxt.click(start, rnd, [rnd, play, result])
            play.select(guess, [rnd, score], [rnd, play, result, score])

        with gr.Tab("🫥 Cacher l'objet"):
            gr.Markdown("Chargez une photo **ou prenez-en une avec la webcam**, puis **cliquez sur la photo** pour "
                        "y placer l'objet camouflé. Croix blanche = réponse du détecteur, contour vert = l'objet.")
            with gr.Row():
                with gr.Column():
                    photo = gr.Image(label="Votre photo (cliquez pour placer l'objet)", type="numpy",
                                     sources=["upload", "webcam", "clipboard"])
                    camo = gr.Dropdown(list(camos), value=next(iter(camos)), label="Camouflage")
                    shape = gr.Radio(SHAPES, value="véhicule", label="Forme de l'objet")
                    cx = gr.Slider(-0.8, 0.8, 0.0, label="position horizontale")
                    cy = gr.Slider(-0.8, 0.8, 0.0, label="position verticale")
                    scale = gr.Slider(0.15, 0.4, 0.25, label="taille")
                    angle = gr.Slider(-180, 180, 0, label="rotation (degrés)")
                    go = gr.Button("Cacher l'objet", variant="primary")
                with gr.Column():
                    outs = [gr.Image(label="Scène")] + [gr.Image(label=n) for n in dets] + [gr.Markdown()]
            inputs = [photo, camo, shape, cx, cy, scale, angle]
            show = lambda *v: render(camos, dets, *v, size=a.size) if v[0] is not None else [None] * len(outs)
            go.click(show, inputs, outs)
            def place(p, evt: gr.SelectData):
                return click_to_position(p, evt.index)

            photo.select(place, photo, [cx, cy]).then(show, inputs, outs)
            for c in [camo, shape, scale, angle]:
                c.change(show, inputs, outs)

        with gr.Tab("🧠 Comment le jeu a été résolu"):
            gr.Markdown(f"**PSRO** : à chaque itération, chaque joueur ajoute une meilleure réponse au mélange de "
                        f"l'autre ; le méta-jeu est résolu par **Lemke-Howson**. Après {len(run['log'])} itérations, "
                        f"l'équilibre mélange **{int((run['x'] > 1e-3).sum())} camouflages** et "
                        f"**{int((run['y'] > 1e-3).sum())} détecteurs**.")
            gr.Plot(game_figure(run), label="Exploitabilité (0 = équilibre de Nash) et valeur du jeu")
            gr.Gallery([(tex_image(run["textures"][i]), f"x = {run['x'][i]:.2f}")
                        for i in np.argsort(-run["x"]) if run["x"][i] > 1e-3],
                       label="Camouflages de l'équilibre et leur probabilité", columns=6, height="auto")
            if a.figures and Path(a.figures).is_dir():
                for f in ["exploitability", "metagame", "cycling", "gallery"]:
                    if (Path(a.figures) / f"{f}.png").exists():
                        gr.Image(str(Path(a.figures) / f"{f}.png"), label=f, interactive=False)
    demo.launch(share=a.share, theme=gr.themes.Soft())
