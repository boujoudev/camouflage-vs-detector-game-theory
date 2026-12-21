import numpy as np
import pytest
import torch
from scipy.optimize import linprog
from camogame.attack import best_response_texture
from camogame.detector import Detector, hits, log_found, miss_rate
from camogame.nash import exploitability, solve_meta
from camogame.psro import run
from camogame.scenes import TEX, composite, sample_params, shape_masks

RPS = np.array([[0.0, -1, 1], [1, 0, -1], [-1, 1, 0]])
SHAPLEY_A = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]])


def lp_value(M):
    """Value of the zero-sum game for the row maximiser, by linear programming."""
    m, n = M.shape                                   # variables (x, v): max v s.t. x^T M >= v, sum x = 1
    res = linprog(np.r_[np.zeros(m), -1], A_ub=np.c_[-M.T, np.ones(n)], b_ub=np.zeros(n),
                  A_eq=np.r_[np.ones(m), 0][None], b_eq=[1], bounds=[(0, None)] * m + [(None, None)])
    return -res.fun


@pytest.mark.parametrize("M", [RPS, SHAPLEY_A - SHAPLEY_A.T])
def test_lh_solves_known_games(M):
    x, y = solve_meta(M, "lh")
    assert exploitability(M, -M, x, y) < 1e-8
    np.testing.assert_allclose(x, 1 / 3, atol=1e-8)


@pytest.mark.parametrize("seed", range(10))
def test_lh_and_hedge_match_lp_value(seed):
    M = np.random.default_rng(seed).uniform(0, 1, (6, 5))     # miss rates live in [0, 1]
    x, y = solve_meta(M, "lh")
    assert abs(x @ M @ y - lp_value(M)) < 1e-8
    xh, yh = solve_meta(M, "hedge")
    assert exploitability(M, -M, xh, yh) < 0.05


def test_composite_puts_texture_exactly_on_mask():
    gen = torch.Generator().manual_seed(0)
    bank = torch.rand(4, 3, 64, 64, generator=gen)
    p = sample_params(8, gen, n_bg=4)
    p["bright"][:] = 1; p["blur"][:] = 0
    tex = torch.full((3, TEX, TEX), 0.25)
    img, m = composite(bank, tex, p, shape_masks())
    assert (m.sum((1, 2, 3)) > 20).all()                       # every object is visible
    full, empty = m[:, 0] > 0.999, m[:, 0] < 1e-6
    assert torch.allclose(img.permute(0, 2, 3, 1)[full], torch.tensor(0.25))
    assert torch.equal(img.permute(0, 2, 3, 1)[empty], bank[p["bg"]].permute(0, 2, 3, 1)[empty])


def test_hits_and_log_found():
    m = torch.zeros(1, 1, 8, 8); m[0, 0, 2:4, 2:4] = 1
    logits = torch.zeros(1, 1, 8, 8); logits[0, 0, 3, 3] = 10
    assert hits(logits, m).item() and log_found(logits, m).item() > -0.01
    logits[0, 0, 3, 3] = 0; logits[0, 0, 6, 6] = 10
    assert not hits(logits, m).item() and log_found(logits, m).item() < -5


def test_best_response_lowers_detection():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    bank, masks = torch.rand(8, 3, 64, 64, generator=gen), shape_masks()
    det = Detector(pretrained=False).eval()
    p = sample_params(64, torch.Generator().manual_seed(1), n_bg=8)
    score = lambda t: log_found(det(composite(bank, t, p, masks)[0]), composite(bank, t, p, masks)[1]).mean().item()
    with torch.no_grad():
        before = score(torch.full((3, TEX, TEX), 0.5))
    tex = best_response_texture([det], [1.0], bank, masks, steps=40, gen=gen)
    with torch.no_grad():
        assert score(tex) < before
    assert 0 <= miss_rate(det, tex, bank, masks, p) <= 1


def test_psro_resume_is_identical(tmp_path):
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(0)
    train, ev = torch.rand(8, 3, 64, 64, generator=gen), torch.rand(8, 3, 64, 64, generator=gen)
    kw = dict(solver="lh", n_eval=16, br_steps=2, det_steps=2, init_det_steps=2, pretrained=False, verbose=False)
    fresh = run(train, ev, tmp_path / "a.pt", iters=2, **kw)
    run(train, ev, tmp_path / "b.pt", iters=1, **kw)
    resumed = run(train, ev, tmp_path / "b.pt", iters=2, **kw)
    assert fresh["M"].shape == (4, 3) and ((fresh["M"] >= 0) & (fresh["M"] <= 1)).all()
    np.testing.assert_array_equal(fresh["M"], resumed["M"])


def test_patterns_and_misses():
    from camogame.detector import misses
    from camogame.patterns import digital, palette, random_textures, woodland
    gen = torch.Generator().manual_seed(0)
    bank = torch.rand(4, 3, 64, 64, generator=gen)
    pal = palette(bank, gen)
    assert pal.shape == (4, 3) and (pal.sum(1).diff() >= 0).all()            # dark to light
    for t in [woodland(pal, gen), digital(pal, gen)]:
        assert t.shape == (3, TEX, TEX) and len(t.reshape(3, -1).T.unique(dim=0)) == 4
    r = random_textures(6, bank, gen)
    assert r.shape == (6, 3, TEX, TEX) and r.min() >= 0 and r.max() <= 1
    det, p = Detector(pretrained=False).eval(), sample_params(20, gen, n_bg=4)
    v = misses(det, r[0], bank, shape_masks(), p, batch=7)
    assert v.shape == (20,) and abs(v.mean().item() - miss_rate(det, r[0], bank, shape_masks(), p)) < 1e-9


def test_demo_render(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app import SHAPES, load, render
    gen = torch.Generator().manual_seed(0)
    bank = torch.rand(8, 3, 64, 64, generator=gen)
    run(bank, bank, tmp_path / "r.pt", iters=1, n_eval=8, br_steps=1, det_steps=1, init_det_steps=1,
        pretrained=False, verbose=False)
    camos, dets, _ = load(tmp_path / "r.pt")
    photo = (np.random.default_rng(0).uniform(0, 255, (90, 120, 3))).astype(np.uint8)   # non-square upload
    out = render(camos, dets, photo, next(iter(camos)), SHAPES[2], 0.1, -0.2, 0.3, 45, size=64)
    assert len(out) == 1 + len(dets) + 1 and all(o.shape == (64, 64, 3) and o.dtype == np.uint8 for o in out[:-1])
    assert "probabilité" in out[-1]


def test_demo_game_round(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app import click_to_position, judge, load, new_round
    gen = torch.Generator().manual_seed(0)
    bank = torch.rand(8, 3, 64, 64, generator=gen)
    run(bank, bank, tmp_path / "r.pt", iters=1, n_eval=8, br_steps=1, det_steps=1, init_det_steps=1,
        pretrained=False, verbose=False)
    _, dets, meta = load(tmp_path / "r.pt")
    rng = np.random.default_rng(0)
    rnd, scene = new_round(meta, bank, rng, size=64)
    assert scene.shape == (64, 64, 3) and scene.dtype == np.uint8
    r, c = map(int, (rnd["m"][0, 0] > 0.5).nonzero()[0])             # a pixel inside the object
    score = {}
    reveal, text = judge(rnd, dets, (c, r), rng, score)
    assert reveal.shape == (64, 64, 3) and score["Vous"] == [1, 1] and "Score" in text
    judge(rnd, dets, (0, 0) if rnd["m"][0, 0, 0, 0] < 0.5 else (63, 63), rng, score)
    assert score["Vous"][1] == 2 and set(score) == {"Vous", "IA simple", "IA de Nash"}
    assert click_to_position(np.zeros((100, 200, 3)), (100, 50)) == (0.0, 0.0)   # centre of a wide photo
    assert click_to_position(np.zeros((100, 200, 3)), (50, 0)) == (-0.8, -0.8)  # outside the square: clipped
