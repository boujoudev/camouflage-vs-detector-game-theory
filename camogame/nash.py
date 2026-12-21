"""Meta-game solvers for the zero-sum camouflage game.  M[i, j] = payoff to the hider (row, maximiser) = miss rate of
detector j on texture i.  Every solver returns (x, y): mixed strategies of the hider and of the seeker."""
from __future__ import annotations
import numpy as np
from .lemke_howson import lemke_howson          # copied unchanged from project 1 (zsmeta/nash)


def exploitability(A, B, x, y):
    """Total gain available by deviating to a best response (0 <=> Nash equilibrium).  Same formula as P1/P2."""
    return float((A @ y).max() - x @ A @ y + (x @ B).max() - x @ B @ y)


def hedge(M, iters=5000):
    """Both players run Hedge against each other; the average strategies converge to a minimax pair [Freund & Schapire]."""
    m, n = M.shape
    eta = np.sqrt(8 * np.log(max(m, n, 2)) / iters)
    gx, gy = np.zeros(m), np.zeros(n)              # cumulative gains
    sx, sy = np.zeros(m), np.zeros(n)              # sums of strategies
    for _ in range(iters):
        x = np.exp(eta * (gx - gx.max())); x /= x.sum()
        y = np.exp(eta * (gy - gy.max())); y /= y.sum()
        gx += M @ y; gy -= x @ M
        sx += x; sy += y
    return sx / iters, sy / iters


def solve_meta(M, solver):
    M = np.asarray(M, float)
    if solver == "lh":
        x, y, _ = lemke_howson(M, -M)
        return x, y
    if solver == "hedge":
        return hedge(M)
    if solver == "uniform":                         # fictitious-play-like: every past strategy with equal weight
        return np.full(M.shape[0], 1 / M.shape[0]), np.full(M.shape[1], 1 / M.shape[1])
    raise ValueError(f"unknown meta-solver {solver!r}")
