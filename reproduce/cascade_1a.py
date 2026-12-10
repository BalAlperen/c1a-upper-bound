"""C_1a coarse-lattice split cascade (XI-R splits after [Geb2026xir], tuned on exact scores).

base = exact block sums (x BLOCK) of a fine witness; then per level N -> 4N:
  split:  h_{4i+s} = rint(c a_i (1 +/- e_i)(1 +/- r)),  e_i = u - v i,  (u, vN, r) by Nelder-Mead
          on EXACT scores (stagger_1a.score);
  polish: staggered pair-transfer rounds on exact gaps (stagger_1a.inner), exact accept only.
Every stage is saved to runs/<tag>_<stage>.npy with its exact fraction.

usage: python cascade_1a.py <fine.npy> --block 8 --levels 2 [--prepolish 0] [--x0 13,8,4.9]
       [--x1 7.6,4.9,2.2] [--evals 80] [--rounds 10] [--T 1e-14] [--tag cas]
"""
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

from stagger_1a import CAP, RUNS, TARGET, apply_moves, inner, log, score

arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
tag = arg("--tag", "cas")


def save(stage, a, b, extra=""):
    np.save(os.path.join(RUNS, f"{tag}_{stage}.npy"), a)
    with open(os.path.join(RUNS, f"{tag}_{stage}_frac.txt"), "w") as fh:
        fh.write(f"N={len(a)} {extra}\n{b.numerator}/{b.denominator}\n{b.numerator * 10**24 // b.denominator}\n")


def build(a, x):
    N = len(a)
    c = (CAP * 0.999) / (float(a.max()) * (1 + 1e-4))
    af = a.astype(np.float64) * c
    u, v, r = x[0] * 1e-7, x[1] * 1e-7 / N, x[2] * 1e-7
    e = u - v * np.arange(N, dtype=np.float64)
    h = np.empty(4 * N, dtype=np.float64)
    h[0::4] = af * (1 + e) * (1 + r)
    h[1::4] = af * (1 + e) * (1 - r)
    h[2::4] = af * (1 - e) * (1 + r)
    h[3::4] = af * (1 - e) * (1 - r)
    h = np.rint(h).astype(np.int64)
    assert h.min() >= 0 and h.max() <= CAP
    return h


def split(a, x0, evals, stage):
    b0 = score(a)[0]
    best = [None, None, None]

    def obj(x):
        if min(x) < 0:
            return 1e6
        h = build(a, x)
        b = score(h)[0]
        if best[0] is None or b < best[0]:
            best[0], best[1], best[2] = b, np.array(x, dtype=float), h
        return float(b - b0) * 1e15

    x0 = np.array(x0, dtype=float)
    simplex = np.array([x0, x0 * [1.25, 1, 1], x0 * [1, 1.25, 1], x0 * [1, 1, 1.25]])
    t = time.time()
    minimize(obj, x0, method="Nelder-Mead",
             options={"maxfev": evals, "initial_simplex": simplex, "xatol": 0.02, "fatol": 0.05})
    log(tag, f"{stage}: N={len(best[2])} x=({best[1][0]:.4f},{best[1][1]:.4f},{best[1][2]:.4f}) "
             f"exact={float(best[0]):.18f} split_gain={float(b0 - best[0]):.3e} "
             f"below_Geb={float(TARGET - best[0]):+.3e} ({time.time()-t:.0f}s)")
    save(stage, best[2], best[0], f"x={list(best[1])}")
    return best[2], best[1]


def polish(a, T, Tmin, rounds, maxiter, stage, off0=1):
    b0, gaps, _, _, S = score(a)
    best_b, best_a = b0, a
    stall = 0
    for r in range(rounds):
        t = time.time()
        offset = (r + off0) % 2
        p, d, nit = inner(best_a, S, gaps, offset, T, maxiter)
        cand = apply_moves(best_a, S, p, d)
        b, g2, _, _, _ = score(cand)
        gain = float(best_b - b)
        if b < best_b:
            best_b, best_a, gaps = b, cand, g2
            flag = "ok"
            if gain < T / 10:
                T = max(T / 2, Tmin)
        else:
            T = max(T / 2, Tmin)
            flag = "rej"
        stall = stall + 1 if gain < 3e-16 else 0
        log(tag, f"{stage} r{r} off={offset} nit={nit} {flag} exact={float(best_b):.18f} "
                 f"stage_gain={float(b0 - best_b):.3e} below_Geb={float(TARGET - best_b):+.3e} T={T:.1e} ({time.time()-t:.0f}s)")
        if stall >= 4:
            break
    save(stage, best_a, best_b)
    return best_a


fine = np.load(sys.argv[1]).astype(np.int64)
block = int(arg("--block", 8))
a = fine.reshape(-1, block).sum(1) if block > 1 else fine
if a.max() > CAP:  # block sums may exceed the scorer's height cap: rescale (changes the function slightly)
    a = np.rint(a.astype(np.float64) * (CAP * 0.999 / float(a.max()))).astype(np.int64)
bf, bb = score(fine)[0], score(a)[0]
log(tag, f"fine N={len(fine)} exact={float(bf):.18f}; base N={len(a)} exact={float(bb):.18f} "
         f"(block-sum loss {float(bb - bf):+.3e}) below_Geb={float(TARGET - bb):+.3e}")
save("base", a, bb)
T, rounds, evals = float(arg("--T", 1e-14)), int(arg("--rounds", 10)), int(arg("--evals", 80))
if int(arg("--prepolish", 0)):
    a = polish(a, 1e-15, 1e-17, int(arg("--prepolish", 0)), 300, "prepol", off0=0)
xs = [[float(s) for s in arg("--x0", "13,8,4.9").split(",")], [float(s) for s in arg("--x1", "7.6,4.9,2.2").split(",")],
      [float(s) for s in arg("--x2", "4.5,3,1.2").split(",")]]
for lvl in range(int(arg("--levels", 2))):
    a, x = split(a, xs[min(lvl, 2)], evals, f"L{lvl}split")
    a = polish(a, T, 1e-17, rounds, 300, f"L{lvl}pol")
log(tag, "cascade done")
