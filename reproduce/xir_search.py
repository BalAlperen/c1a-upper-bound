"""XI-R-type two-level split (after [Geb2026xir]) of a C_1a step witness, parameters searched by exact score.

h_{4i+s} = round(c * a_i * (1 + eps_i * sA) * (1 + r * sB)),  eps_i = u - v*i,
s = 0,1,2,3 -> (sA, sB) = (+,+), (+,-), (-,+), (-,-).   N -> 4N.
Every candidate is scored EXACTLY (stagger_1a.score); Nelder-Mead in scaled units.
usage: python xir_search.py <base.npy> [--tag xir] [--x0 u7,vN7,r7] [--iters 60]
  u7 = u/1e-7, vN7 = v*N/1e-7, r7 = r/1e-7.  Saves runs/<tag>_best.npy (N = 4 * base N).
"""
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

from stagger_1a import CAP, RUNS, log, score

arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
a = np.load(sys.argv[1]).astype(np.int64)
N = len(a)
tag = arg("--tag", "xir")
c = (CAP * 0.999) / (float(a.max()) * (1 + 1e-5))
idx = np.arange(N, dtype=np.float64)
af = a.astype(np.float64) * c


def build(x):
    u, v, r = x[0] * 1e-7, x[1] * 1e-7 / N, x[2] * 1e-7
    e = u - v * idx
    h = np.empty(4 * N, dtype=np.float64)
    h[0::4] = af * (1 + e) * (1 + r)
    h[1::4] = af * (1 + e) * (1 - r)
    h[2::4] = af * (1 - e) * (1 + r)
    h[3::4] = af * (1 - e) * (1 - r)
    h = np.rint(h).astype(np.int64)
    assert h.min() >= 0 and h.max() <= CAP
    return h


b0 = score(a)[0]
best = [None, None]
cache = {}


def obj(x):
    key = tuple(np.round(x, 6))
    if key in cache:
        return cache[key]
    t = time.time()
    h = build(x)
    b = score(h)[0]
    val = float(b - b0) * 1e15
    cache[key] = val
    if best[0] is None or b < best[0]:
        best[0], best[1] = b, x.copy()
        np.save(os.path.join(RUNS, f"{tag}_best.npy"), h)
        with open(os.path.join(RUNS, f"{tag}_best_frac.txt"), "w") as fh:
            fh.write(f"N={4*N} x={list(x)}\n{b.numerator}/{b.denominator}\n{float(b):.18f}\n")
    log(tag, f"x=({x[0]:.4f},{x[1]:.4f},{x[2]:.4f}) d={val:+.4f}e-15 best={float(best[0]-b0)*1e15:+.4f}e-15 ({time.time()-t:.0f}s)")
    return val


log(tag, f"base N={N} exact={float(b0):.18f} scale c={c:.6f}")
x0 = np.array([float(s) for s in arg("--x0", "4.6,3.5,1.5").split(",")])
for probe in ([0, 0, 0], [0, 0, x0[2]], [x0[0], 0, 0], list(x0)):
    obj(np.array(probe, dtype=float))
res = minimize(obj, x0, method="Nelder-Mead",
               options={"maxfev": int(arg("--iters", 60)), "initial_simplex": np.array(
                   [x0, x0 + [1.5, 0, 0], x0 + [0, 1.5, 0], x0 + [0, 0, 1.0]]), "xatol": 0.05, "fatol": 0.05})
log(tag, f"done best x={list(best[1])} exact={float(best[0]):.18f} gain_vs_base={float(b0-best[0]):.3e}")
