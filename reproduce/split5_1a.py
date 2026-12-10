"""Wider XI-R split search on exact scores: e_i = (u - v t + w t^2) 1e-7, r_i = (r0 + r1 t) 1e-7, t = i/N.
usage: python split5_1a.py <base.npy> --x0 u,v,w,r0,r1 [--evals 400] [--tag sp5]"""
import os, sys, time
import numpy as np
from scipy.optimize import minimize
from stagger_1a import CAP, RUNS, TARGET, log, score

arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
tag = arg("--tag", "sp5")
a = np.load(sys.argv[1]).astype(np.int64)
N = len(a)
t = np.arange(N, dtype=np.float64) / N
af = a.astype(np.float64) * ((CAP * 0.999) / (float(a.max()) * (1 + 1e-4)))
b0 = score(a)[0]
best = [None, None]


def build(x):
    e = (x[0] - x[1] * t + x[2] * t * t) * 1e-7
    r = (x[3] + x[4] * t) * 1e-7
    h = np.empty(4 * N, dtype=np.float64)
    h[0::4] = af * (1 + e) * (1 + r)
    h[1::4] = af * (1 + e) * (1 - r)
    h[2::4] = af * (1 - e) * (1 + r)
    h[3::4] = af * (1 - e) * (1 - r)
    h = np.rint(h).astype(np.int64)
    assert h.min() >= 0 and h.max() <= CAP
    return h


n = [0]


def obj(x):
    h = build(x)
    b = score(h)[0]
    n[0] += 1
    if best[0] is None or b < best[0]:
        best[0], best[1] = b, np.array(x, dtype=float)
        np.save(os.path.join(RUNS, f"{tag}_best.npy"), h)
        with open(os.path.join(RUNS, f"{tag}_best_frac.txt"), "w") as fh:
            fh.write(f"N={4*N} x={list(map(float, x))}\n{b.numerator}/{b.denominator}\n{b.numerator * 10**24 // b.denominator}\n")
        log(tag, f"eval {n[0]} x=({', '.join(f'{v:.4f}' for v in x)}) exact={float(b):.18f} below_Geb={float(TARGET - b):+.4e}")
    return float(b - b0) * 1e15


x0 = np.array([float(s) for s in arg("--x0", "28.09,24.86,0,11.62,0").split(",")])
log(tag, f"base N={N} exact={float(b0):.18f}")
step = np.array([3.0, 3.0, 1.0, 1.5, 1.0])
t0 = time.time()
for rs in range(int(arg("--restarts", 8))):
    prev = best[0]
    simplex = np.vstack([x0] + [x0 + step * np.eye(5)[i] for i in range(5)])
    minimize(obj, x0, method="Nelder-Mead", options={"maxfev": int(arg("--evals", 400)), "initial_simplex": simplex,
                                                     "xatol": 0.01, "fatol": 0.02, "adaptive": True})
    x0 = best[1].copy()
    g = float(prev - best[0]) if prev is not None else 1.0
    log(tag, f"restart {rs} evals={n[0]} best x={list(map(float, best[1]))} exact={float(best[0]):.18f} below_Geb={float(TARGET - best[0]):+.4e} gain_this_restart={g:.3e} ({time.time()-t0:.0f}s)")
    if g < 2e-14:
        break
log(tag, "done")
