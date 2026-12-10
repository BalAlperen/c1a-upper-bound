"""C_1a (Sidon autocorrelation) upper bound: staggered pair transfers on an EXACT integer base.

Witness: N equal steps on [-1/4,1/4], integer heights a_i >= 0, S = sum a_i.
Bound = 2 N max_k M_k / S^2, M_k = sum_i a_i a_{k-i} (k = 0..2N-2), exactly as in the 1a table.
Pair moves (+d at p, -d at p+1) keep S fixed, so only max_k M_k matters.

Each round: exact M (limb-split float FFT, every limb product exact), exact per-lag gaps
g_k = (M_k - M_max) * 2N/S^2 in float64 (precision of the GAP, not of M), then L-BFGS-B on
T*logsumexp((g + inc(d))/T) with inc = (2/N) irfft(2 H0 Fd + Fd^2) in units h = a N / S,
round back to integers, rescore exactly, keep only if the exact bound decreases.

usage: python stagger_1a.py <heights.i64le.gz | .npy> [--up K] [--T 1e-14] [--Tmin 1e-17] [--rounds 20]
       [--maxiter 300] [--tag t] [--off0 0] [--selftest NUM/DEN]
"""
import gzip
import os
import sys
import time
from fractions import Fraction

import numpy as np
import torch
from scipy.optimize import Bounds, minimize

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
os.makedirs(RUNS, exist_ok=True)
CAP = 1 << 52
# best recorded 1a upper bound to beat (table, 10 Dec 2026): [Geb2026xir], exact quotient from the 1a page.
TARGET = Fraction(
    1871672460589415099196660136580979303586107941113566829546681961519046952531214386126705985060864,
    1245569000528906469833858726578654443941987304454835116320491681561333277156153436554141627993003)


def log(tag, msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{tag}] {msg}"
    print(line, flush=True)
    with open(os.path.join(RUNS, "stagger_1a_log.txt"), "a") as f:
        f.write(line + "\n")


def load(path):
    if path.endswith(".npy"):
        return np.load(path).astype(np.int64)
    return np.frombuffer(gzip.open(path).read(), dtype="<i8").astype(np.int64)


def _norm(G):
    for j in range(2):
        c = G[j] >> 50
        G[j] &= (1 << 50) - 1
        G[j + 1] += c


def exact_M(a):
    """Exact autoconvolution M_k, k = 0..2N-2, as int64 groups M = g0 + g1 2^50 + g2 2^100."""
    a = np.asarray(a, dtype=np.int64)
    N = len(a)
    assert a.min() >= 0 and a.max() <= CAP
    B = 11
    while N * (1 << (2 * B)) >= 2**44:
        B -= 1
    nl = (int(a.max()).bit_length() + B - 1) // B
    L = 1 << (2 * N - 1).bit_length()
    mask = (1 << B) - 1
    F = [torch.fft.rfft(torch.tensor((a >> (B * k)) & mask, dtype=torch.float64, device=DEV), L)
         for k in range(nl)]
    M = 2 * N - 1
    G = np.zeros((3, M), dtype=np.int64)
    carry = np.zeros(M, dtype=np.int64)
    worst = 0.0
    for k in range(2 * nl - 1):
        acc = None
        for p in range(nl):
            q = k - p
            if not 0 <= q < nl:
                continue
            c = torch.fft.irfft(F[p] * F[q], L)[:M]
            r = torch.round(c)
            worst = max(worst, (c - r).abs().max().item())
            r = r.to(torch.int64)
            acc = r if acc is None else acc + r
        v = carry + acc.cpu().numpy()
        digit = v & mask
        carry = v >> B
        sh = B * k
        G[sh // 50] += digit << (sh % 50)
        _norm(G)
    k = 2 * nl - 1
    while carry.any():
        digit = carry & mask
        carry = carry >> B
        sh = B * k
        assert sh // 50 < 3 or not digit.any(), "M exceeds 2^150"
        if sh // 50 < 3:
            G[sh // 50] += digit << (sh % 50)
            _norm(G)
        k += 1
    assert worst < 0.25, f"FFT rounding residual {worst}"
    del F
    return G


def score(a):
    G = exact_M(a)
    N = len(a)
    S = int(a.sum(dtype=object))
    approx = G[2].astype(np.float64) * 2.0**100 + G[1].astype(np.float64) * 2.0**50
    cand = np.nonzero(approx >= approx.max() * (1 - 1e-12))[0]
    vals = {int(c): (int(G[2][c]) << 100) + (int(G[1][c]) << 50) + int(G[0][c]) for c in cand.tolist()}
    m = max(vals.values())
    kmax = min(c for c, v in vals.items() if v == m)
    scale = 2.0 * N / (float(S) * float(S))
    d = [(G[j] - G[j][kmax]).astype(np.float64) for j in range(3)]
    gaps = ((d[2] * 2.0**100 + d[1] * 2.0**50) + d[0]) * scale
    return Fraction(2 * N * m, S * S), gaps, kmax, m, S


def apply_moves(a, S, p, d):
    N = len(a)
    k = np.rint(d * (S / N)).astype(np.int64)
    ap, aq = a[p], a[p + 1]
    k = np.clip(k, np.maximum(-ap, aq - CAP), np.minimum(CAP - ap, aq))
    out = a.copy()
    out[p] += k
    out[p + 1] -= k
    return out


def inner(a, S, gaps, offset, T, maxiter):
    N = len(a)
    L = 1 << (2 * N - 1).bit_length()
    M = 2 * N - 1
    h = torch.tensor(a, dtype=torch.float64, device=DEV) * (N / S)
    H0 = torch.fft.rfft(h, L)
    del h
    gap_t = torch.tensor(gaps, dtype=torch.float64, device=DEV)
    p = np.arange(offset, N - 1, 2)
    pt = torch.tensor(p, device=DEV)
    hp, hq = a[p] * (N / S), a[p + 1] * (N / S)
    lo, hi = -hp, hq
    scale = 2.0 / N

    def f(x):
        d = torch.tensor(x, dtype=torch.float64, device=DEV, requires_grad=True)
        delta = torch.zeros(N, dtype=torch.float64, device=DEV).index_add(0, pt, d).index_add(0, pt + 1, -d)
        Fd = torch.fft.rfft(delta, L)
        c = torch.fft.irfft(2 * H0 * Fd + Fd * Fd, L)[:M] * scale
        val = T * torch.logsumexp((gap_t + c) / T, 0)
        val.backward()
        return val.item(), d.grad.cpu().numpy().copy()

    res = minimize(f, np.zeros(len(p)), jac=True, method="L-BFGS-B", bounds=Bounds(lo, hi),
                   options={"maxiter": maxiter, "maxcor": 20, "ftol": 0, "gtol": 0})
    del H0, gap_t
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return p, res.x, res.nit


def main():
    arg = lambda k, dflt: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else dflt  # noqa: E731
    a = load(sys.argv[1])
    up = int(arg("--up", 1))
    if up > 1:  # refine every cell into `up` equal sub-cells: same step function, same exact bound
        a = np.repeat(a, up)
    N = len(a)
    tag = arg("--tag", "s1a")
    t0 = time.time()
    b0, gaps, kmax, m, S = score(a)
    log(tag, f"start N={N} S={S} exact={b0.numerator}/{b0.denominator} = {float(b0):.18f} "
             f"kmax={kmax} ({time.time()-t0:.0f}s)")
    if "--selftest" in sys.argv:
        num, den = arg("--selftest", "0/1").split("/")
        ok = b0 == Fraction(int(num), int(den))
        log(tag, f"selftest {'PASS' if ok else 'FAIL'}")
        for th in [1e-16, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11]:
            log(tag, f"lags within {th:.0e}: {int((gaps > -th).sum())}")
        return
    T, Tmin = float(arg("--T", 1e-14)), float(arg("--Tmin", 1e-17))
    rounds, maxiter, off0 = int(arg("--rounds", 20)), int(arg("--maxiter", 300)), int(arg("--off0", 0))
    log(tag, f"T={T:.1e} lags_within_T={int((gaps > -T).sum())} target={float(TARGET):.16f}")
    best_b, best_a = b0, a
    for r in range(rounds):
        t = time.time()
        offset = (r + off0) % 2
        p, d, nit = inner(best_a, S, gaps, offset, T, maxiter)
        cand = apply_moves(best_a, S, p, d)
        assert int(cand.sum(dtype=object)) == S
        b, g2, k2, _, _ = score(cand)
        if b < best_b:
            small = float(best_b - b) < T / 10
            best_b, best_a, gaps = b, cand, g2
            np.save(os.path.join(RUNS, f"{tag}_best.npy"), best_a)
            with open(os.path.join(RUNS, f"{tag}_best_frac.txt"), "w") as fh:
                fh.write(f"N={N} S={S} kmax={k2}\n{b.numerator}/{b.denominator}\n{float(b):.18f}\n")
            flag = " saved"
            if small:
                T = max(T / 2, Tmin)
                flag += f" small gain -> T={T:.1e}"
            if b < TARGET:
                flag += "  *** BELOW 1a TARGET ***"
        else:
            T = max(T / 2, Tmin)
            flag = f" not better -> T={T:.1e}"
        log(tag, f"round {r} off={offset} nit={nit} exact={float(b):.18f} gain={float(b0 - best_b):.3e} "
                 f"vs_target={float(TARGET - best_b):+.3e} ({time.time()-t:.0f}s){flag}")


if __name__ == "__main__":
    main()
