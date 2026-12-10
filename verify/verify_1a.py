"""Exact C_1a bound of a step witness: Rust six-prime NTT (verify_1a) + direct big-int re-sums.

usage: python verify_1a.py <heights .npy | .i64le.gz | raw .i64le> [expected NUM/DEN]
Bound = 2 N max_k M_k / S^2,  M_k = sum_i a_i a_{k-i}.  Shares no arithmetic with stagger_1a.py.
"""
import gzip
import hashlib
import os
import subprocess
import sys
import tempfile
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "verify_1a.exe" if os.name == "nt" else "verify_1a")


def main():
    path = sys.argv[1]
    if path.endswith(".npy"):
        a = np.load(path).astype("<i8")
    elif path.endswith(".gz"):
        a = np.frombuffer(gzip.open(path).read(), dtype="<i8")
    else:
        a = np.fromfile(path, dtype="<i8")
    N = len(a)
    raw = a.astype("<i8").tobytes()
    print("N", N, "raw i64le sha256", hashlib.sha256(raw).hexdigest())
    with tempfile.NamedTemporaryFile(delete=False, suffix=".i64le") as fh:
        fh.write(raw)
        tmp = fh.name
    try:
        out = subprocess.run([EXE, tmp, str(N)], capture_output=True, text=True, check=True).stdout
    finally:
        os.unlink(tmp)
    lines = dict(l.split(" ", 1) for l in out.strip().splitlines())
    S_rust = int(lines["SUM"])
    lags = [int(x) for x in lines["MAXLAGS"].split()]
    digits = [int(x) for x in lines["DIGITS"].split()]
    primes = [int(x) for x in lines["PRIMES"].split()]
    M_rust, base = 0, 1
    for v, p in zip(digits, primes):
        M_rust += v * base
        base *= p
    A = [int(x) for x in a.tolist()]
    assert min(A) >= 0
    S = sum(A)
    assert S == S_rust, "sum mismatch"

    def direct(k):
        lo, hi = max(0, k - (N - 1)), min(N - 1, k)
        return sum(A[i] * A[k - i] for i in range(lo, hi + 1))

    k0 = lags[0]
    M = direct(k0)
    assert M == M_rust, f"direct re-sum {M} != NTT {M_rust}"
    for d in (-2, -1, 1, 2):
        if 0 <= k0 + d <= 2 * N - 2:
            assert direct(k0 + d) <= M, f"neighbour {k0+d} exceeds max"
    b = Fraction(2 * N * M, S * S)
    print("S", S)
    print("maximisers k", lags, "M", M)
    print("bound", f"{b.numerator}/{b.denominator}")
    print("floor30", b.numerator * 10**30 // b.denominator)
    if len(sys.argv) > 2:
        num, den = sys.argv[2].split("/")
        ok = b == Fraction(int(num), int(den))
        print("expected", "MATCH" if ok else "MISMATCH")
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
