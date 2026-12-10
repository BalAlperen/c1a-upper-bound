"""Rebuild the published files from one another (numpy only, a few seconds):
  intermediate/heights_2097152_polish -> block-sum by 8, rescale -> intermediate/heights_262144_base
  -> split with X1 -> heights_1048576 -> split with X2 -> heights_4194304.
This checks the construction narrative, not the bound; the bound is checked by verify/verify_1a.py.
usage (from the repository root): python reproduce/replay_chain.py"""
import gzip
import numpy as np

CAP = 2 ** 52
X1 = [46.59386799093702, 54.06440401607094, 0.006271148861223723, 18.24949646451498, -2.47645225196152]
X2 = [15.740529368253341, 19.835812620885658, -0.0024155885364393476, 5.631386824730981, 0.976112891001728]


def load(f):
    return np.frombuffer(gzip.open(f).read(), dtype="<i8")


def split(a, x):
    n = len(a)
    t = np.arange(n, dtype=np.float64) / n
    af = a.astype(np.float64) * ((CAP * 0.999) / (float(a.max()) * (1 + 1e-4)))
    e = (x[0] - x[1] * t + x[2] * t * t) * 1e-7
    r = (x[3] + x[4] * t) * 1e-7
    h = np.empty(4 * n, dtype=np.float64)
    h[0::4] = af * (1 + e) * (1 + r)
    h[1::4] = af * (1 + e) * (1 - r)
    h[2::4] = af * (1 - e) * (1 + r)
    h[3::4] = af * (1 - e) * (1 - r)
    return np.rint(h).astype(np.int64)


polish = load("intermediate/heights_2097152_polish.i64le.gz")
base = load("intermediate/heights_262144_base.i64le.gz")
l1 = load("heights_1048576.i64le.gz")
l2 = load("heights_4194304.i64le.gz")
c = polish.reshape(-1, 8).sum(1)
c = np.rint(c.astype(np.float64) * (CAP * 0.999 / float(c.max()))).astype(np.int64)
for name, got, want in (("block-sum -> 262,144 base", c, base), ("split X1 -> 1,048,576", split(base, X1), l1),
                        ("split X2 -> 4,194,304", split(l1, X2), l2)):
    d = int((got != want).sum())
    print(f"{name}: {d} cells differ", "OK" if d == 0 else "MISMATCH")
