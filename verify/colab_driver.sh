#!/bin/bash
# Driver that produced verify/colab_verify_log_*.txt (run on a Colab VM, 10 Dec 2026).
# usage: colab_driver.sh <witness.npy> <out dir> [full]
#   converts the int64 array to <out dir>/heights_<N>.i64le.gz (gzip -9, mtime 0) and runs verify_1a.py on the .gz;
#   with "full": also a positive control on the pinned [Lin2026] file and a negative control.
set -e
cd /content/mop
SRC=$1; OUT=$2; MODE=${3:-plain}
mkdir -p $OUT
date -u
python3 - "$SRC" "$OUT" "$MODE" <<'PY'
import sys, gzip, hashlib, numpy as np
a = np.load(sys.argv[1]).astype('<i8'); out = sys.argv[2]
N = len(a); raw = a.tobytes()
name = f"{out}/heights_{N}.i64le.gz"
with open(name, "wb") as fh:
    with gzip.GzipFile(fileobj=fh, mode="wb", compresslevel=9, mtime=0, filename="") as g:
        g.write(raw)
print("FILE", name)
print("N", N, "max", int(a.max()), "min", int(a.min()), "zeros", int((a == 0).sum()), "S", int(a.sum(dtype=object)))
print("raw_sha256", hashlib.sha256(raw).hexdigest())
gz = open(name, "rb").read()
print("gz_sha256", hashlib.sha256(gz).hexdigest(), "gz_bytes", len(gz))
if sys.argv[3] == "full":
    z = np.flatnonzero(a); i = int(z[len(z)//2]); b = a.copy(); d = min(int(b[i]), 10**9); b[i] -= d; b[i+1] += d
    b.tofile(f"{out}/negctl.i64le"); print("negctl: moved", d, "units from cell", i, "to cell", i + 1)
PY
F=$(ls $OUT/heights_*.i64le.gz)
echo "== zero-float Rust six-prime NTT + direct big-int re-sum (verify_1a.py) on $F"
python3 vr/verify_1a.py $F
echo "== cross-check: float64 limb-split FFT scorer with rounding-residual guard (stagger_1a.score)"
python3 - "$F" <<'PY'
import sys
from stagger_1a import load, score
a = load(sys.argv[1]); b, g, k, m, S = score(a)
print("bound", f"{b.numerator}/{b.denominator}"); print("floor30", b.numerator * 10**30 // b.denominator, "kmax", k)
print("ceil15", -((-b.numerator * 10**15) // b.denominator))
PY
if [ "$MODE" = "full" ]; then
  echo "== positive control: verify_1a.py on the pinned [Lin2026] file (synsis/CanonLeanBridge @ b58e364, c1a_n2097152.i64le.gz)"
  sha256sum runs/lin_c1a.i64le.gz
  python3 vr/verify_1a.py runs/lin_c1a.i64le.gz 12102254681613519270721088066408448/8053862834085592906083711784163041
  echo "== negative control: verify_1a.py on the perturbed copy (must differ from the bound above)"
  python3 vr/verify_1a.py $OUT/negctl.i64le
  rm -f $OUT/negctl.i64le
fi
