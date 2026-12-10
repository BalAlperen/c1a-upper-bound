# C_1a ≤ 1.502664613353559 — exact step-function certificate (N = 4,194,304)

Candidate upper bound for the Sidon-set autocorrelation constant C_1a
([optimizationproblems, constant 1a](https://teorth.github.io/optimizationproblems/constants/1a.html)):

```
C_1a ≤ 791385943447191289665935172775020855296 / 526655074202501425277981056443328960681
     = 1.502664613353558165371541296053...        (15-decimal ceiling 1.502664613353559)
```

This is a **derivative refinement**, not a new idea: the heights descend from
[Lin2026] (and through it from [VH2026c], [Kir2026], [H2026]), the split
construction is Gebendorfer's XI-R ([Geb2026xir]), and the polish moves come
from the constant-1b record chain. See `NOTICE` for lineage, credits and
licences. Bracketed keys are those of the 1a page's reference list.

Status: **candidate**. It has been checked only with this repository's own
AI-written checkers (one zero-float, one guarded float64 FFT), run by the
submission's AI agent on a cloud VM. Nobody else has replayed it; independent
replay is welcome.

## Witness

`heights_4194304.i64le.gz` — little-endian signed 64-bit integers, spatial
order, no header (the same raw format as the [VH2026c] / [Lin2026] files).

| | |
|---|---|
| cells N | 4,194,304 = 2^22 equal steps on [-1/4, 1/4] |
| heights | 0 ≤ a_i ≤ 4,498,650,979,000,210 < 2^52; 1,485,680 exact zeros |
| sum S | 45,897,933,469,928,749,082 |
| max autoconvolution M = max_k Σ_i a_i a_{k-i} | 377,362,224,315,257,687,409,370,027,911,673 at the unique zero-based lag k = 1,794,104 |
| bound 2NM/S² | the fraction above |
| SHA-256 (.gz, 11,936,729 bytes) | `2229e98a1712a955116ce1c98726f0218c1e10001e994167d838e3b40e5bac64` |
| SHA-256 (raw, 33,554,432 bytes) | `9c6285eb18b9752beb57b7652a4e288ff4e521568bf4991939d8a2d20fca19be` |

Margins, computed from the exact fractions and printed as floats: 3.5871e-12
below [Geb2026xir] (1.502664613357145259…), 3.6876e-12 below [Lin2026]
(1.502664613357245790…), 8.5802e-11 below the certified [Kir2026].

Three more files document the construction. Each was checked the same way
(logs in `verify/`):

| file | N | exact value 2NM/S² | .gz SHA-256 |
|---|---|---|---|
| `heights_1048576.i64le.gz` | 1,048,576 | 49461851334889333179740687541046607872/32916095112200631492606881055047059009 = 1.502664613353722992… | `c5db5d3ee2e5e2f3dbaa323a112c41a60b0c1532de41d851907e62f747881c6e` |
| `intermediate/heights_262144_base.i64le.gz` | 262,144 | 12367936049971595300283270167497015296/8230669665096007013104085037602958529 = 1.502664613357111199… | `cc547bb8d553217010131136d6746fb30065bf2f8fc99358ddd12274aa9adc01` |
| `intermediate/heights_2097152_polish.i64le.gz` | 2,097,152 | 12102254681612417057247515705749504/8053862834085592906083711784163041 = 1.502664613357108935… | `1ea5d5fc4fcb0b7969a3c6d60b6742fb47f2f63a6e41b62ca84f24181f1fe24a` |

For N = 1,048,576: S = 11,474,510,030,881,603,006 and M =
94,340,994,519,976,297,721,368,193,704,694 at lag 449,866. S, M and lag of the
other two are in their logs.

## Verify

```
cd verify
rustc --edition 2021 -O verify_1a.rs
python verify_1a.py ../heights_4194304.i64le.gz 791385943447191289665935172775020855296/526655074202501425277981056443328960681
```

It should end with `expected MATCH` (a few minutes at most; needs rustc, Python 3 and
numpy).

`verify_1a.rs` is a zero-float checker: six-prime NTT (p < 2^32, 2^26 | p-1)
of the full autoconvolution, Garner mixed-radix reconstruction, maximum by
exact digit comparison. `verify_1a.py` rebuilds M from the digits, recomputes
it by a direct Python big-integer sum at the maximiser, checks the four
neighbouring lags, and prints the reduced fraction. That the reported lag is
the global maximiser rests on the NTT pass (and on the second scorer below);
the direct sum certifies M only at that lag.

The raw format is that of [VH2026c] / [Lin2026], so their published verifiers
should accept the decompressed file. We have **not** run them.

What was actually run (Google Colab VM, 10 Dec 2026, by `verify/colab_driver.sh`;
output in `verify/colab_verify_log_*.txt`):

- `verify_1a.py` on all four `.gz` files: fractions as stated;
- positive control: the same checker, run on [Lin2026]'s pinned file
  (SHA-256 `e48427f4…8ec9`), reproduces Lin's published fraction;
- negative control: moving 10^9 units of height between two adjacent cells
  changes the result;
- cross-check: a separately written scorer (`reproduce/stagger_1a.py: score`,
  limb-split float64 FFT whose exactness rests on a rounding-residual guard,
  not on an a-priori bound) gives the identical fractions.

Both checkers belong to this submission, so none of this is independent
verification.

## How it was obtained

1. **Polish at N = 2,097,152** from [Lin2026]'s pinned heights
   (`reproduce/stagger_1a.py`): staggered disjoint pair transfers (+d at cell
   p, −d at p+1, alternating parity; a move family from the 1b record chain,
   see `NOTICE`), minimising a log-sum-exp of the exactly computed per-lag
   gaps plus a float64 FFT increment. Each round is rounded to integers and
   kept only if the exact bound decreases. 21 rounds lowered the bound by
   1.369e-13, to 1.502664613357108935… (`intermediate/heights_2097152_polish`).
2. **Block-sum to N = 262,144** (`reproduce/cascade_1a.py`). Summing that
   witness in blocks of 8, rescaling so that heights stay below 2^52 and
   rounding costs 2.26e-15 in total
   (`intermediate/heights_262144_base`).
3. **XI-R split on the coarse lattice** (`reproduce/split5_1a.py`), after
   [Geb2026xir], described here in our own words. Each cell i of an N-cell
   witness becomes four cells

   h_{4i+s} = round(c·a_i·(1 ± e_i)(1 ± r_i)),  signs (e, r) = (+,+), (+,−), (−,+), (−,−) for s = 0, 1, 2, 3,

   with e_i = (u − v t + w t²)·10⁻⁷, r_i = (r0 + r1 t)·10⁻⁷, t = i/N (N the
   coarse size), c = 0.999·2^52 / (1.0001·max a), all in float64. The
   parameters were tuned by Nelder–Mead on exact scores.
   262,144 → 1,048,576 with
   (u, v, w, r0, r1) = (46.59386799093702, 54.06440401607094, 0.006271148861223723, 18.24949646451498, −2.47645225196152)
   lowers the bound by 3.388e-12, to 1.502664613353722992….
4. **Second split** 1,048,576 → 4,194,304 with
   (15.740529368253341, 19.835812620885658, −0.0024155885364393476, 5.631386824730981, 0.976112891001728)
   lowers it by a further 1.65e-13, to the value certified above.

`python reproduce/replay_chain.py` rebuilds the 262,144 base, the 1,048,576
file and the 4,194,304 file from their predecessors and compares them cell by
cell (numpy only). Step 1 is not replayable in one command.

One observation may be useful to others: the split gains much more when it is
applied on the 262,144 lattice than at N = 2,097,152. With the same
three-parameter form (u, v, constant r) it gained 1.5e-12 from the 262,144
base and 9.2e-14 from the polished 2,097,152 witness (the latter with a
shorter search, 60 evaluations against 80). The second application
(1,048,576 → 4,194,304) is back to the 1e-13 scale.

`reproduce/colab_run_log.txt` is the search log (tags `[c1a]` polish, `[cas]`
block-sum and first three-parameter split, `[sp5]`/`[sp6]` five-parameter
search for step 3, `[l2]` step 4, `[xir]` the fine-lattice comparison with
`reproduce/xir_search.py`). Its `exact=` decimals are float64 prints of exact
fractions and are good to about 1e-16 only; the other tags are side
experiments that are not part of this result. The step-4 search was stopped
after one 150-evaluation pass. Treat `reproduce/` as documentation rather
than a pipeline; the certificate needs none of it.

## AI assistance

The optimisation code, the checkers, the runs and this text were produced by
an AI agent (Anthropic Claude) under the submitter's direction; Google Gemini
(via Antigravity) was consulted on the split analysis. The witness statistics,
fractions and hashes above are copied from `verify/colab_verify_log_*.txt`;
the margins and per-step gains are computed from those exact fractions; the
round and evaluation counts come from `reproduce/colab_run_log.txt`.

## Licence

Apache-2.0 (see `LICENSE`); lineage, changes and the MIT notices of the
ancestor witnesses are in `NOTICE`.
