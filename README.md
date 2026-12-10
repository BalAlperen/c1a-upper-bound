# C_1a ≤ 1.502664613353559 — exact step-function certificate (N = 4,194,304)

Candidate upper bound for the Sidon-set autocorrelation constant C_1a
([optimizationproblems, constant 1a](https://teorth.github.io/optimizationproblems/constants/1a.html)):

```
C_1a ≤ 791385943447191289665935172775020855296 / 526655074202501425277981056443328960681
     = 1.502664613353558165371541296053...        (15-decimal ceiling 1.502664613353559)
```

This is a **derivative refinement**, not a new idea: the heights descend from
[Lin2026] (and through it from [VH2026c], [Kir2026], [H2026]), and the split
construction is Gebendorfer's XI-R ([Geb2026xir]). See `NOTICE` for the full
lineage and licences. Status: candidate, verified only by the submitter's own
two exact checkers; independent replay is welcome.

## Witness

`heights_4194304.i64le.gz` — little-endian signed 64-bit integers, spatial
order, no header (the same format as the [VH2026c] / [Lin2026] files).

| | |
|---|---|
| cells N | 4,194,304 = 2^22 equal steps on [-1/4, 1/4] |
| heights | 0 ≤ a_i ≤ 4,498,650,979,000,210 < 2^52; 1,485,680 exact zeros |
| sum S | 45,897,933,469,928,749,082 |
| max autoconvolution M = max_k Σ_i a_i a_{k-i} | 377,362,224,315,257,687,409,370,027,911,673 at the unique zero-based lag k = 1,794,104 |
| bound 2NM/S² | the fraction above |
| SHA-256 (.gz, 11,936,729 bytes) | `2229e98a1712a955116ce1c98726f0218c1e10001e994167d838e3b40e5bac64` |
| SHA-256 (raw, 33,554,432 bytes) | `9c6285eb18b9752beb57b7652a4e288ff4e521568bf4991939d8a2d20fca19be` |

Margins (exact fractions, printed as floats): 3.5871e-12 below [Geb2026xir]
(1.502664613357145259…), 3.6876e-12 below [Lin2026], 8.5802e-11 below the
certified [Kir2026].

A smaller intermediate witness is also included: `heights_1048576.i64le.gz`
(N = 1,048,576, S = 11,474,510,030,881,603,006, M =
94,340,994,519,976,297,721,368,193,704,694 at lag 449,866), exact value
`49461851334889333179740687541046607872/32916095112200631492606881055047059009`
= 1.502664613353722992957…, i.e. 3.4223e-12 below [Geb2026xir]; .gz SHA-256
`c5db5d3ee2e5e2f3dbaa323a112c41a60b0c1532de41d851907e62f747881c6e`, raw SHA-256
`f1ee3d33798f4eea4855c2ecefbf6e954bf6da1f235b48654894caff5c1722a1`.

## Verify

```
cd verify
rustc --edition 2021 -O verify_1a.rs
python verify_1a.py ../heights_4194304.i64le.gz 791385943447191289665935172775020855296/526655074202501425277981056443328960681
```

`verify_1a.rs` is a zero-float checker: six-prime NTT (p < 2^32, 2^26 | p-1)
of the full autoconvolution, Garner mixed-radix reconstruction, maximum by
exact digit comparison. `verify_1a.py` rebuilds M from the digits, recomputes
it by a direct Python big-integer sum at the maximiser, checks the four
neighbouring lags, and prints the reduced fraction. Because the file format
is that of [VH2026c] / [Lin2026], their published verifiers should run on it
unmodified; we have **not** run them.

What was actually run (Google Colab, 10 Dec 2026; logs in
`verify/colab_verify_log_*.txt`):

- `verify_1a` on both `.gz` files: fractions as stated;
- positive control: the same checker reproduces [Lin2026]'s published
  fraction from Lin's pinned file;
- negative control: moving 10^9 units of height between two adjacent cells
  changes the result;
- a second, separately written scorer (limb-split float64 FFT with exactness
  guard, `reproduce/stagger_1a.py: score`) gives the identical fractions. Both
  checkers are the submitter's, so this is not independent verification.

## How it was obtained

1. **Polish at N = 2,097,152** from [Lin2026]'s pinned heights
   (`stagger_1a.py`): staggered disjoint pair transfers (+d at cell p, −d at
   p+1, alternating parity) minimising a log-sum-exp of the exactly computed
   per-lag gaps plus a float64 FFT increment; each round is rounded to
   integers and kept only if the exact bound decreases. 21 rounds:
   1.502664613357245791 → about 1.50266461335710889 (1.369e-13 lower).
2. **Block-sum to N = 262,144.** Summing that witness in blocks of 8 (and
   rescaling to heights ≤ 2^52) costs only about 2e-15: the 2M function carries
   essentially no structure finer than the 262,144 lattice of its ancestors.
3. **XI-R split on the coarse lattice** (`split5_1a.py`), after
   [Geb2026xir]: h_{4i+s} = round(c·a_i·(1 ± e_i)(1 ± r_i)) with
   e_i = (u − v t + w t²)·10⁻⁷, r_i = (r0 + r1 t)·10⁻⁷, t = i/N, parameters by
   Nelder–Mead on exact scores. 262,144 → 1,048,576 with
   (u, v, w, r0, r1) = (46.5939, 54.0644, 0.0063, 18.2495, −2.4765) gives
   1.502664613353722993.
4. **Second split** 1,048,576 → 4,194,304 with
   (15.7405, 19.8358, −0.0024, 5.6314, 0.9761) gives the record value.

The split gains far more on the coarse lattice than on the fine one (the same
construction applied to the 2M polish gave only 9e-14), which is the one
observation here that may be useful to others. Scripts are provided for
transparency; the Nelder–Mead path is deterministic given exact scores but
was run interactively with restarts (see `NOTICE` and the logs), so treat
`reproduce/` as documentation rather than a one-command pipeline. The
certificate itself needs none of it.

## AI assistance

The optimisation code, verifiers and this text were prepared with AI
assistance (Anthropic Claude, under the submitter's direction; a second model
was consulted on the split analysis). All numbers quoted above are taken from
the exact verifier output in `verify/colab_verify_log_*.txt`.

## Licence

Apache-2.0 (see `LICENSE`); third-party lineage and the MIT notice of an
ancestor witness are in `NOTICE`.
