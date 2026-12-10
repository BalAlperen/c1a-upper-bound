// Zero-float exact checker for C_1a step witnesses (written separately from, and sharing no code with, stagger_1a.py).
// M_k = sum_i a_i a_{k-i}, k = 0..2N-2 (autoconvolution), via six-prime NTT (p < 2^32, 2^26 | p-1)
// + Garner mixed-radix digits; the maximum is found by lexicographic digit comparison (exact).
// Product of primes ~2^184 > N * max(a)^2 for N <= 2^25, a_i <= 2^52.
// usage: verify_1a <heights.i64le raw> <N>
// prints: SUM S ; MAXLAGS k1 k2 ... ; DIGITS v0 ... v5 ; PRIMES p0 ... p5
use std::env;
use std::fs::File;
use std::io::Read;

fn pw(mut b: u64, mut e: u64, p: u64) -> u64 {
    let mut r = 1u64;
    b %= p;
    while e > 0 {
        if e & 1 == 1 { r = r * b % p; }
        b = b * b % p;
        e >>= 1;
    }
    r
}

fn prim_root(p: u64) -> u64 {
    let mut fs = vec![];
    let mut m = p - 1;
    let mut q = 2;
    while q * q <= m {
        if m % q == 0 { fs.push(q); while m % q == 0 { m /= q; } }
        q += 1;
    }
    if m > 1 { fs.push(m); }
    for g in 2..p {
        if fs.iter().all(|&f| pw(g, (p - 1) / f, p) != 1) { return g; }
    }
    unreachable!()
}

fn ntt(a: &mut [u64], p: u64, g: u64, invert: bool) {
    let n = a.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 { j ^= bit; bit >>= 1; }
        j |= bit;
        if i < j { a.swap(i, j); }
    }
    let mut len = 2;
    while len <= n {
        let mut w = pw(g, (p - 1) / len as u64, p);
        if invert { w = pw(w, p - 2, p); }
        let half = len / 2;
        // precompute twiddles for this stage
        let mut tw = Vec::with_capacity(half);
        let mut t = 1u64;
        for _ in 0..half { tw.push(t); t = t * w % p; }
        let mut i = 0;
        while i < n {
            for k in 0..half {
                let u = a[i + k];
                let v = a[i + k + half] * tw[k] % p;
                a[i + k] = if u + v >= p { u + v - p } else { u + v };
                a[i + k + half] = if u >= v { u - v } else { u + p - v };
            }
            i += len;
        }
        len <<= 1;
    }
    if invert {
        let ninv = pw(n as u64, p - 2, p);
        for x in a.iter_mut() { *x = *x * ninv % p; }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut f = File::open(&args[1]).expect("open");
    let n: usize = args[2].parse().unwrap();
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).unwrap();
    assert_eq!(buf.len(), 8 * n, "file size");
    let a: Vec<u64> = (0..n).map(|i| u64::from_le_bytes(buf[8 * i..8 * i + 8].try_into().unwrap())).collect();
    drop(buf);
    let mut mass: u128 = 0;
    for &x in &a { assert!(x <= (1u64 << 52), "height > 2^52 (or negative i64)"); mass += x as u128; }
    println!("SUM {}", mass);
    let primes: [u64; 6] = [2013265921, 469762049, 2281701377, 1811939329, 2483027969, 3221225473];
    let m = 2 * n - 1;
    let mut len = 1usize;
    while len < m { len <<= 1; }
    for &p in &primes { assert_eq!((p - 1) % (len as u64), 0, "prime does not support length"); }
    // residues[j][c] for conv index c in 0..m
    let mut res: Vec<Vec<u32>> = Vec::new();
    for &p in &primes {
        let g = prim_root(p);
        let mut x = vec![0u64; len];
        let mut y = vec![0u64; len];
        for i in 0..n { x[i] = a[i] % p; y[i] = a[i] % p; }
        ntt(&mut x, p, g, false);
        ntt(&mut y, p, g, false);
        for i in 0..len { x[i] = x[i] * y[i] % p; }
        drop(y);
        ntt(&mut x, p, g, true);
        res.push(x[..m].iter().map(|&v| v as u32).collect());
        eprintln!("prime {} done", p);
    }
    // Garner: digits v_j with x = v0 + p0 v1 + p0 p1 v2 + ...
    let k = primes.len();
    let mut inv = vec![vec![0u64; k]; k];
    for i in 0..k { for j in 0..k { if i != j { inv[i][j] = pw(primes[i] % primes[j], primes[j] - 2, primes[j]); } } }
    let digits_of = |c: usize| -> [u64; 6] {
        let mut v = [0u64; 6];
        for j in 0..k {
            let pj = primes[j];
            let mut t = res[j][c] as u64 % pj;
            for i in 0..j {
                let vi = v[i] % pj;
                t = if t >= vi { t - vi } else { t + pj - vi };
                t = t * inv[i][j] % pj;
            }
            v[j] = t;
        }
        v
    };
    let mut best = digits_of(0);
    let mut arg = vec![0usize];
    for c in 1..m {
        let v = digits_of(c);
        let mut ord = std::cmp::Ordering::Equal;
        for j in (0..k).rev() {
            if v[j] != best[j] { ord = v[j].cmp(&best[j]); break; }
        }
        match ord {
            std::cmp::Ordering::Greater => { best = v; arg = vec![c]; }
            std::cmp::Ordering::Equal => arg.push(c),
            _ => {}
        }
    }
    // conv index c is the autoconvolution index k of M_k = sum_i a_i a_{k-i}
    let lags: Vec<String> = arg.iter().map(|&c| c.to_string()).collect();
    println!("MAXLAGS {}", lags.join(" "));
    println!("DIGITS {}", best.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
    println!("PRIMES {}", primes.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
}
