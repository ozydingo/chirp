"""Two confusion views for v1.2 at a given crowd level.
A) Acoustic: true note timing given (oracle); decoder picks the best of its 31 note classes (+ length).
B) Word errors: run the full decoder; align true vs decoded words; for substitutions of equal note count,
   tally which note pairs differ. Also count error types (substitution, split/merge, insert, delete)."""
import numpy as np, json, sys
import v2, noise
from concurrent.futures import ProcessPoolExecutor

def cat(s):
    shape, a, b, tex, lg = s
    if shape == 2: return ["clicks steady", "clicks speeding", "clicks slowing"][a]
    base = "flat" if (shape == 0 and a == b) else ("rise" if shape == 0 and b > a else "fall" if shape == 0 else ("arch" if b > a else "dip"))
    if tex == 1: base = "warble"
    if tex == 2: base += "+pulse"
    return base

def ccat(c):  # decoder class -> category (decoder can't see pulse)
    shape, a, b, wb = v2.cspec(c)
    return cat((shape, a, b, 1 if wb else 0, 0))

TOKS = [t for t in v2.TOKS if t not in ("<sp>",)]

def trial(args):
    snr, seed = args
    rng = np.random.default_rng(seed)
    toks = [TOKS[i] for i in rng.integers(0, len(TOKS), 5)]
    seq = v2.tokens_to_seq(toks); x = v2.synth(seq, rng)
    pos = list(v2.synth.last_pos)
    y = noise.channel(x, rng, snr, rev=False)
    # A) oracle-timing note classification
    xd = y + np.random.default_rng(0).standard_normal(len(y)) * 1e-3 * np.max(np.abs(y))
    S = v2.norm_spec(xd)
    C = v2.contour_scores(v2.blur_spec(S), v2.click_envelope(xd, S.shape[0]))
    SB, SE = v2.syllable_tables(C, v2.dip_frames(S))
    A = []
    for s0, n, s in pos:
        t = s0 // v2.HOP
        best = (-1e9, None)
        for dt in range(-3, 4):
            tt = min(max(t + dt, 0), SB.shape[2] - 1)
            for L in (0, 1):
                v = SB[:, L, tt]
                c = int(v.argmax())
                if v[c] > best[0]: best = (v[c], (c, L))
        c, L = best[1]
        A.append((cat(s), ccat(c), int(v2.cidx(s) == c), int(L == s[4]), int(v2.cidx(s) != c and ccat(c) == cat((s[0], s[1], s[2], s[3] if s[3] == 1 else 0, 0)))))
    # B) word errors
    r = v2.decode(y)
    got = [t for t in r["toks"] if t not in (",", ".")]
    return A, toks, got

def align(a, b):
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), int); D[:, 0] = range(n + 1); D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    i, j, ops = n, m, []
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            ops.append(("eq" if a[i - 1] == b[j - 1] else "sub", a[i - 1], b[j - 1])); i -= 1; j -= 1
        elif i and D[i, j] == D[i - 1, j] + 1:
            ops.append(("del", a[i - 1], None)); i -= 1
        else:
            ops.append(("ins", None, b[j - 1])); j -= 1
    return ops[::-1]

if __name__ == "__main__":
    snr = float(sys.argv[1]); N = int(sys.argv[2])
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(trial, [(snr, 3000 + i) for i in range(N)]))
    acc = {}
    for A, _, _ in res:
        for tc, pc, exact, lenok, lvl in A:
            acc.setdefault(tc, {}).setdefault(pc, 0); acc[tc][pc] += 1
    # level errors within correct category, exact accuracy
    allA = [a for A, _, _ in res for a in A]
    exact = np.mean([a[2] for a in allA]); catok = np.mean([a[0].replace("+pulse", "") == a[1] for a in allA])
    words = {"sub_same_len": 0, "sub_diff_len": 0, "ins": 0, "del": 0, "ok": 0}
    pairs = {}
    for _, toks, got in res:
        for op, a, b in align(toks, got):
            if op == "eq": words["ok"] += 1
            elif op == "ins": words["ins"] += 1
            elif op == "del": words["del"] += 1
            else:
                wa, wb = v2.LEX[a], v2.LEX[b]
                if len(wa) == len(wb):
                    words["sub_same_len"] += 1
                    for s, t in zip(wa, wb):
                        if v2.cidx(s) != v2.cidx(t) or s[4] != t[4]:
                            k = (cat(s), cat(t)); pairs[k] = pairs.get(k, 0) + 1
                else:
                    words["sub_diff_len"] += 1
    out = dict(snr=snr, N=N, notes=len(allA), exact=exact, category_ok=catok, matrix=acc, words=words,
               pairs=sorted([[a, b, n] for (a, b), n in pairs.items()], key=lambda z: -z[2]))
    json.dump(out, open(f"confusion_{int(snr)}.json", "w"), indent=1)
    print(f"snr {snr}: {len(allA)} notes, exact class {exact:.3f}, right category {catok:.3f}; words {words}")
    print("top note pairs in word substitutions:", out["pairs"][:10])

def seg_breakdown(snr, N):
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(trial, [(snr, 3000 + i) for i in range(N)]))
    feats = {}
    tot = {}
    for _, toks, got in res:
        for t in toks:
            for f in set(cat(s).split("+")[0] if s[0] != 2 else "clicks" for s in v2.LEX[t]):
                tot[f] = tot.get(f, 0) + 1
        for op, a, b in align(toks, got):
            if op in ("sub", "del") and a is not None:
                for f in set(cat(s).split("+")[0] if s[0] != 2 else "clicks" for s in v2.LEX[a]):
                    feats[f] = feats.get(f, 0) + 1
    return {f: (feats.get(f, 0), tot[f], round(feats.get(f, 0) / tot[f], 3)) for f in tot}
