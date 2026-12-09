import numpy as np, json, sys
import v3, noise
from concurrent.futures import ProcessPoolExecutor


def align(a, b):
    """Edit-distance alignment of true vs decoded word lists -> [(op, true, decoded)]."""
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

def cat(s):
    shape, a, b, tex, lg = s
    if shape == 2: return "clicks"
    base = "flat" if (shape == 0 and a == b) else ("rise" if shape == 0 and b > a else "fall" if shape == 0 else ("arch" if b > a else "dip"))
    if tex == 1: return "warble"
    return base + ("+pulse" if tex == 2 else "")

TOKS = [t for t in v3.TOKS if t != "<sp>"]

def trial(args):
    snr, seed = args
    rng = np.random.default_rng(seed)
    toks = [TOKS[i] for i in rng.integers(0, len(TOKS), 5)]
    x = v3.synth(v3.tokens_to_seq(toks), rng); pos = list(v3.synth.last_pos)
    y = noise.channel(x, rng, snr, rev=False)
    xd = y + np.random.default_rng(0).standard_normal(len(y)) * 1e-3 * np.max(np.abs(y))
    S = v3.norm_spec(xd); Sh = v3.blur_spec(S); A = v3.click_envelope(xd, S.shape[0])
    C = v3.contour_scores(Sh, A); LL = v3.texture_ll(v3.texture_features(A, Sh))
    v3.CLICK_OK = v3.click_ok(A, S.shape[0])
    SB, SE = v3.syllable_tables(C, v3.dip_frames(S), LL)
    out = []
    for s0, n, s in pos:
        t = s0 // v3.HOP; best = (-1e9, None)
        for dt in range(-3, 4):
            tt = min(max(t + dt, 0), SB.shape[2] - 1)
            for L in (0, 1):
                v = SB[:, L, tt].copy()
                c = int(v.argmax())
                if v[c] > best[0]: best = (v[c], (c, L, tt))
        c, L, tt = best[1]
        sh, a, b, wb = v3.cspec(c)
        tex = 1 if wb else (2 if (L == 1 and sh != 2 and LL[1, tt] > LL[0, tt]) else 0)
        out.append((cat(s), cat((sh, a, b, tex, L))))
    r = v3.decode(y)
    return out, toks, [t for t in r["toks"] if t not in (",", ".")]

if __name__ == "__main__":
    snr = float(sys.argv[1]); N = int(sys.argv[2])
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(trial, [(snr, 3000 + i) for i in range(N)]))
    m = {}
    for A, _, _ in res:
        for tc, pc in A:
            m.setdefault(tc, {}); m[tc][pc] = m[tc].get(pc, 0) + 1
    words = {"sub_same_len": 0, "sub_diff_len": 0, "ins": 0, "del": 0, "ok": 0}
    feats, tot = {}, {}
    for _, toks, got in res:
        for t in toks:
            for f in set(cat(s).split("+")[0] if "+" not in cat(s) else "pulse" for s in v3.LEX[t]):
                tot[f] = tot.get(f, 0) + 1
        for op, a, b in align(toks, got):
            if op == "eq": words["ok"] += 1
            elif op in ("ins", "del"): words[op] += 1
            else: words["sub_same_len" if len(v3.LEX[a]) == len(v3.LEX[b]) else "sub_diff_len"] += 1
            if op in ("sub", "del") and a:
                for f in set(cat(s).split("+")[0] if "+" not in cat(s) else "pulse" for s in v3.LEX[a]):
                    feats[f] = feats.get(f, 0) + 1
    json.dump(dict(matrix=m, words=words, wer={f: [feats.get(f, 0), tot[f]] for f in tot}), open(f"confusion_{int(snr)}dB.json", "w"))
    cols = ["flat", "rise", "fall", "arch", "dip", "warble", "flat+pulse", "rise+pulse", "fall+pulse", "arch+pulse", "dip+pulse", "clicks"]
    print(f"snr {snr}", words)
    print("%-11s" % "", " ".join("%5s" % c[:5] for c in cols))
    for r in cols:
        if r in m:
            n = sum(m[r].values()); print("%-11s" % r, " ".join("%5.0f" % (100 * m[r].get(c, 0) / n) for c in cols), n)
    print({f: round(feats.get(f, 0) / tot[f], 3) for f in tot})
