"""Chirp language v1: textured syllables, variable timing, rule-built sparse lexicon, word-level decoding.

Syllable = (a, b, tex, long): pitch glide from level a to level b (4 levels, 1.5-4.8 kHz),
texture 0 smooth / 1 warble (30 Hz pitch wobble) / 2 buzz (50 Hz pulse flutter), short or long.
Words follow phonotactic rules (see candidates()) and are picked so no two sound too alike.
"""
import numpy as np, itertools, re, zlib
import codec, lang

FS = 48000
LV = list(np.geomspace(1500, 4800, 4))
TEX = ["smooth", "warble", "buzz"]
SHORT, LONG = 0.075, 0.150
GAP_IN, GAP_WORD, GAP_COMMA, GAP_STOP = 0.022, 0.110, 0.280, 0.450
WARBLE_HZ, WARBLE_DEPTH, BUZZ_HZ = 15.0, 0.07, 50.0
JIT = 0.12  # +-12% timing jitter on syllables, +-20% on gaps


# ------------------------------------------------------------------ synthesis
def syl_wave(a, b, tex, T):
    n = int(T * FS)
    t = np.arange(n) / FS
    f = LV[a] * (LV[b] / LV[a]) ** (t / T)
    if tex == 1:
        f = f * (1 + WARBLE_DEPTH * np.sin(2 * np.pi * WARBLE_HZ * t))
    ph = 2 * np.pi * np.cumsum(f) / FS
    x = np.sin(ph) + 0.25 * np.sin(2 * ph)
    if tex == 2:
        x = x * (0.12 + 0.88 * (0.5 - 0.5 * np.cos(2 * np.pi * BUZZ_HZ * t)) ** 3) * 1.6
    r = int(0.008 * FS)
    e = np.ones(n)
    w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r))
    e[:r] = w
    e[-r:] = w[::-1]
    return x * e


END_GAP = 0.06


def end_signature():
    """Sign-off: the start chirp reversed ("oo-wheee"), so the decoder knows where the message ends."""
    p = codec.Params()
    pre = codec.synth_preamble(p)[: int(p.pre_ms / 1000 * FS)]
    h = len(pre) // 2
    return np.concatenate([pre[h:2 * h], pre[:h]])


def find_signature(x, tpl, lo=0):
    """Two-half matched filter (as codec v0): both halves must match, so one stray whistle can't."""
    from scipy import signal as sg
    h = len(tpl) // 2
    seg = x[lo:]
    rs = []
    for part in (tpl[:h], tpl[h:2 * h]):
        part = part / np.linalg.norm(part)
        c = sg.fftconvolve(seg, part[::-1], mode="valid")
        e = np.sqrt(sg.fftconvolve(seg ** 2, np.ones(len(part)), mode="valid").clip(1e-12))
        e = np.maximum(e, 0.3 * np.percentile(e, 90))
        r = np.abs(sg.hilbert(c)) / e
        r = sg.order_filter(r, np.ones(97), 96) if len(r) > 97 else r
        rs.append(r)
    n = min(len(rs[0]) - h, len(rs[1]))
    if n <= 0:
        return None, 0.0
    r = np.minimum(rs[0][:n], rs[1][h:h + n])
    i = int(np.argmax(r))
    return lo + i, float(r[i])


def synth(seq, rng=None, jitter=True):
    """seq: list of ('syl', (a,b,tex,long)) or ('gap', seconds)."""
    rng = rng or np.random.default_rng()
    p = codec.Params()
    parts = [np.zeros(int(0.3 * FS)), codec.synth_preamble(p)[: int(p.pre_ms / 1000 * FS)], np.zeros(int(0.06 * FS))]
    pos = []
    for kind, v in seq:
        if kind == "syl":
            a, b, tex, lg = v
            T = (LONG if lg else SHORT) * (1 + (rng.uniform(-JIT, JIT) if jitter else 0))
            pos.append((sum(len(q) for q in parts), int(T * FS), v))
            parts.append(syl_wave(a, b, tex, T))
        else:
            g = v * (1 + (rng.uniform(-0.2, 0.2) if jitter else 0))
            parts.append(np.zeros(int(g * FS)))
    parts.append(np.zeros(int(END_GAP * FS)))
    parts.append(end_signature())
    parts.append(np.zeros(int(0.4 * FS)))
    x = np.concatenate(parts)
    synth.last_pos = pos
    return 0.5 * x / np.max(np.abs(x))


# ------------------------------------------------------------------ lexicon
def candidates(maxlen=3):
    """Phonotactic rules:
    1. a word opens with a smooth syllable
    2. never two textured syllables in a row
    3. only the last syllable of a word may be long
    4. inside a word, pitch jumps at every syllable boundary (next starts away from where the last ended),
       so a boundary is audible even when the gap is masked (cf. the Obligatory Contour Principle)
    5. a textured syllable is always long (hence word-final), so the wobble lasts long enough to hear"""
    out = []
    for k in range(1, maxlen + 1):
        def rec(prefix):
            i = len(prefix)
            if i == k:
                out.append(tuple(prefix))
                return
            starts = range(4) if i == 0 else [a for a in range(4) if a != prefix[-1][1]]
            for a in starts:
                for b in range(4):
                    for lg in ([0, 1] if i == k - 1 else [0]):
                        # rule 5: a textured syllable is always long, so the wobble has time to be heard
                        for tex in ([0, 1, 2] if (i > 0 and lg == 1) else [0]):
                            rec(prefix + [(a, b, tex, lg)])
        rec([])
    return out


TEXW = 0.75  # texture alone never separates two words: it is a bonus layer, shape carries meaning


def syl_dist(s, t):
    return abs(s[0] - t[0]) + abs(s[1] - t[1]) + TEXW * (s[2] != t[2]) + 1.0 * (s[3] != t[3])


def word_dist(u, v):
    if len(u) != len(v):
        return 99
    return sum(syl_dist(s, t) for s, t in zip(u, v))


def word_dur(w):
    return sum(LONG if s[3] else SHORT for s in w) + GAP_IN * (len(w) - 1)


def build_lexicon(dmin=2.0, maxlen=4):
    """Tiered: TIER1 -> 1 syllable, digits+TIER2 -> 2, TIER3+letters -> 3; overflow spills to longer words.
    Within a length, a word is only accepted if it differs from every other by >= dmin (see syl_dist)."""
    import vocab
    rng = np.random.default_rng(7)
    cands = candidates(maxlen)
    tie = rng.random(len(cands))
    # order by syllable count only (random within): long + textured endings get a fair share of words
    cands = [w for _, w in sorted(zip(tie, cands), key=lambda p: (len(p[1]), p[0]))]
    pools = {k: [w for w in cands if len(w) == k] for k in range(1, maxlen + 1)}
    used = {k: [] for k in range(1, maxlen + 1)}

    def take(k):
        while k <= maxlen:
            for j, w in enumerate(pools[k]):
                if all(word_dist(w, u) >= dmin for u in used[k]):
                    used[k].append(w)
                    pools[k] = pools[k][j + 1:]  # earlier ones are now too close or used
                    return w
            k += 1
        raise RuntimeError("vocabulary space exhausted")

    lex = {}
    for tier, k in ((vocab.TIER1, 1), (vocab.DIGITS + vocab.TIER2, 2), (vocab.TIER3 + vocab.LETTERS, 3)):
        for tok in tier:
            if tok not in lex:
                lex[tok] = take(k)
    checks = [take(3) for _ in range(32)]
    return lex, checks


LEX, CHECKS = build_lexicon()
TOKS = list(LEX)
TOK_ID = {t: i for i, t in enumerate(TOKS)}


def check_of(tok_ids):
    return zlib.crc32(bytes(sum(([i >> 8, i & 255] for i in tok_ids), []))) % len(CHECKS)


def text_to_tokens(text):
    import vocab
    return vocab.condense(text)


def _old_text_to_tokens(text):
    """Tokens incl. pause markers ',' and '.' (pauses, not words)."""
    text = text.lower().replace("’", "'")
    toks = []
    for m in re.finditer(r"[a-z0-9'\-]+|[?!.,]", text):
        w = m.group(0)
        if w in (",", "."):
            toks.append(w)
        elif w in LEX and not (len(w) == 1 and w.isalnum()):
            toks.append(w)
        else:
            w2 = re.sub(r"[^a-z0-9]", "", w)
            if w2 in LEX and len(w2) > 1:
                toks.append(w2)
            elif w2:
                toks += list(w2) + ["<sp>"]
    # a spelled word right before a pause/end doesn't need its <sp>
    out = []
    for i, t in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if t == "<sp>" and (nxt is None or nxt in (",", ".", "?", "!")):
            continue
        out.append(t)
    while out and out[-1] in (",", "."):
        out.pop()
    return out


def tokens_to_seq(toks):
    seq, words = [], [t for t in toks if t not in (",", ".")]
    ids = [TOK_ID[t] for t in words]
    first = True
    for t in toks + ["<check>"]:
        if t in (",", "."):
            seq.append(("gap", GAP_COMMA if t == "," else GAP_STOP))
            first = True
            continue
        if not first and seq and seq[-1][0] == "syl":
            seq.append(("gap", GAP_WORD))
        w = CHECKS[check_of(ids)] if t == "<check>" else LEX[t]
        for i, s in enumerate(w):
            if i:
                seq.append(("gap", GAP_IN))
            seq.append(("syl", s))
        first = False
    return seq


def tokens_to_text(toks):
    out, spelling = "", False
    for t in toks:
        if t == "<sp>":
            spelling = False
            continue
        if t in "?!.,":
            out += t
            spelling = False
            continue
        ch = len(t) == 1 and t.isalnum()
        out += t if (ch and spelling) else (" " if out else "") + t
        spelling = ch
    return out


# ------------------------------------------------------------------ decoding
import os
NFFT, HOP = int(os.environ.get('V1_NFFT', 512)), int(os.environ.get('V1_HOP', 96))  # analysis window / hop
P0 = codec.Params()
_dec0 = codec.Decoder(P0, codec.build_inventory(P0))  # used for preamble sync only
FREQS = np.fft.rfftfreq(NFFT, 1 / FS)
BINS = np.where((FREQS >= 1200) & (FREQS <= 11040))[0]
FB = FREQS[BINS]


FRAME_NORM = False


def norm_spec(x):
    win = np.hanning(NFFT)
    nfr = 1 + (len(x) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(nfr)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * win, axis=1))[:, BINS] ** 2
    # late-reverb suppression (as v0, rescaled to this hop)
    rt60, d = 0.4, max(1, int(round(0.025 * FS / HOP)))
    ad, a1 = np.exp(-2 * 6.9 * (d * HOP / FS) / rt60), np.exp(-2 * 6.9 * (HOP / FS) / rt60)
    late = np.zeros_like(S)
    for t in range(d, nfr):
        late[t] = np.maximum(S[t - d] * ad, late[t - 1] * a1)
    S = np.maximum(S - 1.5 * late, 0.05 * S)
    S = np.log1p(S / (np.median(S) + 1e-12))
    S = np.maximum(S - np.median(S, axis=0, keepdims=True), 0)
    if FRAME_NORM:
        return S / (S.sum(axis=1, keepdims=True) + 1e-9)
    # keep loudness: scale so the loudest frames sum to ~1 (signal frames stand out from noise)
    tot = S.sum(axis=1)
    return S / (np.percentile(tot, 98) + 1e-9)


def frames_for(T):
    return max(1, int((T * FS - NFFT) // HOP) + 1)


JF = (0.88, 0.94, 1.0, 1.06, 1.12)
NS_SHORT = [frames_for(SHORT * k) for k in JF]
NS_LONG = [frames_for(LONG * k) for k in JF]
NS = NS_SHORT + NS_LONG
# syllable durations in frames for each template, and allowed gaps (frames) per gap class
DUR = [int(round(SHORT * k * FS / HOP)) for k in JF] + [int(round(LONG * k * FS / HOP)) for k in JF]


def _gap_opts(g, step):
    lo, hi = int(g * 0.8 * FS / HOP), int(np.ceil(g * 1.2 * FS / HOP))
    return list(range(lo, hi + 1, step))


GAPS = [(0, _gap_opts(GAP_IN, 2)), (1, _gap_opts(GAP_WORD, 4)), (2, _gap_opts(GAP_COMMA, 8)), (3, _gap_opts(GAP_STOP, 12))]


def blur_spec(S):
    """Blur along frequency (+ 2nd harmonic) so a contour score is a sum of lookups."""
    sig = max(1.0, 110 / (FS / NFFT))
    k = np.arange(-int(3 * sig), int(3 * sig) + 1)
    g = np.exp(-0.5 * (k / sig) ** 2)
    Sb = np.apply_along_axis(lambda r: np.convolve(r, g, mode="same"), 1, S)
    h_idx = np.searchsorted(FB, 2 * FB)
    valid = h_idx < len(FB)
    Sh = Sb.copy()
    Sh[:, valid] += 0.3 * Sb[:, h_idx[valid]]
    return Sh


def contour_scores(Sh):
    """C[c, ni, t] = mean over n frames of Sh along contour c (16) of length NS[ni] starting at t."""
    T = Sh.shape[0]
    C = np.full((16, len(NS), T), -1.0)
    for c in range(16):
        a, b = divmod(c, 4)
        for ni, n in enumerate(NS):
            dur = ((n - 1) * HOP + NFFT) / FS
            tc = (np.arange(n) * HOP + NFFT / 2) / FS
            f = LV[a] * (LV[b] / LV[a]) ** (tc / dur)
            bi = np.clip(np.searchsorted(FB, f), 0, len(FB) - 1)
            L = T - n + 1
            if L <= 0:
                continue
            acc = np.zeros(L)
            for j in range(n):
                acc += Sh[j:j + L, bi[j]]
            C[c, ni, :L] = acc / n
    return C


THETA = 0.03  # frame-score threshold (tuned)
CONTRAST = True
GMIN = 4      # min gap frames between syllables (8 ms)


DIP_W = 3.0


def dip_frames(S):
    """1 where loudness drops well below its local peak (a gap between syllables)."""
    a = S.sum(axis=1)
    w = int(0.06 * FS / HOP)
    from scipy.ndimage import maximum_filter1d
    pk = maximum_filter1d(a, 2 * w + 1)
    return (a < 0.3 * pk).astype(float)


def segment(C, start, dips=None):
    """Semi-Markov DP: frames are gap (reward 0) or inside a syllable (reward score-THETA per frame,
    minus a penalty for every quiet 'dip' frame a syllable would swallow)."""
    best_c = C.max(axis=0)  # (ni, t) best contour score
    if CONTRAST:  # how much better the best contour fits than a typical one: noise fits all about equally
        best_c = best_c - np.median(C, axis=0)
    if dips is not None:
        cd = np.concatenate([[0], np.cumsum(dips)])
        for ni, n in enumerate(NS):
            L = len(dips) - n + 1
            if L > 0:
                best_c[ni, :L] -= DIP_W * THETA * (cd[n:n + L] - cd[:L]) / n
    T = C.shape[2]
    V = np.full(T + 1, -np.inf)
    back = [None] * (T + 1)
    V[start] = 0.0
    for t in range(start, T):
        if V[t] == -np.inf:
            continue
        if V[t] > V[t + 1]:
            V[t + 1], back[t + 1] = V[t], ("gap", t)
        for ni, n in enumerate(NS):
            e = t + n + GMIN
            if e > T:
                continue
            r = V[t] + n * (best_c[ni, t] - THETA)
            if r > V[e]:
                V[e], back[e] = r, ("syl", t, ni)
    t = int(np.argmax(V))
    segs = []
    while t > start and back[t] is not None:
        b = back[t]
        if b[0] == "syl":
            segs.append((b[1], b[2]))
            t = b[1]
        else:
            t = b[1]
    return segs[::-1]


def box_lp(z, ms=1.2, passes=3):
    k = max(1, int(ms / 1000 * FS))
    w = np.ones(k) / k
    for _ in range(passes):
        z = np.convolve(z, w, mode="same")
    return z


def tone_pow(v, hz):
    v = v - v.mean()
    tt = np.arange(len(v)) / FS
    return abs(np.sum(v * np.exp(-2j * np.pi * hz * tt))) ** 2 / (np.sum(v ** 2) * len(v) + 1e-12)


def texture_features(x, t_frame, ni, c):
    a, b = divmod(c, 4)
    n = NS[ni]
    s0 = t_frame * HOP
    N = (n - 1) * HOP + NFFT
    seg = x[s0:s0 + N]
    if len(seg) < N:
        seg = np.pad(seg, (0, N - len(seg)))
    tt = np.arange(N) / FS
    f = LV[a] * (LV[b] / LV[a]) ** (tt / (N / FS))
    z = seg * np.exp(-1j * 2 * np.pi * np.cumsum(f) / FS)
    z = box_lp(z.real) + 1j * box_lp(z.imag)
    m = int(0.012 * FS)
    z = z[m:-m]
    inst = np.clip(np.diff(np.unwrap(np.angle(z))) * FS / (2 * np.pi), -800, 800)
    mag = np.abs(z)
    return np.log(np.array([tone_pow(inst, WARBLE_HZ), tone_pow(mag, BUZZ_HZ), np.std(mag) / (mag.mean() + 1e-9)]) + 1e-6)


TEX_MODEL = None  # (means[3,3], var[3]) loaded from tex_model.json (train1.py)
try:
    import json, os
    _tm = json.load(open(os.path.join(os.path.dirname(__file__), "tex_model.json")))
    TEX_MODEL = (np.array(_tm["mu"]), np.array(_tm["var"]))
    pass
except Exception:
    pass


def texture_loglik(feat):
    mu, var = TEX_MODEL
    return -0.5 * (((feat[None, :] - mu) ** 2) / var[None, :]).sum(1)


W_CONT, W_TEX, W_LEN, P_INS, P_GAP = 6.0, 0.5, 2.0, 4.0, 2.0
WEAK = 0.45
GAP_SPLIT = 0.060  # gaps shorter than this are inside a word


def syl_match(sy, spec):
    """log-score that observed syllable sy=(t, ni, sbest, ll) is spec=(a,b,tex,long)."""
    t, ni, sbest, ll = sy[:4]
    a, b, tex, lg = spec
    c = 4 * a + b
    sc = W_CONT * np.log((max(CC[c, ni, t], 0) + 1e-3) / (sbest + 1e-3))
    sc += W_TEX * (ll[tex] - ll.max())
    sc -= W_LEN * ((ni >= len(NS_SHORT)) != lg)
    return sc


def parse_words(syls, gaps):
    """Viterbi over the syllable string: each step is a lexicon word (1-3 syllables) or a skipped
    noise syllable. Pauses are soft evidence for word edges. The final word comes from CHECKS."""
    m = len(syls)
    lex = [(TOKS[i], LEX[TOKS[i]]) for i in range(len(TOKS))]
    by_len = {k: [(t, w) for t, w in lex if len(w) == k] for k in (1, 2, 3)}
    chk_by_len = {k: [(i, w) for i, w in enumerate(CHECKS) if len(w) == k] for k in (1, 2, 3)}

    def word_score(i, w):
        k = len(w)
        sc = sum(syl_match(syls[i + j], w[j]) for j in range(k))
        sc -= P_GAP * sum(gaps[i + j] >= GAP_SPLIT for j in range(k - 1))      # split inside word
        if i + k < m:
            sc -= P_GAP * (gaps[i + k - 1] < GAP_SPLIT)                         # no pause after word
        return sc

    def best_word(i, k, table):
        bs, bw = -1e9, None
        for t, w in table[k]:
            v = word_score(i, w)
            if v > bs:
                bs, bw = v, t
        return bs, bw

    cache = {}
    V = [-1e9] * (m + 1)
    B = [None] * (m + 1)
    V[0] = 0.0
    for i in range(m):
        if V[i] <= -1e8:
            continue
        if V[i] - P_INS > V[i + 1]:
            V[i + 1], B[i + 1] = V[i] - P_INS, ("skip", i)
        for k in (1, 2, 3):
            if i + k > m:
                continue
            bs, bw = cache.setdefault((i, k), best_word(i, k, by_len))
            if V[i] + bs > V[i + k]:
                V[i + k], B[i + k] = V[i] + bs, ("word", i, bw, k)
    # final check word, then any trailing syllables are noise
    best = (-1e9, None)
    for j in range(m):
        for k in (1, 2, 3):
            if j + k > m or V[j] <= -1e8:
                continue
            cs, ci = best_word(j, k, chk_by_len)
            tot = V[j] + cs - P_INS * (m - j - k)
            if tot > best[0]:
                best = (tot, (j, ci))
    if best[1] is None:
        return [], None
    j, ci = best[1]
    out = []
    while j > 0:
        b = B[j]
        if b[0] == "word":
            out.append((b[1], b[2], b[3]))
            j = b[1]
        else:
            j = b[1]
    return out[::-1], ci


def rhythm_dp(C, start, dips=None, slack=6, end=None):
    """Syllables and gaps must follow the language's rhythm: syllables are short or long (+-12%),
    gaps are one of 4 classes (in-word, word, comma, stop; +-20%). Noise can't easily fake that."""
    best_c = C.max(axis=0)
    if CONTRAST:
        best_c = best_c - np.median(C, axis=0)
    if dips is not None:
        cd = np.concatenate([[0], np.cumsum(dips)])
        for ni, n in enumerate(NS):
            L = len(dips) - n + 1
            if L > 0:
                best_c[ni, :L] -= DIP_W * THETA * (cd[n:n + L] - cd[:L]) / n
    T = C.shape[2]
    R = np.array([NS[i] * (best_c[i] - THETA) for i in range(len(NS))])  # (ni, t)
    V = np.full(T + 1, -np.inf)
    back = {}
    for d in range(-slack, slack + 1):
        if 0 <= start + d < T:
            V[start + d] = 0.0
    fin = (-np.inf, None)
    for t in range(max(0, start - slack), T):
        if V[t] == -np.inf:
            continue
        for ni in range(len(NS)):
            e = t + DUR[ni]
            if t + NS[ni] > T:
                continue
            r = V[t] + R[ni, t]
            if r > fin[0] and (end is None or abs(e + END_GAP * FS / HOP - end) <= slack + 4):
                fin = (r, (t, ni))
            for gc, opts in GAPS:
                for g in opts:
                    u = e + g
                    if u < T and r > V[u]:
                        V[u] = r
                        back[u] = (t, ni, gc)
    if fin[1] is None:
        return [], []
    t, ni = fin[1]
    syl, gcs = [(t, ni)], []
    while t in back:
        pt, pni, gc = back[t]
        syl.append((pt, pni))
        gcs.append(gc)
        t = pt
    return syl[::-1], gcs[::-1]


def decode(x):
    S = norm_spec(x)
    i_s, ps = _dec0.find_preamble_coherent(x)
    start = int((i_s + P0.pre_ms / 1000 * FS + 0.06 * FS) / HOP)
    global CC
    Sh = blur_spec(S)
    C = CC = contour_scores(Sh)
    ie, es = find_signature(x, end_signature(), lo=int(i_s + 0.3 * FS))
    end = ie / HOP if ie is not None and es > 0.05 else None
    segs, gcs = rhythm_dp(C, min(start, C.shape[2] - 1), dip_frames(S), end=end)
    if not segs and end is not None:
        segs, gcs = rhythm_dp(C, min(start, C.shape[2] - 1), dip_frames(S))
    if not segs:
        return dict(ok=False, text="", toks=[], info="nothing heard")
    syls = []
    for t, ni in segs:
        c = int(C[:, ni, t].argmax())
        ll = texture_loglik(texture_features(x, t, ni, c))
        strength = float(C[c, ni, t] - np.median(C[:, ni, t]))
        syls.append((t, ni, float(max(C[c, ni, t], 0)), ll, c, strength))
    med = np.median([sy[5] for sy in syls])
    groups, cur, pauses = [], [syls[0]], []
    for sy, gc in zip(syls[1:], gcs):
        if gc == 0:
            cur.append(sy)
        else:
            groups.append(cur); pauses.append(gc); cur = [sy]
    groups.append(cur)
    # a group much fainter than the rest of the message is probably a stray sound: drop it
    keep = [max(sy[5] for sy in g) >= WEAK * med for g in groups]
    keep[-1] = True
    G2, P2 = [], []
    for gi, g in enumerate(groups):
        if keep[gi]:
            G2.append(g)
            if gi < len(pauses):
                P2.append(pauses[gi])
        elif gi < len(pauses) and P2:
            P2[-1] = max(P2[-1], pauses[gi])
    groups, pauses = G2, P2
    toks = []
    for gi, g in enumerate(groups[:-1]):
        toks.append(rescore_span(x, g, [(t, LEX[t]) for t in TOKS]))
        if pauses[gi] == 2:
            toks.append(",")
        elif pauses[gi] == 3:
            toks.append(".")
    ci = rescore_span(x, groups[-1], list(enumerate(CHECKS)))
    ids = [TOK_ID[t] for t in toks if t in TOK_ID]
    ok = ci is not None and ci == check_of(ids)
    return dict(ok=bool(ok), toks=toks, text=tokens_to_text(toks), segs=syls, check=ci)


def _nominal(w):
    """frame offsets and template index of each syllable of w at nominal timing."""
    out, t = [], 0.0
    for j, sp in enumerate(w):
        d = (LONG if sp[3] else SHORT) * FS / HOP
        out.append((t, d))
        t += d + GAP_IN * FS / HOP
    return out, t - GAP_IN * FS / HOP


def rescore_span(x, g, table, top=6):
    """Re-decode a pause-delimited span against whole lexicon words: each candidate word is stretched
    to the span (+-15%) and scored syllable by syllable, so the lexicon decides how many syllables
    the span holds. Fixes split/merged syllables that the rhythm pass got wrong."""
    s0 = g[0][0]
    e0 = g[-1][0] + DUR[g[-1][1]]
    span = e0 - s0
    cands = []
    for key, w in table:
        offs, dur = _nominal(w)
        k = span / dur
        if not 0.8 <= k <= 1.25:
            continue
        sc = -3.0 * abs(np.log(k))
        pos = []
        for (o, d), sp in zip(offs, w):
            t = int(round(s0 + o * k))
            dd = d * k
            ni = int(np.argmin([abs(D - dd) for D in DUR]))
            a, b, tex, lg = sp
            c = 4 * a + b
            # allow +-2 frames of local slop
            best = max(CC[c, ni, max(0, t + dt)] for dt in (-2, 0, 2))
            ref = max(CC[:, ni, max(0, t)].max(), 1e-3)
            sc += W_CONT * np.log((max(best, 0) + 1e-3) / (ref + 1e-3))
            sc -= W_LEN * ((ni >= len(NS_SHORT)) != lg)
            pos.append((t, ni, c, tex))
        cands.append((sc, key, pos))
    if not cands:
        return best_word(g, table)
    cands.sort(key=lambda z: -z[0])
    best = (-1e9, None)
    for sc, key, pos in cands[:top]:
        for t, ni, c, tex in pos:
            ll = texture_loglik(texture_features(x, t, ni, c))
            sc += W_TEX * (ll[tex] - ll.max())
        if sc > best[0]:
            best = (sc, key)
    return best[1]


def best_word(g, table):
    """Best lexicon entry for an observed syllable group; longer groups fall back to splits."""
    k = len(g)
    best = (-1e9, None)
    for key, w in table:
        if len(w) == k:
            v = sum(syl_match(sy, sp) for sy, sp in zip(g, w))
            if v > best[0]:
                best = (v, key)
    if best[1] is None and k > 3:
        return best_word(g[:3], table)
    return best[1] if best[1] is not None else "?"


# ------------------------------------------------------------------ v1.1 decoder: lexicon-constrained search
GAP_PRIOR = {1: 0.0, 2: 0.0, 3: 0.0}
WORD_COST = float(os.environ.get('V1_WC', 0.7))  # each word must earn its place: stops silence or noise being read as extra short words


def syllable_tables(C, dips=None):
    """For every contour c, length class L (short/long) and start frame t: best syllable score (over the
    5 jittered durations of that class) and the frame where that syllable ends."""
    best_c = C - np.median(C, axis=0, keepdims=True) if CONTRAST else C.copy()
    if dips is not None:
        cd = np.concatenate([[0], np.cumsum(dips)])
        for ni, n in enumerate(NS):
            L = len(dips) - n + 1
            if L > 0:
                best_c[:, ni, :L] -= DIP_W * THETA * (cd[n:n + L] - cd[:L]) / n
    T = C.shape[2]
    R = np.stack([NS[ni] * (best_c[:, ni, :] - THETA) for ni in range(len(NS))], axis=1)  # (16, ni, T)
    SB = np.full((16, 2, T), -1e3)
    SE = np.zeros((16, 2, T), int)
    for L, idx in ((0, range(5)), (1, range(5, 10))):
        idx = list(idx)
        sub = R[:, idx, :]
        am = sub.argmax(axis=1)
        SB[:, L, :] = sub.max(axis=1)
        SE[:, L, :] = np.arange(T)[None, :] + np.array([DUR[i] for i in idx])[am]
    return SB, SE


def word_tables(SB, SE, words):
    """Greedy left-to-right alignment of each word at every start frame -> score W and end frame E."""
    T = SB.shape[2]
    W = np.zeros((len(words), T))
    E = np.zeros((len(words), T), int)
    tt = np.arange(T)
    gin = _gap_opts(GAP_IN, 1)
    for wi, w in enumerate(words):
        cur = tt.copy()
        sc = np.zeros(T)
        for j, (a, b, tex, lg) in enumerate(w):
            c = 4 * a + b
            ok = cur < T
            cc = np.minimum(cur, T - 1)
            sc += np.where(ok, SB[c, lg, cc], -1e3)
            end = np.where(ok, SE[c, lg, cc], T + 10)
            if j + 1 < len(w):
                a2, b2, _, lg2 = w[j + 1]
                c2 = 4 * a2 + b2
                cands = np.stack([np.minimum(end + g, T - 1) for g in gin])
                vals = SB[c2, lg2][cands]
                k = vals.argmax(axis=0)
                cur = np.where(end + 1 < T, cands[k, tt], T + 10)
            else:
                cur = end
        W[wi] = sc
        E[wi] = cur
    return W, E


def search(W, E, Wc, Ec, start, end=None, slack=6):
    T = W.shape[1]
    V = np.full(T + 400, -np.inf)
    Bt = np.full(T + 400, -1); Bw = np.full(T + 400, -1); Bg = np.full(T + 400, -1)
    for d in range(-slack, slack + 1):
        if 0 <= start + d < T:
            V[start + d] = 0.0
    gap_sets = [(gc, np.array(_gap_opts(g, 2 if gc == 1 else 4))) for gc, g in ((1, GAP_WORD), (2, GAP_COMMA), (3, GAP_STOP))]
    fin = (-np.inf, None)
    endgap = END_GAP * FS / HOP
    for t in range(max(0, start - slack), T):
        if V[t] == -np.inf:
            continue
        vals = V[t] + W[:, t] - WORD_COST
        ends = E[:, t]
        good = ends < T
        # finish with a check word
        cv = V[t] + Wc[:, t]
        ce = Ec[:, t]
        okc = ce < T if end is None else (np.abs(ce + endgap - end) <= slack + 6)
        if okc.any():
            i = int(np.argmax(np.where(okc, cv, -np.inf)))
            if cv[i] > fin[0] and okc[i]:
                fin = (cv[i], (t, i))
        for gc, opts in gap_sets:
            for g in opts:
                u = ends + g
                m = good & (u < T)
                if not m.any():
                    continue
                cand = vals + GAP_PRIOR[gc]
                idx = np.where(m)[0]
                order = idx[np.argsort(cand[idx])]
                uu = u[order]
                better = cand[order] > V[uu]
                order, uu = order[better], uu[better]
                V[uu] = cand[order]; Bt[uu] = t; Bw[uu] = order; Bg[uu] = gc
    if fin[1] is None:
        return None
    t, ci = fin[1]
    seq = []
    while Bt[t] >= 0:
        seq.append((Bt[t], Bw[t], Bg[t]))
        t = Bt[t]
    return seq[::-1], ci


def decode2(x):
    # a whisper of dither: real microphones are never perfectly silent, and pure digital silence
    # makes the noise-floor estimates degenerate
    x = x + np.random.default_rng(0).standard_normal(len(x)) * 1e-3 * np.max(np.abs(x))
    S = norm_spec(x)
    i_s, ps = _dec0.find_preamble_coherent(x)
    start = int((i_s + P0.pre_ms / 1000 * FS + 0.06 * FS) / HOP)
    ie, es = find_signature(x, end_signature(), lo=int(i_s + 0.3 * FS))
    end = ie / HOP if ie is not None and es > 0.05 else None
    C = contour_scores(blur_spec(S))
    SB, SE = syllable_tables(C, dip_frames(S))
    words = [LEX[t] for t in TOKS]
    W, E = word_tables(SB, SE, words)
    Wc, Ec = word_tables(SB, SE, CHECKS)
    res = search(W, E, Wc, Ec, start, end)
    if res is None and end is not None:
        res = search(W, E, Wc, Ec, start, None)
    if res is None:
        return dict(ok=False, toks=[], text="", info="nothing heard")
    seq, ci = res
    toks = []
    for t, wi, gc in seq:
        toks.append(TOKS[wi])
        if gc == 2:
            toks.append(",")
        elif gc == 3:
            toks.append(".")
    ids = [TOK_ID[t] for t in toks if t in TOK_ID]
    ok = ci == check_of(ids)
    return dict(ok=bool(ok), toks=toks, text=tokens_to_text(toks), check=ci, words=seq)


decode_v10 = decode
decode = decode2
