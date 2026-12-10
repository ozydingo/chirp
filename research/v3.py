"""Chirp language v1.3 (clicks are one note; pulse and clicks heard via a fast 2 ms loudness envelope).
Based on v1.2: arches and dips, click trains, plucked envelopes.

A phoneme is (shape, a, b, tex, long):
  shape 0 line  : pitch glides from level a to level b (flat when a == b)
  shape 1 arc   : a -> b -> a  (an arch when b > a, a dip when b < a)
  shape 2 clicks: a train of short ticks with no pitch; a = 0 steady, 1 speeding up, 2 slowing down
  tex   0 smooth, 1 warble (15 Hz pitch wobble), 2 pulse (50 Hz on/off loudness)
Every tonal phoneme is plucked: quick attack, then it decays, so phoneme edges are audible.
"""
import os, re, zlib
import numpy as np
import codec, vocab

FS = 48000
LV = list(np.geomspace(1500, 4800, 4))
TEX = ["smooth", "warble", "pulse"]
SHORT, LONG = 0.075, 0.150
GAP_IN, GAP_WORD, GAP_COMMA, GAP_STOP = 0.022, 0.110, 0.280, 0.450
WARBLE_HZ, WARBLE_DEPTH, PULSE_HZ = 15.0, 0.07, 50.0
ATTACK, DECAY_TO = 0.006, float(os.environ.get("V2_DECAY", 0.55))
CLICK_RATES = [(45, 45), (22, 80), (80, 22)]  # clicks per second, start -> end
JIT = 0.12
END_GAP = 0.06
ARCS = [(a, b) for a in range(4) for b in range(4) if a != b]
NTONAL = 16 + len(ARCS) + 4  # 16 lines, 12 arcs, 4 warbled flats: the pitch contours the decoder knows
NCONT = NTONAL + 1  # all click trains are one note type; rate is flavor


def cidx(s):
    shape, a, b = s[0], s[1], s[2]
    if shape == 0:
        return 28 + a if s[3] == 1 else 4 * a + b
    if shape == 1:
        return 16 + ARCS.index((a, b))
    return NTONAL


def cspec(c):
    """-> (shape, a, b, warble)"""
    if c < 16:
        return (0, c // 4, c % 4, 0)
    if c < 28:
        return (1,) + ARCS[c - 16] + (0,)
    if c < NTONAL:
        return (0, c - 28, c - 28, 1)
    return (2, 0, 0, 0)


def track(shape, a, b, t, T, warble=0):
    u = np.clip(t / T, 0, 1)
    if shape == 1:
        u = 1 - np.abs(2 * u - 1)
    f = LV[a] * (LV[b] / LV[a]) ** u
    if warble:  # the wobble starts in phase with the note, so the decoder can follow it exactly
        f = f * (1 + WARBLE_DEPTH * np.sin(2 * np.pi * WARBLE_HZ * t))
    return f


def ends_at(s):
    return s[2] if s[0] == 0 else s[1]


# ------------------------------------------------------------------ synthesis
def pluck(n):
    """Attack-decay-release envelope: a quick onset, then the note fades like a plucked string."""
    t = np.arange(n) / FS
    T = n / FS
    e = DECAY_TO ** (t / T)
    ra = max(2, int(ATTACK * FS))
    e[:ra] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ra))
    rr = int(0.008 * FS)
    e[-rr:] *= (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, rr)))[::-1]
    return e


def click_times(pattern, T):
    r0, r1 = CLICK_RATES[pattern]
    t = np.arange(int(T * FS)) / FS
    rate = r0 * (r1 / r0) ** (t / T)
    ph = np.cumsum(rate) / FS
    idx = np.where(np.diff(np.floor(ph), prepend=-1) > 0)[0]
    return idx / FS


def _make_tick():
    """A click is a 4 ms burst of band-limited noise (1.5-7 kHz): no pitch, so it can't be mistaken
    for a whistle at one of our pitch levels. Fixed seed so every phone makes the same click."""
    L = int(0.004 * FS)
    r = np.random.default_rng(1234).standard_normal(4 * L)
    X = np.fft.rfft(r)
    f = np.fft.rfftfreq(len(r), 1 / FS)
    X[(f < 1500) | (f > 7000)] = 0
    y = np.fft.irfft(X, len(r))[:L] * np.exp(-np.arange(L) / FS / 0.0009)
    return y / np.max(np.abs(y))


TICK = _make_tick()


def click_wave(T, pattern):
    n = int(T * FS)
    x = np.zeros(n)
    L = int(0.004 * FS)
    tt = np.arange(L) / FS
    tick = TICK[:L]
    for ct in click_times(pattern, T):
        s = int(ct * FS)
        e = min(n, s + L)
        x[s:e] += tick[: e - s]
    return 0.9 * x / (np.max(np.abs(x)) + 1e-9)


def syl_wave(s, T):
    shape, a, b, tex, lg = s
    if shape == 2:
        return click_wave(T, a)
    n = int(T * FS)
    t = np.arange(n) / FS
    f = track(shape, a, b, t, T)
    if tex == 1:
        f = f * (1 + WARBLE_DEPTH * np.sin(2 * np.pi * WARBLE_HZ * t))
    ph = 2 * np.pi * np.cumsum(f) / FS
    x = np.sin(ph) + 0.25 * np.sin(2 * ph)
    if tex == 2:
        x = x * (0.12 + 0.88 * (0.5 - 0.5 * np.cos(2 * np.pi * PULSE_HZ * t)) ** 3) * 1.6
    return x * pluck(n)


def end_signature():
    p = codec.Params()
    pre = codec.synth_preamble(p)[: int(p.pre_ms / 1000 * FS)]
    h = len(pre) // 2
    return np.concatenate([pre[h:2 * h], pre[:h]])


def synth(seq, rng=None, jitter=True):
    rng = rng or np.random.default_rng()
    p = codec.Params()
    parts = [np.zeros(int(0.3 * FS)), codec.synth_preamble(p)[: int(p.pre_ms / 1000 * FS)], np.zeros(int(0.06 * FS))]
    pos = []
    for kind, v in seq:
        if kind == "syl":
            T = (LONG if v[4] else SHORT) * (1 + (rng.uniform(-JIT, JIT) if jitter else 0))
            pos.append((sum(len(q) for q in parts), int(T * FS), v))
            parts.append(syl_wave(v, T))
        else:
            parts.append(np.zeros(int(v * (1 + (rng.uniform(-0.2, 0.2) if jitter else 0)) * FS)))
    parts += [np.zeros(int(END_GAP * FS)), end_signature(), np.zeros(int(0.4 * FS))]
    x = np.concatenate(parts)
    synth.last_pos = pos
    return 0.5 * x / np.max(np.abs(x))


# ------------------------------------------------------------------ phonotactics + lexicon
def candidates(maxlen=3):
    """Rules: (1) a word opens with a smooth tonal phoneme; (2) only the last phoneme may be long;
    (3) texture and click trains only on that long last phoneme; (4) warble only on flat tones;
    (5) pitch jumps at every phoneme boundary (an arch is one phoneme; rise + jump + fall is two)."""
    out = []
    tonal = [(0, a, b) for a in range(4) for b in range(4)] + [(1, a, b) for a, b in ARCS]
    for k in range(1, maxlen + 1):
        def rec(prefix):
            i = len(prefix)
            if i == k:
                out.append(tuple(prefix))
                return
            for lg in ([0, 1] if i == k - 1 else [0]):
                opts = []
                for shape, a, b in tonal:
                    if i > 0 and a == ends_at(prefix[-1]):
                        continue
                    texs = [0]
                    if i > 0 and lg:
                        texs = [0, 2] + ([1] if shape == 0 and a == b else [])
                    opts += [(shape, a, b, tx, lg) for tx in texs]
                if i > 0 and lg:
                    opts += [(2, 0, 0, 0, 1)]  # click flavor (rate pattern) is assigned per word later
                for s in opts:
                    rec(prefix + [s])
        rec([])
    return out


TEXW = {k: float(os.environ.get("V3_TEXW", 1.0)) for k in ((0, 2), (2, 0), (1, 0), (0, 1), (1, 2), (2, 1))}  # texture counts as half a difference


def _pts(s):
    if s[0] == 0:
        return (s[1], (s[1] + s[2]) / 2, s[2])
    if s[0] == 1:
        return (s[1], s[2], s[1])
    return None


def syl_dist(s, t):
    ps, pt = _pts(s), _pts(t)
    if ps is None or pt is None:
        d = 0 if (ps is None and pt is None) else 4
    else:
        d = sum(abs(x - y) for x, y in zip(ps, pt))
    return d + TEXW.get((s[3], t[3]), 0.0) + 1.0 * (s[4] != t[4])


def word_dist(u, v):
    return 99 if len(u) != len(v) else sum(syl_dist(s, t) for s, t in zip(u, v))


def build_lexicon(dmin=2.0, maxlen=3):
    rng = np.random.default_rng(int(os.environ.get("V3_LEXSEED", 11)))  # other seeds give equally principled reshuffles
    cands = candidates(maxlen)
    tie = rng.random(len(cands))
    cands = [w for _, w in sorted(zip(tie, cands), key=lambda p: (len(p[1]), p[0]))]
    # stratify by how a word ends (smooth line / arc / warble / pulse / clicks) so every sound gets a share
    def cat(w):
        s = w[-1]
        return 4 if s[0] == 2 else (2 + (s[3] == 2) if s[3] else s[0])
    strat = []
    for k in range(1, maxlen + 1):
        groups = [[w for w in cands if len(w) == k and cat(w) == c] for c in range(5)]
        rnd = 0
        while any(groups):
            for ci, g in enumerate(groups):
                if g and (ci != 4 or rnd % 3 == 0):  # click endings get a third of the share: hardest to hear
                    strat.append(g.pop(0))
            rnd += 1
    cands = strat
    pools = {k: [w for w in cands if len(w) == k] for k in range(1, maxlen + 1)}
    used = {k: [] for k in range(1, maxlen + 1)}

    def take(k):
        while k <= maxlen:
            for j, w in enumerate(pools[k]):
                if all(word_dist(w, u) >= dmin for u in used[k]):
                    used[k].append(w)
                    pools[k] = pools[k][j + 1:]
                    return w
            k += 1
        raise RuntimeError("vocabulary space exhausted")

    lex = {}
    for tier, k in ((vocab.TIER1, 1), (vocab.DIGITS + vocab.TIER2, 2), (vocab.TIER3 + vocab.LETTERS, 3)):
        for tok in tier:
            if tok not in lex:
                lex[tok] = take(k)
    checks = [take(3) for _ in range(128)]  # 7-bit check word
    return lex, checks


LEX, CHECKS = build_lexicon()


def _flavor(word, key):
    """Give each click-ending word its own fixed click rhythm (steady / speeding up / slowing down)."""
    p = zlib.crc32(str(key).encode()) % 3
    return tuple((2, p, 0, 0, 1) if s[0] == 2 else s for s in word)


LEX = {t: _flavor(w, t) for t, w in LEX.items()}
CHECKS = [_flavor(w, i) for i, w in enumerate(CHECKS)]
TOKS = list(LEX)
TOK_ID = {t: i for i, t in enumerate(TOKS)}


def check_of(ids):
    return zlib.crc32(bytes(sum(([i >> 8, i & 255] for i in ids), []))) % len(CHECKS)


def text_to_tokens(text):
    return vocab.condense(text)


def tokens_to_seq(toks):
    seq, first = [], True
    ids = [TOK_ID[t] for t in toks if t not in (",", ".")]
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
NFFT, HOP = 512, 96
P0 = codec.Params()
_dec0 = codec.Decoder(P0, codec.build_inventory(P0))
FREQS = np.fft.rfftfreq(NFFT, 1 / FS)
BINS = np.where((FREQS >= 1200) & (FREQS <= 11040))[0]
FB = FREQS[BINS]
THETA, DIP_W, WORD_COST = float(os.environ.get("V2_TH", 0.02)), 3.0, float(os.environ.get("V2_WC", 0.7))
DIP_TH = float(os.environ.get("V2_DIPTH", 0.12))
CLICK_K = float(os.environ.get("V2_CK", 0.25))


def frames_for(T):
    return max(1, int((T * FS - NFFT) // HOP) + 1)


JF = (0.88, 0.94, 1.0, 1.06, 1.12)
NS = [frames_for(SHORT * k) for k in JF] + [frames_for(LONG * k) for k in JF]
DUR = [int(round(SHORT * k * FS / HOP)) for k in JF] + [int(round(LONG * k * FS / HOP)) for k in JF]


def gap_opts(g, step):
    return list(range(int(g * 0.8 * FS / HOP), int(np.ceil(g * 1.2 * FS / HOP)) + 1, step))


GIN, GWORD, GCOMMA, GSTOP = gap_opts(GAP_IN, 1), gap_opts(GAP_WORD, 2), gap_opts(GAP_COMMA, 4), gap_opts(GAP_STOP, 4)
DEREV_D = max(1, int(round(0.025 * FS / HOP)))
DIPWIN = int(0.06 * FS / HOP)


def norm_spec(x):
    win = np.hanning(NFFT)
    nfr = 1 + (len(x) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(nfr)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * win, axis=1))[:, BINS] ** 2
    ad, a1 = np.exp(-2 * 6.9 * (DEREV_D * HOP / FS) / 0.4), np.exp(-2 * 6.9 * (HOP / FS) / 0.4)
    late = np.zeros_like(S)
    for t in range(DEREV_D, nfr):
        late[t] = np.maximum(S[t - DEREV_D] * ad, late[t - 1] * a1)
    S = np.maximum(S - 1.5 * late, 0.05 * S)
    S = np.log1p(S / (np.median(S) + 1e-12))
    S = np.maximum(S - np.median(S, axis=0, keepdims=True), 0)
    return S / (np.percentile(S.sum(axis=1), 98) + 1e-9)


def dip_frames(S):
    from scipy.ndimage import maximum_filter1d
    a = S.sum(axis=1)
    return (a < DIP_TH * maximum_filter1d(a, 2 * DIPWIN + 1)).astype(float)


def blur_spec(S):
    sig = max(1.0, 110 / (FS / NFFT))
    k = np.arange(-int(3 * sig), int(3 * sig) + 1)
    g = np.exp(-0.5 * (k / sig) ** 2)
    Sb = np.apply_along_axis(lambda r: np.convolve(r, g, mode="same"), 1, S)
    h = np.searchsorted(FB, 2 * FB)
    ok = h < len(FB)
    Sh = Sb.copy()
    Sh[:, ok] += 0.3 * Sb[:, h[ok]]
    return Sh


def click_envelope(x, nfr):
    """Loudness in the click band (1.8-7 kHz) per 2 ms hop, compressed."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / FS)
    X[(f < 1800) | (f > 7000)] = 0
    y = np.fft.irfft(X, len(x)) ** 2
    m = len(y) // HOP
    A = y[: m * HOP].reshape(m, HOP).mean(axis=1)
    A = np.sqrt(A / (np.percentile(A, 98) + 1e-12))
    out = np.zeros(nfr + 200)
    out[: min(len(A), len(out))] = A[: len(out)]
    return out


def contour_scores(Sh, A):
    T = Sh.shape[0]
    C = np.full((NCONT, len(NS), T), -1.0)
    for c in range(NTONAL):
        shape, a, b, wb = cspec(c)
        for ni, n in enumerate(NS):
            dur = ((n - 1) * HOP + NFFT) / FS
            f = track(shape, a, b, (np.arange(n) * HOP + NFFT / 2) / FS, dur, wb)
            bi = np.clip(np.searchsorted(FB, f), 0, len(FB) - 1)
            L = T - n + 1
            if L <= 0:
                continue
            acc = np.zeros(L)
            for j in range(n):
                acc += Sh[j:j + L, bi[j]]
            C[c, ni, :L] = acc / n
    return C


# ---- texture hearing: a fast (2 ms) loudness envelope + how tonal the spectrum is
W_TEX = float(os.environ.get("V3_WT", 0.5))
KC = float(os.environ.get("V3_KC", 0.01))
CLICK_M0 = float(os.environ.get("V3_M0", 1.0))  # clicks need clear evidence: margin over the best whistle class
TEX_LONG = 7  # index of the nominal long duration in NS/DUR


def texture_features(A, Sh):
    """Per start frame t, over one long note: 50 Hz loudness modulation (pulse), fast loudness flicker
    (clicks and pulse), and tonality (one peak in the spectrum vs energy spread out = clicks)."""
    T = Sh.shape[0]
    D = DUR[TEX_LONG]
    n = NS[TEX_LONG]
    A = A[: T + D + 10]
    j = np.arange(len(A))
    w = 2 * np.pi * PULSE_HZ * HOP / FS
    cz = np.concatenate([[0], np.cumsum(A * np.exp(-1j * w * j))])
    ca = np.concatenate([[0], np.cumsum(A)])
    As = np.convolve(A, np.ones(5) / 5, mode="same")
    cf = np.concatenate([[0], np.cumsum(np.abs(A - As))])
    tt = np.arange(T)
    tot = ca[tt + D] - ca[tt] + 1e-6
    mod50 = np.abs(cz[tt + D] - cz[tt]) / tot
    fl = (cf[tt + D] - cf[tt]) / tot
    tf = Sh.max(axis=1) / (Sh.sum(axis=1) + 1e-9)
    ct = np.concatenate([[0], np.cumsum(tf)])
    te = np.minimum(tt + n, T)
    ton = (ct[te] - ct[tt]) / np.maximum(te - tt, 1)
    loud = tot / D
    return np.stack([np.log(mod50 + 1e-3), np.log(fl + 1e-3), np.log(ton + 1e-3), np.log(loud + 1e-3)], axis=1)


TEX3 = None
try:
    import json as _json
    _m = _json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex3.json")))
    TEX3 = (np.array(_m["mu"]), np.array(_m["var"]))
except Exception:
    pass


def texture_ll(F):
    """log-likelihood per class (smooth, pulse, clicks) for every start frame."""
    if TEX3 is None:
        return np.zeros((3, F.shape[0]))
    mu, var = TEX3
    sd = np.sqrt(var)
    quiet = F[:, 3] < (mu[:, 3] - 2.5 * sd[:, 3]).min()  # too quiet to be any note
    F = np.clip(F, (mu - 3 * sd).min(axis=0), (mu + 3 * sd).max(axis=0))  # silence and oddities stay in range
    LL = np.stack([-0.5 * (((F - mu[k]) ** 2) / var[k] + np.log(var[k])).sum(axis=1) for k in range(3)])
    LL = np.clip(LL - LL.max(axis=0, keepdims=True), -8, 0)  # log-odds vs the best class, capped
    LL[2, quiet] = -8
    return LL


def click_ok(A, T):
    """A click train fills its whole note: both halves of the window must be comparably loud."""
    D = DUR[TEX_LONG]
    ca = np.concatenate([[0], np.cumsum(A[: T + D + 10])])
    tt = np.arange(T)
    h = D // 2
    a1 = ca[tt + h] - ca[tt]
    a2 = ca[tt + D] - ca[tt + h]
    return np.minimum(a1, a2) / (np.maximum(a1, a2) + 1e-9) > 0.4


CLICK_OK = None


def syllable_tables(C, dips, LL=None):
    T = C.shape[2]
    sc = C.copy()
    sc[:NTONAL] -= np.median(C[:NTONAL], axis=0, keepdims=True)  # tones: fit relative to other tones
    cd = np.concatenate([[0], np.cumsum(dips)])
    for ni, n in enumerate(NS):
        L = T - n + 1
        if L > 0:
            sc[:NTONAL, ni, :L] -= DIP_W * THETA * (cd[n:n + L] - cd[:L]) / n  # clicks are allowed gaps
    R = np.stack([NS[ni] * (sc[:, ni, :] - THETA) for ni in range(len(NS))], axis=1)
    SB = np.full((NCONT, 2, T), -1e3)
    SE = np.zeros((NCONT, 2, T), int)
    for L, idx in ((0, list(range(5))), (1, list(range(5, 10)))):
        sub = R[:NTONAL][:, idx, :]
        am = sub.argmax(axis=1)
        SB[:NTONAL, L] = sub.max(axis=1)
        SE[:NTONAL, L] = np.arange(T)[None, :] + np.array([DUR[i] for i in idx])[am]
    if LL is not None:  # clicks: heard from the texture features, not from a pitch track
        SB[NTONAL, 1] = NS[TEX_LONG] * (KC * (LL[2] - np.maximum(LL[0], LL[1]) - CLICK_M0) - THETA)
        if CLICK_OK is not None:
            SB[NTONAL, 1, ~CLICK_OK[:T]] = -1e3
        SE[NTONAL, 1] = np.arange(T) + DUR[TEX_LONG]
    return SB, SE


def word_tables(SB, SE, words, LL=None):
    T = SB.shape[2]
    W = np.zeros((len(words), T))
    E = np.zeros((len(words), T), int)
    tt = np.arange(T)
    for wi, w in enumerate(words):
        cur, sc = tt.copy(), np.zeros(T)
        for j, s in enumerate(w):
            c, lg = cidx(s), s[4]
            ok = cur < T
            cc = np.minimum(cur, T - 1)
            sc += np.where(ok, SB[c, lg, cc], -1e3)
            if LL is not None and lg and s[0] != 2 and s[3] != 1:  # long whistle: smooth or pulse?
                k = 1 if s[3] == 2 else 0
                sc += np.where(ok, W_TEX * (LL[k, cc] - np.maximum(LL[0, cc], LL[1, cc])), 0)
            end = np.where(ok, SE[c, lg, cc], T + 10)
            if j + 1 < len(w):
                c2, lg2 = cidx(w[j + 1]), w[j + 1][4]
                cands = np.stack([np.minimum(end + g, T - 1) for g in GIN])
                k = SB[c2, lg2][cands].argmax(axis=0)
                cur = np.where(end + 1 < T, cands[k, tt], T + 10)
            else:
                cur = end
        W[wi], E[wi] = sc, cur
    return W, E


def search(W, E, Wc, Ec, start, end=None, slack=6):
    T = W.shape[1]
    V = np.full(T + 400, -np.inf)
    Bt, Bw, Bg = np.full(T + 400, -1), np.full(T + 400, -1), np.full(T + 400, -1)
    for d in range(-slack, slack + 1):
        if 0 <= start + d < T:
            V[start + d] = 0.0
    gaps = [(1, np.array(GWORD)), (2, np.array(GCOMMA)), (3, np.array(GSTOP))]
    fin, endgap = (-np.inf, None), END_GAP * FS / HOP
    for t in range(max(0, start - slack), T):
        if V[t] == -np.inf:
            continue
        cv, ce = V[t] + Wc[:, t], Ec[:, t]
        okc = ce < T if end is None else np.abs(ce + endgap - end) <= slack + 6
        if okc.any():
            i = int(np.argmax(np.where(okc, cv, -np.inf)))
            if cv[i] > fin[0]:
                fin = (cv[i], (t, i))
        vals, ends = V[t] + W[:, t] - WORD_COST, E[:, t]
        good = ends < T
        for gc, opts in gaps:
            for g in opts:
                u = ends + g
                m = good & (u < T)
                if not m.any():
                    continue
                idx = np.where(m)[0]
                order = idx[np.argsort(vals[idx])]
                uu = u[order]
                better = vals[order] > V[uu]
                order, uu = order[better], uu[better]
                V[uu], Bt[uu], Bw[uu], Bg[uu] = vals[order], t, order, gc
    if fin[1] is None:
        return None
    t, ci = fin[1]
    seq = []
    while Bt[t] >= 0:
        seq.append((Bt[t], Bw[t], Bg[t]))
        t = Bt[t]
    return seq[::-1], ci


def find_signature(x, tpl, lo=0):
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
        rs.append(sg.order_filter(r, np.ones(97), 96) if len(r) > 97 else r)
    n = min(len(rs[0]) - h, len(rs[1]))
    if n <= 0:
        return None, 0.0
    r = np.minimum(rs[0][:n], rs[1][h:h + n])
    i = int(np.argmax(r))
    return lo + i, float(r[i])


def decode(x):
    x = x + np.random.default_rng(0).standard_normal(len(x)) * 1e-3 * np.max(np.abs(x))
    S = norm_spec(x)
    i_s, _ = _dec0.find_preamble_coherent(x)
    start = int((i_s + P0.pre_ms / 1000 * FS + 0.06 * FS) / HOP)
    ie, es = find_signature(x, end_signature(), lo=int(i_s + 0.3 * FS))
    end = ie / HOP if ie is not None and es > 0.05 else None
    Sh = blur_spec(S)
    A = click_envelope(x, S.shape[0])
    C = contour_scores(Sh, A)
    LL = texture_ll(texture_features(A, Sh))
    global CLICK_OK
    CLICK_OK = click_ok(A, S.shape[0])
    SB, SE = syllable_tables(C, dip_frames(S), LL)
    W, E = word_tables(SB, SE, [LEX[t] for t in TOKS], LL)
    Wc, Ec = word_tables(SB, SE, CHECKS, LL)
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
    ok = ci == check_of([TOK_ID[t] for t in toks if t in TOK_ID])
    return dict(ok=bool(ok), toks=toks, text=tokens_to_text(toks), check=ci)


if __name__ == "__main__":
    from collections import Counter
    print(len(candidates()), "candidates;", len(LEX), "words", Counter(len(w) for w in LEX.values()))
    print("shapes", Counter(["line", "arc", "clicks"][s[0]] for w in LEX.values() for s in w),
          "textures", Counter(TEX[s[3]] for w in LEX.values() for s in w if s[0] != 2))
