"""Runs inside a spawned process with one target's research/ directory first on the import path.

The target contract (every language version since v1.2 meets it):
  text_to_tokens(text) -> tokens     tokens_to_seq(tokens) -> seq     synth(seq, rng) -> audio at 48 kHz
  decode(audio) -> {"toks", "ok"}    LEX: token -> tuple of notes (shape, a, b, texture, long)
"""
import hashlib, importlib, sys
import numpy as np

T = None  # the target module
CONDS = None
PAUSES = {",", ".", "<sp>"}  # pause tokens: scored separately from words


def init(target_dir, module, conds):
    global T, CONDS
    sys.path.insert(0, target_dir)
    T = importlib.import_module(module)
    CONDS = conds
    import channel  # noqa: F401  (regression/ is on the path too; imported here so its name can't be shadowed later)


def seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def note_kind(s):
    """Category of a note, for word errors by note type: line/arc shape, warble, pulse, clicks."""
    shape, a, b, tex = s[0], s[1], s[2], s[3]
    if shape == 2:
        return "clicks"
    if tex == 1:
        return "warble"
    base = ("flat" if a == b else "rise" if b > a else "fall") if shape == 0 else ("arch" if b > a else "dip")
    return base + "+pulse" if tex == 2 else base


def lexicon():
    """What the parent needs to draw random-word messages, without importing the target itself."""
    words = [t for t in T.LEX if t not in PAUSES]
    return {t: {"notes": len(T.LEX[t]), "last": note_kind(T.LEX[t][-1])} for t in words}


def nosp(toks):
    return [t for t in toks if t != "<sp>"]


def words(toks):
    return [t for t in toks if t not in PAUSES]


def edits(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[-1]


def missed(a, b):
    """True words not matched in the best alignment (substituted or deleted)."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), int); D[:, 0] = range(n + 1); D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    i, j, out = n, m, []
    while i and j:
        if D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] != b[j - 1]:
                out.append(a[i - 1])
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            out.append(a[i - 1]); i -= 1
        else:
            j -= 1
    return out + list(a[:i])


def run_message(msg):
    """msg: {suite, group, key, text | toks}. Synthesizes once, then decodes through every condition."""
    import channel
    toks = T.text_to_tokens(msg["text"]) if "text" in msg else list(msg["toks"])
    x = np.asarray(T.synth(T.tokens_to_seq(toks), np.random.default_rng(seed(msg["suite"], msg["group"], msg["key"], "synth"))), float)
    bank = channel.Bank(seed(msg["suite"], msg["group"], msg["key"], "channel"), int(len(x) * 1.01) + 1)
    want = words(toks)
    out = dict(group=msg["group"], key=msg["key"], toks=toks, seconds=len(x) / channel.FS,
               letters=sum(1 for t in want if len(t) == 1 and t.isalpha()), trials={})
    for c in CONDS:
        y = channel.apply(x, c, bank)
        r = T.decode(y)
        got = words(r["toks"])
        exact = got == want
        out["trials"][c["name"]] = dict(
            edits=edits(want, got), exact=exact, pauses_ok=nosp(r["toks"]) == nosp(toks),
            ok=bool(r["ok"]), missed=missed(want, got) if not exact else [])
    return out
