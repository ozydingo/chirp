"""Runs inside a spawned process with one target's research/ directory first on the import path.

The target contract (every language version since v1.2 meets it):
  text_to_tokens(text) -> tokens     tokens_to_seq(tokens) -> seq     synth(seq, rng) -> audio at 48 kHz
  decode(audio) -> {"toks", "ok"}    LEX: token -> tuple of notes (shape, a, b, texture, long)
"""
import importlib, sys
import numpy as np

T = None  # the target module
CONDS = None
PAUSES = {",", "."}  # comma and stop come from pause length: scored separately from words


def init(target_dir, module, conds):
    global T, CONDS
    import channel, suite  # noqa: F401  before the target goes on the path, so a target file can't shadow them
    sys.path.insert(0, target_dir)
    T = importlib.import_module(module)
    CONDS = conds


def note_kind(s):
    """Category of a note, for word errors by note type: line/arc shape, warble, pulse, clicks."""
    shape, a, b, tex = s[0], s[1], s[2], s[3]
    if shape == 2:
        return "clicks"
    if tex == 1:
        return "warble"
    base = ("flat" if a == b else "rise" if b > a else "fall") if shape == 0 else ("arch" if b > a else "dip")
    return base + "+pulse" if tex == 2 else base


LEVELS = "ABCD"


def note_name(s):
    """A note in docs/language.md terms: contour and pitch levels, then texture and length."""
    shape, a, b, tex, long_ = s[:5]
    if shape == 2:
        return "click train"
    if shape == 1:
        name = f"{'arch' if b > a else 'dip'} {LEVELS[a]}-{LEVELS[b]}-{LEVELS[a]}"
    elif a == b:
        name = f"flat {LEVELS[a]}"
    else:
        name = f"{'rise' if b > a else 'fall'} {LEVELS[a]}-{LEVELS[b]}"
    return name + {1: " warble", 2: " pulse"}.get(tex, "") + (" long" if long_ else "")


def lexicon():
    """Each word's sounds, for the report and for drawing random-word messages, without importing the target there."""
    return {t: {"notes": len(w), "last": note_kind(w[-1]), "sound": [note_name(s) for s in w]} for t, w in T.LEX.items()}


def words(toks):
    return [t for t in toks if t not in PAUSES]


def edits(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[-1]


def errors(a, b):
    """Word errors in the best alignment of true words a and heard words b: (true, heard) for a substitution,
    (true, None) for a missed word, (None, heard) for an inserted one."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), int); D[:, 0] = range(n + 1); D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    i, j, out = n, m, []
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] != b[j - 1]:
                out.append((a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i and D[i, j] == D[i - 1, j] + 1:
            out.append((a[i - 1], None)); i -= 1
        else:
            out.append((None, b[j - 1])); j -= 1
    return out[::-1]


def run_message(msg):
    """msg: {suite, group, key, text | toks}. Synthesizes once, then decodes through every condition."""
    import channel
    from suite import seed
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
            edits=edits(want, got), exact=exact, pauses_ok=list(r["toks"]) == list(toks),
            ok=bool(r["ok"]), errors=errors(want, got) if not exact else [])
    return out
