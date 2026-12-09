"""Vocabulary + framing for the chirp language.

Syllables are hex digits 0-F (16 chirp shapes). Tokens use a prefix code:
  first syllable 0-B  -> 2-syllable token (192 codes): alphabet, digits, punctuation, top words
  first syllable C-F  -> 3-syllable token (1024 codes): the extended vocabulary
Each word always sounds the same. Reed-Solomon parity syllables are appended at the end of
each block (systematic code), so they don't change how the words themselves sound.
"""
import re
import rs16

LETTERS = list("abcdefghijklmnopqrstuvwxyz")
DIGITS = list("0123456789")
PUNCT = ["<sp>", "?", "!", ".", ","]

CORE = """
yes no ok maybe please thanks sorry hi bye help
i you we they he she it me us them my your our
here there where what when who why how which
come go meet wait stop stay leave look find see hear call text
now soon later today tonight tomorrow minute minutes hour
left right front back up down near far inside outside
stage exit entrance gate door bar food drink water bathroom
lost found ready done hungry thirsty tired cold hot fine good bad
love like want need have get give take bring know think
can cant will wont dont do is are am be not and or but
the a an to at in on of for with from by this that
friend friends mom dad kids car home phone battery
north south east west line crowd show music
hurry slow fast quiet loud
""".split()

EXTENDED = """
again also always never sometimes really very too more less much many some all any none
one two three four five six seven eight nine ten twenty thirty hundred first second last next
morning afternoon evening night week weekend monday tuesday wednesday thursday friday saturday sunday
o'clock half quarter early late time hours seconds
building room floor stairs elevator parking lot street road corner block bridge park field tent booth
table seat seats row section ticket tickets wristband merch shop store station train bus taxi uber ride
coffee beer wine pizza burger snack lunch dinner breakfast ice cream fries tacos
restroom toilet shower medic first-aid security staff info desk lostandfound
sun rain shade tree fence sign flag light lights tower fountain statue
start begin end finish open closed full empty busy free
big small long short high low new old same different other another
happy sad fun funny great awesome terrible scary safe careful dangerous
walk run sit stand dance sing eat play watch listen talk say tell ask answer
send got went came saw heard said told
buy pay cost money cash card
follow lead turn pass cross climb
behind between beside across around toward away
side middle center top bottom edge
okay sure absolutely definitely probably
hello goodbye goodnight welcome congrats
headache sick hurt injured emergency police
charge charging dead signal wifi
picture photo video
baby dog bag keys wallet jacket hat glasses
who's what's where's i'm you're we're it's that's let's
should could would might must
because if then so just only still already almost
everyone someone anyone nobody everything something nothing anything
want-to going gonna gotta
tired bored excited nervous
sorry-late on-my-way be-right-back almost-there see-you-soon
""".split()


def build_codebook():
    toks = PUNCT + LETTERS + DIGITS
    seen = set(toks)
    words = []
    for w in CORE + EXTENDED:
        if w not in seen:
            seen.add(w)
            words.append(w)
    two = toks + words[: 192 - len(toks)]
    three = words[192 - len(toks):]
    assert len(three) <= 1024
    code = {}
    for i, t in enumerate(two):
        code[t] = (i // 16, i % 16)
    for i, t in enumerate(three):
        code[t] = (12 + i // 256, (i // 16) % 16, i % 16)
    rev = {v: k for k, v in code.items()}
    return code, rev


CODE, REV = build_codebook()
WORDS = [w for w in CODE if w not in PUNCT and w not in LETTERS and w not in DIGITS]


def text_to_tokens(text):
    text = text.lower().replace("’", "'")
    toks = []
    for m in re.finditer(r"[a-z0-9'\-]+|[?!.,]", text):
        w = m.group(0)
        if w in CODE:
            toks.append(w)
        elif w.isdigit():
            toks += list(w) + ["<sp>"]
        else:
            w2 = re.sub(r"[^a-z0-9]", "", w)
            if w2 in CODE and w2 not in LETTERS:
                toks.append(w2)
            elif w2:
                toks += list(w2) + ["<sp>"]
    while toks and toks[-1] == "<sp>":
        toks.pop()
    return toks


def tokens_to_syllables(toks):
    out = []
    for t in toks:
        out += list(CODE[t])
    return out


def syllables_to_tokens(syl):
    toks, i = [], 0
    while i < len(syl):
        n = 2 if syl[i] < 12 else 3
        key = tuple(syl[i:i + n])
        toks.append(REV.get(key, "�"))
        i += n
    return toks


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
        is_char = len(t) == 1 and (t in LETTERS or t in DIGITS)
        if is_char and spelling:
            out += t
        else:
            out += (" " if out else "") + t
        spelling = is_char
    return out


# ------------------------------------------------------------------ framing
K, P = 9, 6  # per block: up to 9 data syllables + 6 parity -> corrects 3 errors or 6 erasures


MAX_ERASE = P - 2  # keep 2 parity symbols spare so a block can't be "forced" into a wrong codeword


def crc8(syl):
    c = 0
    for v in syl:
        c ^= v
        for _ in range(8):
            c = ((c << 1) ^ 0x07) & 0xFF if c & 0x80 else (c << 1) & 0xFF
    return [c >> 4, c & 15]


def frame(syl):
    syl = list(syl) + crc8(syl)  # whole-message check, catches rare RS miscorrections
    m = len(syl)
    assert m < 256
    data = [m // 16, m % 16] + list(syl)
    out = []
    for i in range(0, len(data), K):
        out += rs16.encode(data[i:i + K], P)
    return out


def frame_len(m):
    d = m + 2  # m already includes the 2 checksum syllables
    return d + P * (-(-d // K))


def _decode_block(blk, conf):
    try:
        return rs16.decode(blk, P), 0
    except ValueError:
        pass
    order = sorted(range(len(blk)), key=lambda i: conf[i])
    for ne in range(1, MAX_ERASE + 1):
        try:
            return rs16.decode(blk, P, order[:ne]), ne
        except ValueError:
            continue
    return None, None


def deframe(rx, conf):
    """rx: received syllables (may be longer than needed). Returns (syllables, info) or (None, info)."""
    # The first block's size depends on the (unknown) length, so try each size and keep
    # the one whose decoded length field is self-consistent, preferring fewest corrections.
    best = None
    for k in range(1, K + 1):
        if k + P > len(rx):
            break
        blk, ne = _decode_block(rx[:k + P], conf[:k + P])
        if blk is None:
            continue
        m = blk[0] * 16 + blk[1]
        if min(m + 2, K) != k:
            continue
        nfix = sum(1 for a, c in zip(rx[:k + P], blk) if a != c)
        if best is None or nfix < best[0]:
            best = (nfix, m)
    if best is None:
        return None, "header block uncorrectable"
    m = best[1]
    total = frame_len(m)
    if total > len(rx):
        return None, f"truncated (need {total}, have {len(rx)})"
    data, pos, fixed = [], 0, 0
    d = m + 2
    while len(data) < d:
        k = min(K, d - len(data))
        b, ne = _decode_block(rx[pos:pos + k + P], conf[pos:pos + k + P])
        if b is None:
            return None, "block uncorrectable"
        data += b[:k]
        fixed += sum(1 for a, c in zip(rx[pos:pos + k + P], b) if a != c)
        pos += k + P
    body = data[2:]
    if len(body) < 2 or crc8(body[:-2]) != body[-2:]:
        return None, "checksum mismatch"
    return body[:-2], f"corrected {fixed} syllable(s)"


if __name__ == "__main__":
    print(len(CODE), "tokens;", len(WORDS), "words;", sum(len(v) == 2 for v in CODE.values()), "short codes")
    for s in ["Meet me at the north gate in 10 minutes", "where are you?", "I'm by the Ferris wheel", "Lost my phone battery dead"]:
        t = text_to_tokens(s)
        syl = tokens_to_syllables(t)
        print(f"{s!r}: {len(t)} tokens, {len(syl)} syl -> framed {frame_len(len(syl))}; back: {tokens_to_text(syllables_to_tokens(syl))!r}")
