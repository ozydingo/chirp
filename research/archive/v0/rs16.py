"""Reed-Solomon over GF(16) (primitive poly x^4+x+1), systematic, with errors+erasures decoding.
Each syllable is one GF(16) symbol, so a block is at most 15 syllables."""

PRIM = 0b10011
EXP = [0] * 30
LOG = [0] * 16
x = 1
for i in range(15):
    EXP[i] = x
    LOG[x] = i
    x <<= 1
    if x & 0x10:
        x ^= PRIM
for i in range(15, 30):
    EXP[i] = EXP[i - 15]


def mul(a, b):
    return 0 if a == 0 or b == 0 else EXP[LOG[a] + LOG[b]]


def div(a, b):
    if b == 0:
        raise ZeroDivisionError
    return 0 if a == 0 else EXP[(LOG[a] - LOG[b]) % 15]


def pw(i):
    return EXP[i % 15]


def inv(a):
    return EXP[(15 - LOG[a]) % 15]


def poly_mul(p, q):
    r = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            r[i + j] ^= mul(a, b)
    return r


def poly_eval(p, x):  # p[0] is highest degree
    y = p[0]
    for c in p[1:]:
        y = mul(y, x) ^ c
    return y


def generator(nsym):
    g = [1]
    for i in range(nsym):
        g = poly_mul(g, [1, pw(i)])
    return g


def encode(data, nsym):
    assert len(data) + nsym <= 15
    g = generator(nsym)
    buf = list(data) + [0] * nsym
    for i in range(len(data)):
        c = buf[i]
        if c:
            for j in range(1, len(g)):
                buf[i + j] ^= mul(g[j], c)
    return list(data) + buf[len(data):]


def syndromes(msg, nsym):
    return [poly_eval(msg, pw(i)) for i in range(nsym)]


def decode(msg, nsym, erase_pos=()):
    """Returns corrected codeword or raises ValueError. msg[0] is highest-degree coef."""
    msg = list(msg)
    n = len(msg)
    erase_pos = list(erase_pos)
    for e in erase_pos:
        msg[e] = 0
    if len(erase_pos) > nsym:
        raise ValueError("too many erasures")
    synd = syndromes(msg, nsym)
    if max(synd) == 0:
        return msg
    # Forney syndromes
    fsynd = list(synd)
    for p in erase_pos:
        xx = pw(n - 1 - p)
        for j in range(len(fsynd) - 1):
            fsynd[j] = mul(fsynd[j], xx) ^ fsynd[j + 1]
        fsynd.pop()
    # Berlekamp-Massey on Forney syndromes (lists little-endian: index = degree)
    C, B = [1], [1]
    L, m, b = 0, 1, 1
    for k in range(len(fsynd)):
        d = fsynd[k]
        for i in range(1, L + 1):
            if i < len(C):
                d ^= mul(C[i], fsynd[k - i])
        if d == 0:
            m += 1
        elif 2 * L <= k:
            T = list(C)
            coef = div(d, b)
            C = C + [0] * max(0, len(B) + m - len(C))
            for i, bb in enumerate(B):
                C[i + m] ^= mul(coef, bb)
            L, B, b, m = k + 1 - L, T, d, 1
        else:
            coef = div(d, b)
            C = C + [0] * max(0, len(B) + m - len(C))
            for i, bb in enumerate(B):
                C[i + m] ^= mul(coef, bb)
            m += 1
    if 2 * L + len(erase_pos) > nsym:
        raise ValueError("too many errors")
    # combine error and erasure locators (little-endian)
    eloc_le = [1]
    for p in erase_pos:
        eloc_le = poly_mul(eloc_le, [1, pw(n - 1 - p)])
    loc = poly_mul(C[: L + 1], eloc_le)
    # Chien search: roots X^-1 where X = alpha^(n-1-pos)
    pos = []
    for p in range(n):
        xinv = inv(pw(n - 1 - p))
        y = 0
        for i, c in enumerate(loc):
            y ^= mul(c, EXP[(LOG[xinv] * i) % 15] if xinv else 0) if c else 0
        if y == 0:
            pos.append(p)
    if len(pos) != len(loc) - 1:
        raise ValueError("locator roots mismatch")
    # Forney: error evaluator Omega = S(x)*Lambda(x) mod x^nsym (little-endian S)
    omega = poly_mul(synd, loc)[:nsym]
    # formal derivative of loc
    dloc = [loc[i] if i % 2 == 1 else 0 for i in range(1, len(loc))]
    for p in pos:
        X = pw(n - 1 - p)
        xi = inv(X)
        num = 0
        for i, c in enumerate(omega):
            num ^= mul(c, EXP[(LOG[xi] * i) % 15]) if c else 0
        den = 0
        for i, c in enumerate(dloc):
            den ^= mul(c, EXP[(LOG[xi] * i) % 15]) if c else 0
        if den == 0:
            raise ValueError("forney den 0")
        # with generator roots alpha^0..alpha^(nsym-1): e = X^(1-c0) * Omega/Lambda' with c0=0 -> X * ...
        msg[p] ^= mul(X, div(num, den))
    if max(syndromes(msg, nsym)) != 0:
        raise ValueError("uncorrectable")
    return msg


if __name__ == "__main__":
    import random
    random.seed(1)
    ok = tot = 0
    for trial in range(3000):
        nsym = random.choice([4, 6])
        k = random.randint(1, 15 - nsym)
        data = [random.randrange(16) for _ in range(k)]
        cw = encode(data, nsym)
        assert max(syndromes(cw, nsym)) == 0
        n = len(cw)
        ne = random.randint(0, nsym // 2)
        nerase = random.randint(0, nsym - 2 * ne)
        positions = random.sample(range(n), min(n, ne + nerase))
        er = positions[:nerase]
        bad = list(cw)
        for p in positions:
            bad[p] ^= random.randrange(1, 16)
        tot += 1
        try:
            out = decode(bad, nsym, er)
            ok += out == cw
        except ValueError as e:
            pass
    print(f"RS self-test: {ok}/{tot} correctable patterns fixed")
