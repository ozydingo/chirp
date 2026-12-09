import numpy as np, json, v3, noise
rng = np.random.default_rng(5)
toks = [t for t in v3.TOKS if any(s[4] for s in v3.LEX[t])]
F, Y = [], []
for it in range(160):
    ws = [toks[i] for i in rng.integers(0, len(toks), 5)]
    x = v3.synth(v3.tokens_to_seq(ws), rng)
    y = noise.channel(x, rng, rng.uniform(-5, 15), rev=bool(rng.random() < 0.3))
    y = y + np.random.default_rng(0).standard_normal(len(y)) * 1e-3 * np.max(np.abs(y))
    S = v3.norm_spec(y); Sh = v3.blur_spec(S); A = v3.click_envelope(y, S.shape[0])
    Ft = v3.texture_features(A, Sh)
    for s0, n, s in v3.synth.last_pos:
        if not s[4] or s[3] == 1:
            continue
        k = 2 if s[0] == 2 else (1 if s[3] == 2 else 0)
        t = s0 // v3.HOP
        for dt in (-2, 0, 2):
            if 0 <= t + dt < len(Ft):
                F.append(Ft[t + dt]); Y.append(k)
F, Y = np.array(F), np.array(Y)
mu = np.array([F[Y == k].mean(0) for k in range(3)]); var = np.array([F[Y == k].var(0) + 1e-3 for k in range(3)])
json.dump(dict(mu=mu.tolist(), var=var.tolist()), open("tex3.json", "w"))
v3.TEX3 = (mu, var)
P = v3.texture_ll(F).argmax(0)
cm = np.zeros((3, 3), int)
for a, b in zip(Y, P): cm[a, b] += 1
print("counts", np.bincount(Y), "acc", (P == Y).mean()); print("rows smooth/pulse/clicks:\n", cm)
print("means (log mod50, log flicker, log tonality, log loud):\n", np.round(mu, 2))
