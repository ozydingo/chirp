import numpy as np, json, sys
import v1, noise
rng = np.random.default_rng(1)
toks_all = [t for t in v1.TOKS if t not in ("<sp>",)]
def rand_msg():
    return [toks_all[i] for i in rng.integers(0, len(toks_all), rng.integers(3, 9))]
F, Y, TRUE_SC, BG = [], [], [], []
for it in range(120):
    toks = rand_msg(); seq = v1.tokens_to_seq(toks); x = v1.synth(seq, rng)
    y = noise.channel(x, rng, rng.uniform(-5, 15), rev=bool(rng.random() < 0.5), ppm=0)
    for s0, n, (a, b, tex, lg) in v1.synth.last_pos:
        nfr = v1.frames_for(n / v1.FS)
        ni = int(np.argmin([abs(m - nfr) for m in v1.NS]))
        F.append(v1.texture_features(y, s0 // v1.HOP, ni, 4 * a + b)); Y.append(tex)
F, Y = np.array(F), np.array(Y)
mu = np.array([F[Y == c].mean(0) for c in range(3)]); var = np.array([F[Y == c].var(0) for c in range(3)]).mean(0)
v1.TEX_MODEL = (mu, var)
pred = np.array([np.argmax(v1.texture_loglik(f)) for f in F])
print("train texture acc", (pred == Y).mean(), "counts", np.bincount(Y))
json.dump(dict(mu=mu.tolist(), var=var.tolist(), theta=v1.THETA), open("tex_model.json", "w"))
