import numpy as np, sys
import v3 as v1, noise
from concurrent.futures import ProcessPoolExecutor
SENTS = ["meet me at the north gate in 10 minutes", "where are you?", "i'm by the stage, on the left",
         "lost my phone. battery dead", "come to the food tent", "wait here, i'll find you",
         "at the bar near exit b", "ok on my way", "can you see the big tree?", "go to the car now",
         "hurry, the show is starting!", "i see you. turn around"]
def ed(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[-1]
def trial(args):
    snr, rev, seed, theta = args
    if theta is not None: v1.THETA, v1.DIP_W, v1.WEAK = theta
    rng = np.random.default_rng(seed)
    s = SENTS[seed % len(SENTS)]
    toks = v1.text_to_tokens(s); x = v1.synth(v1.tokens_to_seq(toks), rng)
    y = x if snr is None else noise.channel(x, rng, snr, rev=rev)
    r = v1.decode(y)
    want = v1.tokens_to_text(toks)
    wt = [t for t in toks]; gt = r["toks"]
    return ed(wt, gt) / len(wt), r["text"] == want, r["ok"], r["ok"] and r["text"] != want
def run(conds, N=24, theta=None):
    out = []
    with ProcessPoolExecutor(2) as ex:
        for snr, rev in conds:
            res = list(ex.map(trial, [(snr, rev, 500 + i, theta) for i in range(N)]))
            a = np.array(res, dtype=float)
            out.append(f"snr={snr} echo={rev}: WER {a[:,0].mean():.3f} exact {a[:,1].mean():.2f} check-ok {a[:,2].mean():.2f} false-ok {int(a[:,3].sum())}")
    return out
if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] == "theta":
        for th in [tuple(float(q) for q in v.split(':')) for v in sys.argv[2:]]:
            print(th, run([(None, False), (5, False), (0, False)], N=16, theta=th))
    else:
        conds = [(None, False), (10, False), (0, False), (-5, False), (-10, False), (10, True), (0, True)]
        if len(sys.argv) > 2: conds = [(None, False), (0, False), (10, True)]
        for l in run(conds, N=int(sys.argv[1]) if sys.argv[1:] else 24): print(l, flush=True)
