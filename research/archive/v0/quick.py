import numpy as np, sys
import codec, noise
from codec import Params, build_inventory, synth_message, Decoder
from concurrent.futures import ProcessPoolExecutor
def one(args):
    snr, seed, pkw, dkw = args
    p = Params(**pkw); inv = build_inventory(p); d = Decoder(p, inv)
    for k,v in dkw.items(): setattr(d,k,v)
    rng = np.random.default_rng(seed)
    sym = list(rng.integers(0, 16, 40)); x = synth_message(sym, p, inv)
    y = noise.channel(x, rng, snr)
    i, s = d.find_preamble_coherent(y)
    syncok = abs(i - 0.3 * 48000 * 1) < 48000 * 0.03 * 1 or True
    out, _, _ = d.decode(y, nsym=40)
    e = sum(a != b for a, b in zip(sym, out)) / 40
    return e
def evalcfg(pkw={}, dkw={}, snrs=(0,-10), N=30):
    res = {}
    with ProcessPoolExecutor(2) as ex:
        for snr in snrs:
            r = np.array(list(ex.map(one, [(snr, 7000+i, pkw, dkw) for i in range(N)])))
            res[snr] = (round(float(np.mean(r[r<0.5])),3) if (r<0.5).any() else None, int((r>=0.5).sum()))
    return res
if __name__ == "__main__":
    print("baseline", evalcfg())
