import sys, time, json
import numpy as np
from codec import Params, build_inventory, synth_message, Decoder
import noise


def run(p: Params, snrs=(10, 0, -5, -10, -15), trials=6, nsym=30, seed=0, **chan):
    inv = build_inventory(p)
    dec = Decoder(p, inv)
    rng = np.random.default_rng(seed)
    res = {}
    conf = np.zeros((len(inv), len(inv)), int)
    for snr in snrs:
        errs = tot = sync_fail = 0
        for t in range(trials):
            sym = list(rng.integers(0, len(inv), nsym))
            x = synth_message(sym, p, inv)
            y = noise.channel(x, rng, snr, **chan)
            out, ps, c = dec.decode(y, nsym=nsym)
            if len(out) < nsym:
                sync_fail += 1; errs += nsym; tot += nsym; continue
            for a, b in zip(sym, out):
                conf[a, b] += 1
            e = sum(a != b for a, b in zip(sym, out))
            if e > nsym * 0.5:
                sync_fail += 1
            errs += e; tot += nsym
        res[snr] = (errs / tot, sync_fail)
    return res, conf, inv


if __name__ == "__main__":
    p = Params()
    t = time.time()
    res, conf, inv = run(p)
    print(len(inv), "syllables", {k: (round(v[0], 3), v[1]) for k, v in res.items()}, f"{time.time()-t:.1f}s")
