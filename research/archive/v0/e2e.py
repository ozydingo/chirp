import numpy as np, sys, random
import lang
from codec import Params, build_inventory, synth_message, Decoder
import noise
from concurrent.futures import ProcessPoolExecutor

SENTS = ["meet me at the north gate in 10 minutes", "where are you?", "i'm by the stage on the left",
         "lost my phone battery dead", "come to the food tent", "wait here i'll find you",
         "at the bar near exit b", "ok on my way", "can you see the big tree?", "go to the car now"]

def trial(args):
    K, P, snr, seed = args
    lang.K, lang.P = K, P
    p = Params(); inv = build_inventory(p); dec = Decoder(p, inv)
    rng = np.random.default_rng(seed)
    s = SENTS[seed % len(SENTS)]
    syl = lang.tokens_to_syllables(lang.text_to_tokens(s))
    tx = lang.frame(syl)
    y = noise.channel(synth_message(tx, p, inv), rng, snr)
    rx, ps, conf = dec.decode(y, nsym=len(tx) + 15)
    raw = sum(a != b for a, b in zip(tx, rx)) / len(tx)
    out, info = lang.deframe(rx, conf)
    want = lang.tokens_to_text(lang.text_to_tokens(s))
    got = None if out is None else lang.tokens_to_text(lang.syllables_to_tokens(out))
    return raw, got == want, (got is not None and got != want)

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    for K, P in [(9, 6)]:
        row = []
        for snr in [10, 0, -5, -10, -15]:
            with ProcessPoolExecutor(2) as ex:
                r = list(ex.map(trial, [(K, P, snr, 1000 * (snr + 50) + i) for i in range(N)]))
            row.append(f"{snr:>4}dB raw {np.mean([a[0] for a in r]):.3f} ok {np.mean([a[1] for a in r]):.2f} wrong {sum(a[2] for a in r)}")
        print(f"K={K} P={P}: " + " | ".join(row), flush=True)
