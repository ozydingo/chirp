import numpy as np, sys
from codec import Params
from evaluate import run
variants = {
 "L4 warble": Params(levels=4, warble=True),
 "L4 plain": Params(levels=4, warble=False),
 "L5 plain": Params(levels=5, warble=False),
 "L4 arcs": Params(levels=4, warble=False, arcs=True),
 "L5 plain 120ms": Params(levels=5, warble=False, syl_ms=120),
}
for name,p in variants.items():
    res, conf, inv = run(p, snrs=(10,0,-5,-10), trials=5)
    off = conf.copy(); np.fill_diagonal(off,0)
    top = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:3], off.shape))[0]
    print(f"{name:16s} n={len(inv):2d}", {k: round(v[0],3) for k,v in res.items()}, [(inv[a].name,inv[b].name,off[a,b]) for a,b in top])
