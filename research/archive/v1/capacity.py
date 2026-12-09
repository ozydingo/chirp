import numpy as np, itertools
import importlib, sys
src=open('v1.py').read()
# load only the helpers without building the lexicon
ns={}
exec(src.split("LEX, CHECKS = build_lexicon()")[0].replace("import codec, lang","import codec, lang"), ns)
cands4=[]
def cands(maxlen):
    ns_c=ns['candidates']; return ns_c(maxlen)
allc=cands(4)
rng=np.random.default_rng(7)
for k in (1,2,3,4):
    pool=[w for w in allc if len(w)==k]; rng.shuffle(pool)
    pool.sort(key=lambda w: ns['word_dur'](w))
    chosen=[]
    for w in pool:
        if all(ns['word_dist'](w,u)>=2.0 for u in chosen): chosen.append(w)
    print(k, "syllables: candidates", len(pool), "-> usable at min distance 2:", len(chosen), f"(~{np.mean([ns['word_dur'](w) for w in chosen])*1000:.0f} ms)")
