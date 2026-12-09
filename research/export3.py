import json, os, numpy as np, v3 as v2, vocab, noise, eval3 as eval1
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'web', 'data')
VEC = os.path.join(HERE, '..', 'tests', 'vectors')
os.makedirs(VEC, exist_ok=True)
d = dict(
  LV=v2.LV, SHORT=v2.SHORT, LONG=v2.LONG, GAP_IN=v2.GAP_IN, GAP_WORD=v2.GAP_WORD, GAP_COMMA=v2.GAP_COMMA, GAP_STOP=v2.GAP_STOP,
  WARBLE_HZ=v2.WARBLE_HZ, WARBLE_DEPTH=v2.WARBLE_DEPTH, PULSE_HZ=v2.PULSE_HZ, ATTACK=v2.ATTACK, DECAY_TO=v2.DECAY_TO, CLICK_RATES=v2.CLICK_RATES,
  JIT=v2.JIT, END_GAP=v2.END_GAP, ARCS=v2.ARCS, NTONAL=v2.NTONAL, DIP_TH=v2.DIP_TH,
  NFFT=v2.NFFT, HOP=v2.HOP, BINS=[int(b) for b in v2.BINS], NS=[int(n) for n in v2.NS], DUR=[int(n) for n in v2.DUR],
  GIN=v2.GIN, GWORD=v2.GWORD, GCOMMA=v2.GCOMMA, GSTOP=v2.GSTOP, DEREV_D=v2.DEREV_D, DIP_W=v2.DIP_W, THETA=v2.THETA, WORD_COST=v2.WORD_COST, DIPWIN=v2.DIPWIN,
  TOKS=v2.TOKS, LEX={t:[list(map(int,s)) for s in w] for t,w in v2.LEX.items()}, CHECKS=[[list(map(int,s)) for s in w] for w in v2.CHECKS],
  SYN=vocab.SYN, CONTRACTIONS=vocab.CONTRACTIONS, IRREGULAR=vocab.IRREGULAR, DROP=sorted(vocab.DROP), PHRASES=vocab.PHRASES,
  ALL=sorted(vocab.ALL_WORDS), TIER4=vocab.TIER4_PREVIEW, TICK=v2.TICK.tolist(), TEX3=dict(mu=v2.TEX3[0].tolist(), var=v2.TEX3[1].tolist()), KC=v2.KC, CLICK_M0=v2.CLICK_M0, W_TEX=v2.W_TEX, TEX_LONG=v2.TEX_LONG,
)
json.dump(d, open(os.path.join(DATA, 'v3data.json'),'w'), separators=(',',':'))
out=[]
for i,s in enumerate(eval1.SENTS[:6] + ["wait here, i'll find you", "turn around, see the light"]):
    toks=v2.text_to_tokens(s); seq=v2.tokens_to_seq(toks)
    for snr in [None, 5]:
        rng=np.random.default_rng(900+i)
        x=v2.synth(seq,rng); y=x if snr is None else noise.channel(x,rng,snr,rev=False)
        r=v2.decode(y); fn=f"v3vec_{i}_{snr}.f32"; np.asarray(y,np.float32).tofile(os.path.join(VEC, fn))
        out.append(dict(text=s,toks=toks,check=v2.check_of([v2.TOK_ID[t] for t in toks if t in v2.TOK_ID]),file=fn,py_toks=r['toks'],py_ok=r['ok']))
    np.asarray(v2.syl_wave((2,1,0,0,1),0.15),np.float32).tofile(os.path.join(VEC, 'v3_click.f32'))
    np.asarray(v2.syl_wave((0,2,2,1,1),0.15),np.float32).tofile(os.path.join(VEC, 'v3_warb.f32'))
json.dump(out,open(os.path.join(VEC, 'v3vectors.json'),'w'))
print(len(json.dumps(d))//1024,'KB', sum(o['py_ok'] for o in out),'/',len(out))
