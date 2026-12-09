// Chirp language codec — JS port of codec.py / rs16.py / lang.py (keep in sync).
(function (root) {
  const FS = 48000, NFFT = 1024, HOP = 192;
  const P = { fmin: 1500, fmax: 4800, levels: 4, syl: 0.09, gap: 0.03, pre: 0.26 };
  const SLOT = P.syl + P.gap;
  const HARM = 0.3;
  const LEVELS = Array.from({ length: P.levels }, (_, i) => P.fmin * Math.pow(P.fmax / P.fmin, i / (P.levels - 1)));
  // inventory: index = 4*i + j, glide from level i to level j (flat when i==j)
  const INV = [];
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) INV.push({ f0: LEVELS[i], f1: LEVELS[j], a: i, b: j });

  // ---------------------------------------------------------------- FFT
  function fft(re, im, inverse) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (inverse ? 2 : -2) * Math.PI / len;
      const wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        const h = len >> 1;
        for (let k = 0; k < h; k++) {
          const a = i + k, b = a + h;
          const xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
          re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
          const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
        }
      }
    }
    if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
  }
  const nextPow2 = (n) => { let m = 1; while (m < n) m <<= 1; return m; };

  // ---------------------------------------------------------------- synthesis
  function track(s, t, T) { return s.f0 * Math.pow(s.f1 / s.f0, t / T); }
  function synthSyl(s, T, out, off) {
    const n = Math.floor(T * FS), r = Math.floor(FS * 8 / 1000);
    let ph = 0;
    for (let k = 0; k < n; k++) {
      ph += 2 * Math.PI * track(s, k / FS, T) / FS;
      let e = 1;
      if (k < r) e = 0.5 - 0.5 * Math.cos(Math.PI * k / (r - 1));
      else if (k >= n - r) e = 0.5 - 0.5 * Math.cos(Math.PI * (n - 1 - k) / (r - 1));
      out[off + k] = (Math.sin(ph) + 0.25 * Math.sin(2 * ph)) * e;
    }
    return n;
  }
  const PRE = [{ f0: P.fmin * 0.9, f1: P.fmax * 1.05 }, { f0: P.fmax * 1.05, f1: P.fmin * 0.9 }];
  function synthPreamble() {
    const T = P.pre / 2, n = Math.floor(T * FS);
    const out = new Float64Array(2 * n + Math.floor(FS * P.gap));
    synthSyl(PRE[0], T, out, 0); synthSyl(PRE[1], T, out, n);
    return out;
  }
  function synthMessage(syms, lead = 0.3, tail = 0.3) {
    const nl = Math.floor(lead * FS), ns = Math.floor(P.syl * FS), ng = Math.floor(P.gap * FS);
    const pre = synthPreamble();
    const N = nl + pre.length + syms.length * (ns + ng) + Math.floor(tail * FS);
    const x = new Float64Array(N);
    x.set(pre, nl);
    let off = nl + pre.length;
    for (const k of syms) { synthSyl(INV[k], P.syl, x, off); off += ns + ng; }
    let mx = 0; for (let i = 0; i < N; i++) mx = Math.max(mx, Math.abs(x[i]));
    for (let i = 0; i < N; i++) x[i] *= 0.5 / mx;
    return x;
  }

  // ---------------------------------------------------------------- decoding
  const BIN_HZ = FS / NFFT;
  const B0 = Math.ceil(P.fmin * 0.8 / BIN_HZ), B1 = Math.floor(P.fmax * (HARM ? 2.3 : 1.15) / BIN_HZ);
  const NB = B1 - B0 + 1;
  const HANN = Float64Array.from({ length: NFFT }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (NFFT - 1)));

  function stftBand(x) {
    const nfr = Math.max(0, 1 + Math.floor((x.length - NFFT) / HOP));
    const S = new Float64Array(nfr * NB);
    const re = new Float64Array(NFFT), im = new Float64Array(NFFT);
    for (let f = 0; f < nfr; f++) {
      const o = f * HOP;
      for (let i = 0; i < NFFT; i++) { re[i] = x[o + i] * HANN[i]; im[i] = 0; }
      fft(re, im, false);
      for (let b = 0; b < NB; b++) { const k = B0 + b; S[f * NB + b] = re[k] * re[k] + im[k] * im[k]; }
    }
    return { S, nfr };
  }
  function median(arr) {
    const a = Float64Array.from(arr).sort();
    const n = a.length; if (!n) return 0;
    return n % 2 ? a[(n - 1) / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
  }
  function normSpec(x) {
    const { S, nfr } = stftBand(x);
    // late-reverb suppression (rt60 0.4 s, 25 ms delay)
    const rt60 = 0.4, d = Math.max(1, Math.round(25 / 1000 * FS / HOP));
    const ad = Math.exp(-2 * 6.9 * (d * HOP / FS) / rt60), a1 = Math.exp(-2 * 6.9 * (HOP / FS) / rt60);
    const late = new Float64Array(S.length);
    for (let t = d; t < nfr; t++) for (let b = 0; b < NB; b++) {
      const v = S[(t - d) * NB + b] * ad, p = late[(t - 1) * NB + b] * a1;
      late[t * NB + b] = Math.max(v, p);
    }
    for (let i = 0; i < S.length; i++) S[i] = Math.max(S[i] - 1.5 * late[i], 0.05 * S[i]);
    // global median (subsample for speed on long buffers)
    let med;
    if (S.length > 400000) { const step = Math.ceil(S.length / 200000); const s = []; for (let i = 0; i < S.length; i += step) s.push(S[i]); med = median(s); }
    else med = median(S);
    for (let i = 0; i < S.length; i++) S[i] = Math.log1p(S[i] / (med + 1e-12));
    const col = new Float64Array(nfr);
    for (let b = 0; b < NB; b++) {
      for (let t = 0; t < nfr; t++) col[t] = S[t * NB + b];
      const m = median(col);
      for (let t = 0; t < nfr; t++) S[t * NB + b] = Math.max(S[t * NB + b] - m, 0);
    }
    for (let t = 0; t < nfr; t++) {
      let s = 0; for (let b = 0; b < NB; b++) s += S[t * NB + b];
      for (let b = 0; b < NB; b++) S[t * NB + b] /= (s + 1e-9);
    }
    return { S, nfr };
  }
  // templates
  const TNFR = Math.max(1, Math.floor((P.syl * FS - NFFT) / HOP) + 1);
  const MASKS = INV.map((s) => {
    const m = new Float64Array(TNFR * NB), w = 110;
    for (let f = 0; f < TNFR; f++) {
      const ft = track(s, (f * HOP + NFFT / 2) / FS, P.syl);
      let sum = 0;
      for (let b = 0; b < NB; b++) {
        const fb = (B0 + b) * BIN_HZ;
        let v = Math.exp(-0.5 * ((fb - ft) / w) ** 2);
        if (HARM) v += HARM * Math.exp(-0.5 * ((fb - 2 * ft) / (2 * w)) ** 2);
        m[f * NB + b] = v; sum += v;
      }
      for (let b = 0; b < NB; b++) m[f * NB + b] /= sum;
    }
    return m;
  });
  function scoreSlot(S, nfr, start) {
    const sc = new Float64Array(16);
    for (let k = 0; k < 16; k++) {
      const m = MASKS[k]; let s = 0;
      for (let f = 0; f < TNFR; f++) {
        const t = start + f; if (t < 0 || t >= nfr) continue;
        const so = t * NB, mo = f * NB;
        for (let b = 0; b < NB; b++) s += S[so + b] * m[mo + b];
      }
      sc[k] = s / TNFR;
    }
    return sc;
  }
  function percentile(arr, q) {
    const step = Math.max(1, Math.floor(arr.length / 50000)); const s = [];
    for (let i = 0; i < arr.length; i += step) s.push(arr[i]);
    s.sort((a, b) => a - b);
    const pos = (s.length - 1) * q / 100, lo = Math.floor(pos), hi = Math.ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  }
  function slidingMax(r, w) {
    const n = r.length, out = new Float64Array(n), h = w >> 1, dq = [];
    let head = 0;
    for (let i = 0; i < n + h; i++) {
      if (i < n) { while (dq.length > head && r[dq[dq.length - 1]] <= r[i]) dq.pop(); dq.push(i); }
      const c = i - h;
      if (c >= 0) { while (dq[head] < c - h) head++; out[c] = r[dq[head]]; }
    }
    return out;
  }
  let PRE_TPL = null;
  function findPreamble(x) {
    if (!PRE_TPL) PRE_TPL = synthPreamble().subarray(0, Math.floor(P.pre * FS));
    const h = PRE_TPL.length >> 1, N = x.length;
    if (N < 2 * h + 10) return { i: 0, score: 0 };
    const M = nextPow2(N + h);
    const Xr = new Float64Array(M), Xi = new Float64Array(M);
    Xr.set(x); fft(Xr, Xi, false);
    const cs = new Float64Array(N + 1);
    for (let i = 0; i < N; i++) cs[i + 1] = cs[i] + x[i] * x[i];
    const rs = [];
    for (let half = 0; half < 2; half++) {
      const tpl = PRE_TPL.subarray(half * h, half * h + h);
      let nrm = 0; for (let i = 0; i < h; i++) nrm += tpl[i] * tpl[i]; nrm = Math.sqrt(nrm);
      const Tr = new Float64Array(M), Ti = new Float64Array(M);
      for (let i = 0; i < h; i++) Tr[i] = tpl[h - 1 - i] / nrm; // reversed -> convolution == correlation
      fft(Tr, Ti, false);
      const Cr = new Float64Array(M), Ci = new Float64Array(M);
      for (let k = 0; k < M; k++) {
        let g = (k === 0 || k === M / 2) ? 1 : (k < M / 2 ? 2 : 0); // analytic signal
        Cr[k] = g * (Xr[k] * Tr[k] - Xi[k] * Ti[k]);
        Ci[k] = g * (Xr[k] * Ti[k] + Xi[k] * Tr[k]);
      }
      fft(Cr, Ci, true);
      const L = N - h + 1;
      const e = new Float64Array(L);
      for (let i = 0; i < L; i++) e[i] = Math.sqrt(Math.max(cs[i + h] - cs[i], 1e-12));
      const floor = 0.3 * percentile(e, 90);
      const r = new Float64Array(L);
      for (let i = 0; i < L; i++) { const j = i + h - 1; r[i] = Math.hypot(Cr[j], Ci[j]) / Math.max(e[i], floor); }
      rs.push(slidingMax(r, 97));
    }
    const n = Math.min(rs[0].length - h, rs[1].length);
    let bi = 0, bs = -1;
    for (let i = 0; i < n; i++) { const v = Math.min(rs[0][i], rs[1][i + h]); if (v > bs) { bs = v; bi = i; } }
    return { i: bi, score: bs };
  }
  function demod(x, maxSym = 400) {
    const { S, nfr } = normSpec(x);
    const pre = findPreamble(x);
    const frPerS = FS / HOP;
    let pos = (pre.i + P.pre * FS + P.gap * FS) / HOP;
    const syms = [], conf = [], starts = [];
    while (syms.length < maxSym) {
      const base = Math.round(pos);
      if (base + TNFR > nfr) break;
      let best = null;
      for (let d = -3; d <= 3; d++) {
        const st = base + d; if (st < 0) continue;
        const sc = scoreSlot(S, nfr, st);
        let j = 0; for (let k = 1; k < 16; k++) if (sc[k] > sc[j]) j = k;
        if (!best || sc[j] > best.s) best = { s: sc[j], j, d, sc };
      }
      const srt = Array.from(best.sc).sort((a, b) => a - b);
      syms.push(best.j); conf.push(srt[15] / (srt[14] + 1e-9)); starts.push(base + best.d);
      pos += SLOT * frPerS + 0.5 * best.d;
    }
    return { syms, conf, starts, pre, S, nfr };
  }

  // ---------------------------------------------------------------- RS over GF(16)
  const EXP = new Array(30), LOG = new Array(16).fill(0);
  { let v = 1; for (let i = 0; i < 15; i++) { EXP[i] = v; LOG[v] = i; v <<= 1; if (v & 16) v ^= 0b10011; } for (let i = 15; i < 30; i++) EXP[i] = EXP[i - 15]; }
  const gmul = (a, b) => (a && b) ? EXP[LOG[a] + LOG[b]] : 0;
  const gdiv = (a, b) => a ? EXP[((LOG[a] - LOG[b]) % 15 + 15) % 15] : 0;
  const gpw = (i) => EXP[((i % 15) + 15) % 15];
  const ginv = (a) => EXP[(15 - LOG[a]) % 15];
  function pmul(p, q) { const r = new Array(p.length + q.length - 1).fill(0); p.forEach((a, i) => q.forEach((b, j) => { r[i + j] ^= gmul(a, b); })); return r; }
  function peval(p, x) { let y = p[0]; for (let i = 1; i < p.length; i++) y = gmul(y, x) ^ p[i]; return y; }
  function rsGen(nsym) { let g = [1]; for (let i = 0; i < nsym; i++) g = pmul(g, [1, gpw(i)]); return g; }
  function rsEncode(data, nsym) {
    const g = rsGen(nsym), buf = data.concat(new Array(nsym).fill(0));
    for (let i = 0; i < data.length; i++) { const c = buf[i]; if (c) for (let j = 1; j < g.length; j++) buf[i + j] ^= gmul(g[j], c); }
    return data.concat(buf.slice(data.length));
  }
  const synd = (msg, nsym) => Array.from({ length: nsym }, (_, i) => peval(msg, gpw(i)));
  const powi = (xi, i) => xi ? EXP[(LOG[xi] * i) % 15] : 0;
  function rsDecode(msgIn, nsym, erase = []) {
    const msg = msgIn.slice(), n = msg.length;
    for (const e of erase) msg[e] = 0;
    if (erase.length > nsym) return null;
    const S = synd(msg, nsym);
    if (Math.max(...S) === 0) return msg;
    let fs = S.slice();
    for (const p of erase) { const xx = gpw(n - 1 - p); for (let j = 0; j < fs.length - 1; j++) fs[j] = gmul(fs[j], xx) ^ fs[j + 1]; fs.pop(); }
    let C = [1], B = [1], L = 0, m = 1, b = 1;
    for (let k = 0; k < fs.length; k++) {
      let d = fs[k];
      for (let i = 1; i <= L; i++) if (i < C.length) d ^= gmul(C[i], fs[k - i]);
      if (d === 0) { m++; continue; }
      const coef = gdiv(d, b);
      const T = C.slice();
      while (C.length < B.length + m) C.push(0);
      B.forEach((bb, i) => { C[i + m] ^= gmul(coef, bb); });
      if (2 * L <= k) { L = k + 1 - L; B = T; b = d; m = 1; } else m++;
    }
    if (2 * L + erase.length > nsym) return null;
    let el = [1]; for (const p of erase) el = pmul(el, [1, gpw(n - 1 - p)]);
    const loc = pmul(C.slice(0, L + 1), el);
    const pos = [];
    for (let p = 0; p < n; p++) {
      const xinv = ginv(gpw(n - 1 - p)); let y = 0;
      loc.forEach((c, i) => { if (c) y ^= gmul(c, powi(xinv, i)); });
      if (y === 0) pos.push(p);
    }
    if (pos.length !== loc.length - 1) return null;
    const omega = pmul(S, loc).slice(0, nsym);
    const dloc = []; for (let i = 1; i < loc.length; i++) dloc.push(i % 2 === 1 ? loc[i] : 0);
    for (const p of pos) {
      const X = gpw(n - 1 - p), xi = ginv(X);
      let num = 0, den = 0;
      omega.forEach((c, i) => { if (c) num ^= gmul(c, powi(xi, i)); });
      dloc.forEach((c, i) => { if (c) den ^= gmul(c, powi(xi, i)); });
      if (!den) return null;
      msg[p] ^= gmul(X, gdiv(num, den));
    }
    if (Math.max(...synd(msg, nsym)) !== 0) return null;
    return msg;
  }

  // ---------------------------------------------------------------- language + framing
  const K = 9, NP = 6;
  let CODE = null, REV = null;
  function setCodebook(code) {
    CODE = code; REV = {};
    for (const [w, s] of Object.entries(code)) REV[s.join(",")] = w;
  }
  const LETTERS = "abcdefghijklmnopqrstuvwxyz", DIGITS = "0123456789";
  function textToTokens(text) {
    text = text.toLowerCase().replace(/’/g, "'");
    const toks = [];
    const re = /[a-z0-9'\-]+|[?!.,]/g; let m;
    while ((m = re.exec(text))) {
      const w = m[0];
      if (w in CODE) toks.push(w);
      else if (/^[0-9]+$/.test(w)) { toks.push(...w.split(""), "<sp>"); }
      else {
        const w2 = w.replace(/[^a-z0-9]/g, "");
        if (w2 in CODE && !LETTERS.includes(w2)) toks.push(w2);
        else if (w2) toks.push(...w2.split(""), "<sp>");
      }
    }
    while (toks.length && toks[toks.length - 1] === "<sp>") toks.pop();
    return toks;
  }
  const tokensToSyl = (toks) => toks.flatMap((t) => CODE[t]);
  function sylToTokens(syl) {
    const out = []; let i = 0;
    while (i < syl.length) { const n = syl[i] < 12 ? 2 : 3; out.push(REV[syl.slice(i, i + n).join(",")] || "?"); i += n; }
    return out;
  }
  function tokensToText(toks) {
    let out = "", spelling = false;
    for (const t of toks) {
      if (t === "<sp>") { spelling = false; continue; }
      if ("?!.,".includes(t) && t.length === 1) { out += t; spelling = false; continue; }
      const isChar = t.length === 1 && (LETTERS.includes(t) || DIGITS.includes(t));
      if (isChar && spelling) out += t; else out += (out ? " " : "") + t;
      spelling = isChar;
    }
    return out;
  }
  const MAX_ERASE = NP - 2;
  function crc8(syl) {
    let c = 0;
    for (const v of syl) { c ^= v; for (let i = 0; i < 8; i++) c = (c & 0x80) ? ((c << 1) ^ 0x07) & 0xff : (c << 1) & 0xff; }
    return [c >> 4, c & 15];
  }
  function frame(sylIn) {
    const syl = sylIn.concat(crc8(sylIn));
    const m = syl.length; if (m > 255) throw new Error("message too long");
    const data = [m >> 4, m & 15].concat(syl); let out = [];
    for (let i = 0; i < data.length; i += K) out = out.concat(rsEncode(data.slice(i, i + K), NP));
    return out;
  }
  const frameLen = (m) => { const d = m + 2; return d + NP * Math.ceil(d / K); };
  function decodeBlock(blk, conf) {
    let r = rsDecode(blk, NP); if (r) return r;
    const order = blk.map((_, i) => i).sort((a, b) => conf[a] - conf[b]);
    for (let ne = 1; ne <= MAX_ERASE; ne++) { r = rsDecode(blk, NP, order.slice(0, ne)); if (r) return r; }
    return null;
  }
  function deframe(rx, conf) {
    let best = null;
    for (let k = 1; k <= K; k++) {
      if (k + NP > rx.length) break;
      const blk = decodeBlock(rx.slice(0, k + NP), conf.slice(0, k + NP)); if (!blk) continue;
      const m = blk[0] * 16 + blk[1]; if (Math.min(m + 2, K) !== k) continue;
      const nfix = blk.reduce((a, v, i) => a + (v !== rx[i]), 0);
      if (!best || nfix < best.nfix) best = { nfix, m };
    }
    if (!best) return { ok: false, info: "header unreadable" };
    const m = best.m, total = frameLen(m);
    if (total > rx.length) return { ok: false, info: "message cut off" };
    let data = [], pos = 0, fixed = 0; const d = m + 2;
    while (data.length < d) {
      const k = Math.min(K, d - data.length);
      const seg = rx.slice(pos, pos + k + NP);
      const b = decodeBlock(seg, conf.slice(pos, pos + k + NP));
      if (!b) return { ok: false, info: "too many errors" };
      fixed += b.reduce((a, v, i) => a + (v !== seg[i]), 0);
      data = data.concat(b.slice(0, k)); pos += k + NP;
    }
    const body = data.slice(2);
    if (body.length < 2 || crc8(body.slice(0, -2)).join() !== body.slice(-2).join()) return { ok: false, info: "checksum mismatch" };
    return { ok: true, syl: body.slice(0, -2), fixed, total };
  }

  // high-level
  function encodeText(text) {
    const toks = textToTokens(text), syl = tokensToSyl(toks), tx = frame(syl);
    return { toks, syl, tx, audio: synthMessage(tx) };
  }
  function decodeAudio(x) {
    const dm = demod(x);
    const r = deframe(dm.syms, dm.conf);
    const res = { demod: dm, ...r };
    if (r.ok) { res.toks = sylToTokens(r.syl); res.text = tokensToText(res.toks); }
    return res;
  }

  root.Chirp = { FS, NFFT, HOP, P, SLOT, INV, LEVELS, fft, synthMessage, synthPreamble, synthSyl, demod, frame, deframe, rsEncode, rsDecode,
    setCodebook, textToTokens, tokensToSyl, sylToTokens, tokensToText, encodeText, decodeAudio, frameLen, findPreamble, B0, NB, BIN_HZ };
})(typeof window !== "undefined" ? window : globalThis);
