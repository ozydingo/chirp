// Chirp language v1.3 — JS port of v3.py / vocab.py (arcs, click trains, plucked envelopes, free timing).
// Needs chirp.js (v0) loaded first for fft + preamble helpers, and Chirp1.init(DATA) with v1data.json.
(function (root) {
  const C0 = root.Chirp;
  const FS = 48000;
  let D = null, BINS, FB, NB, TOKS, TOK_ID, LEX, CHECKS, ALL;

  let ARCS, NTONAL, NCONT;
  const cidx = (s) => s[0] === 0 ? (s[3] === 1 ? 28 + s[1] : 4 * s[1] + s[2]) : s[0] === 1 ? 16 + ARCS.findIndex((p) => p[0] === s[1] && p[1] === s[2]) : NTONAL;
  const cspec = (c) => c < 16 ? [0, c >> 2, c & 3, 0] : c < 28 ? [1, ARCS[c - 16][0], ARCS[c - 16][1], 0] : c < NTONAL ? [0, c - 28, c - 28, 1] : [2, 0, 0, 0];
  function track(shape, a, b, t, T, wb) {
    let u = Math.min(1, Math.max(0, t / T)); if (shape === 1) u = 1 - Math.abs(2 * u - 1);
    let f = D.LV[a] * Math.pow(D.LV[b] / D.LV[a], u);
    if (wb) f *= 1 + D.WARBLE_DEPTH * Math.sin(2 * Math.PI * D.WARBLE_HZ * t);
    return f;
  }
  function clickTimes(p, T) {
    const [r0, r1] = D.CLICK_RATES[p], n = Math.floor(T * FS), out = []; let ph = 0, prev = -1;
    for (let k = 0; k < n; k++) { ph += r0 * Math.pow(r1 / r0, (k / FS) / T) / FS; const fl = Math.floor(ph); if (fl > prev) { out.push(k / FS); prev = fl; } }
    return out;
  }
  function init(data) {
    D = data; BINS = D.BINS; NB = BINS.length; FB = BINS.map((k) => k * FS / D.NFFT);
    TOKS = D.TOKS; TOK_ID = {}; TOKS.forEach((t, i) => (TOK_ID[t] = i)); LEX = D.LEX; CHECKS = D.CHECKS;
    ALL = new Set(D.ALL); ARCS = D.ARCS; NTONAL = D.NTONAL; NCONT = NTONAL + 1;
  }

  // ---------------------------------------------------------------- condensing English
  function lemma(w) {
    if (w.length === 1 && w in D.SYN) return D.SYN[w];
    if (ALL.has(w)) return w;
    if (w in D.IRREGULAR) return D.IRREGULAR[w];
    if (w in D.SYN) return D.SYN[w];
    for (const [suf, add] of [["ing", ""], ["ing", "e"], ["ed", ""], ["ed", "e"], ["es", ""], ["s", ""], ["ly", ""]]) {
      if (w.endsWith(suf) && w.length > suf.length + 2) {
        const stem = w.slice(0, -suf.length) + add;
        if (ALL.has(stem)) return stem;
        if (stem.length > 2 && stem[stem.length - 1] === stem[stem.length - 2] && ALL.has(stem.slice(0, -1))) return stem.slice(0, -1);
        if (stem in D.SYN) return D.SYN[stem];
      }
    }
    return null;
  }
  const reEsc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  function condense(text) {
    let t = " " + text.toLowerCase().replace(/’/g, "'") + " ";
    for (const [a, b] of D.PHRASES) t = t.replace(new RegExp("(^|[^a-z'])" + reEsc(a) + "(?![a-z'])", "g"), "$1" + b);
    const toks = [], DROP = new Set(D.DROP);
    const re = /[a-z0-9'\-]+|[?!.,]/g; let m;
    while ((m = re.exec(t))) {
      const w = m[0];
      if (",.?!".includes(w) && w.length === 1) { toks.push(w); continue; }
      if (w in D.CONTRACTIONS) { toks.push(...D.CONTRACTIONS[w].split(" ")); continue; }
      if (DROP.has(w)) continue;
      if (/^[0-9]+$/.test(w)) { toks.push(...w.split(""), "<sp>"); continue; }
      let lw = lemma(w) || lemma(w.replace(/'/g, ""));
      if (lw && !ALL.has(lw)) lw = null;
      if (lw && (lw.length > 1 || !/[a-z]/.test(lw))) toks.push(lw);
      else { const w2 = w.replace(/[^a-z0-9]/g, ""); if (w2) toks.push(...w2.split(""), "<sp>"); }
    }
    const out = [];
    toks.forEach((tk, i) => {
      const nxt = toks[i + 1];
      if (tk === "<sp>" && (nxt === undefined || !(nxt.length === 1 && /[a-z0-9]/.test(nxt)))) return;
      if (out.length && tk === out[out.length - 1] && ["me", "you", "we", "no"].includes(tk)) return;
      if (",.".includes(tk) && tk.length === 1 && (!out.length || ",.".includes(out[out.length - 1]))) return;
      out.push(tk);
    });
    while (out.length && (out[out.length - 1] === "," || out[out.length - 1] === ".")) out.pop();
    return out;
  }
  function tokensToText(toks) {
    let out = "", spelling = false;
    for (const t of toks) {
      if (t === "<sp>") { spelling = false; continue; }
      if (t.length === 1 && "?!.,".includes(t)) { out += t; spelling = false; continue; }
      const ch = t.length === 1 && /[a-z0-9]/.test(t);
      out += (ch && spelling) ? t : (out ? " " : "") + t;
      spelling = ch;
    }
    return out;
  }

  // ---------------------------------------------------------------- checksum (zlib crc32)
  const CRC = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
  function checkOf(ids) {
    let c = 0xffffffff;
    for (const i of ids) for (const b of [i >> 8, i & 255]) c = CRC[(c ^ b) & 255] ^ (c >>> 8);
    return ((c ^ 0xffffffff) >>> 0) % CHECKS.length;
  }

  // ---------------------------------------------------------------- synthesis
  function pluck(n) {
    const e = new Float64Array(n), T = n / FS, ra = Math.max(2, Math.floor(D.ATTACK * FS)), rr = Math.floor(0.008 * FS);
    for (let k = 0; k < n; k++) {
      let v = Math.pow(D.DECAY_TO, (k / FS) / T);
      if (k < ra) v *= 0.5 - 0.5 * Math.cos(Math.PI * k / (ra - 1));
      if (k >= n - rr) v *= 0.5 - 0.5 * Math.cos(Math.PI * (n - 1 - k) / (rr - 1));
      e[k] = v;
    }
    return e;
  }
  function clickWave(T, p) {
    const n = Math.floor(T * FS), x = new Float64Array(n), L = Math.floor(0.004 * FS), tick = D.TICK;
    for (const ct of clickTimes(p, T)) { const s0 = Math.floor(ct * FS); for (let i = 0; i < L && s0 + i < n; i++) x[s0 + i] += tick[i]; }
    let mx = 1e-9; for (const v of x) mx = Math.max(mx, Math.abs(v));
    for (let i = 0; i < n; i++) x[i] *= 0.9 / mx;
    return x;
  }
  function sylWave(s, T) {
    const [shape, a, b, tex] = s;
    if (shape === 2) return clickWave(T, a);
    const n = Math.floor(T * FS), x = new Float64Array(n), env = pluck(n);
    let ph = 0;
    for (let k = 0; k < n; k++) {
      const t = k / FS;
      ph += 2 * Math.PI * track(shape, a, b, t, T, tex === 1) / FS;
      let v = Math.sin(ph) + 0.25 * Math.sin(2 * ph);
      if (tex === 2) v *= (0.12 + 0.88 * Math.pow(0.5 - 0.5 * Math.cos(2 * Math.PI * D.PULSE_HZ * t), 3)) * 1.6;
      x[k] = v * env[k];
    }
    return x;
  }
  function tokensToSeq(toks) {
    const seq = [], words = toks.filter((t) => t !== "," && t !== ".");
    const ids = words.map((t) => TOK_ID[t]);
    let first = true;
    for (const t of toks.concat(["<check>"])) {
      if (t === "," || t === ".") { seq.push({ gap: t === "," ? D.GAP_COMMA : D.GAP_STOP }); first = true; continue; }
      if (!first && seq.length && seq[seq.length - 1].syl) seq.push({ gap: D.GAP_WORD });
      const w = t === "<check>" ? CHECKS[checkOf(ids)] : LEX[t];
      w.forEach((s, i) => { if (i) seq.push({ gap: D.GAP_IN }); seq.push({ syl: s, tok: t, first: i === 0 }); });
      first = false;
    }
    return seq;
  }
  function preTpl() { return C0.synthPreamble().subarray(0, Math.floor(0.26 * FS)); }
  function endSig() { const p = preTpl(), h = p.length >> 1, o = new Float64Array(2 * h); o.set(p.subarray(h, 2 * h)); o.set(p.subarray(0, h), h); return o; }
  function synth(seq, jitter = true) {
    const parts = [new Float64Array(Math.floor(0.3 * FS)), preTpl(), new Float64Array(Math.floor(0.06 * FS))];
    const marks = []; let pos = parts.reduce((a, p) => a + p.length, 0);
    const J = (r) => jitter ? 1 + (Math.random() * 2 - 1) * r : 1;
    for (const q of seq) {
      if (q.syl) {
        const T = (q.syl[4] ? D.LONG : D.SHORT) * J(D.JIT);
        const w = sylWave(q.syl, T); parts.push(w);
        marks.push({ t: pos / FS, d: w.length / FS, tok: q.tok, first: q.first, syl: q.syl }); pos += w.length;
      } else { const g = new Float64Array(Math.floor(q.gap * J(0.2) * FS)); parts.push(g); pos += g.length; }
    }
    parts.push(new Float64Array(Math.floor(D.END_GAP * FS)), endSig(), new Float64Array(Math.floor(0.4 * FS)));
    const N = parts.reduce((a, p) => a + p.length, 0), x = new Float64Array(N);
    let o = 0, mx = 0; for (const p of parts) { x.set(p, o); o += p.length; }
    for (let i = 0; i < N; i++) mx = Math.max(mx, Math.abs(x[i]));
    for (let i = 0; i < N; i++) x[i] *= 0.5 / mx;
    return { audio: x, marks };
  }
  function encodeText(text) {
    const toks = condense(text);
    if (!toks.length) toks.push("ok");
    const seq = tokensToSeq(toks), s = synth(seq);
    return { toks, seq, audio: s.audio, marks: s.marks, nSyl: seq.filter((q) => q.syl).length };
  }

  // ---------------------------------------------------------------- decoding
  function median(a) { const s = Float64Array.from(a).sort(); const n = s.length; return n ? (n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2])) : 0; }
  function pct(a, q) { const s = Float64Array.from(a).sort(); const p = (s.length - 1) * q / 100, lo = Math.floor(p), hi = Math.ceil(p); return s[lo] + (s[hi] - s[lo]) * (p - lo); }

  function normSpec(x) {
    const N = D.NFFT, H = D.HOP, nfr = Math.max(0, 1 + Math.floor((x.length - N) / H));
    const win = Float64Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (N - 1)));
    const S = new Float64Array(nfr * NB), re = new Float64Array(N), im = new Float64Array(N);
    for (let f = 0; f < nfr; f++) {
      for (let i = 0; i < N; i++) { re[i] = x[f * H + i] * win[i]; im[i] = 0; }
      C0.fft(re, im, false);
      for (let b = 0; b < NB; b++) { const k = BINS[b]; S[f * NB + b] = re[k] * re[k] + im[k] * im[k]; }
    }
    const d = D.DEREV_D, rt = 0.4, ad = Math.exp(-2 * 6.9 * (d * H / FS) / rt), a1 = Math.exp(-2 * 6.9 * (H / FS) / rt);
    const late = new Float64Array(S.length);
    for (let t = d; t < nfr; t++) for (let b = 0; b < NB; b++) late[t * NB + b] = Math.max(S[(t - d) * NB + b] * ad, late[(t - 1) * NB + b] * a1);
    for (let i = 0; i < S.length; i++) S[i] = Math.max(S[i] - 1.5 * late[i], 0.05 * S[i]);
    let med;
    if (S.length > 300000) { const st = Math.ceil(S.length / 150000), s = []; for (let i = 0; i < S.length; i += st) s.push(S[i]); med = median(s); } else med = median(S);
    for (let i = 0; i < S.length; i++) S[i] = Math.log1p(S[i] / (med + 1e-12));
    const col = new Float64Array(nfr);
    for (let b = 0; b < NB; b++) { for (let t = 0; t < nfr; t++) col[t] = S[t * NB + b]; const m = median(col); for (let t = 0; t < nfr; t++) S[t * NB + b] = Math.max(S[t * NB + b] - m, 0); }
    const tot = new Float64Array(nfr);
    for (let t = 0; t < nfr; t++) { let s = 0; for (let b = 0; b < NB; b++) s += S[t * NB + b]; tot[t] = s; }
    const sc = pct(tot, 98) + 1e-9;
    for (let i = 0; i < S.length; i++) S[i] /= sc;
    for (let t = 0; t < nfr; t++) tot[t] /= sc;
    return { S, nfr, tot };
  }
  function dipFrames(tot) {
    const n = tot.length, w = D.DIPWIN, out = new Float64Array(n);
    for (let t = 0; t < n; t++) {
      let pk = 0;
      for (let j = t - w; j <= t + w; j++) { let k = j < 0 ? -j - 1 : (j >= n ? 2 * n - j - 1 : j); k = Math.max(0, Math.min(n - 1, k)); if (tot[k] > pk) pk = tot[k]; }
      out[t] = tot[t] < D.DIP_TH * pk ? 1 : 0;
    }
    return out;
  }
  function blur(S, nfr) {
    const sig = Math.max(1, 110 / (FS / D.NFFT)), K = Math.floor(3 * sig), g = [];
    for (let k = -K; k <= K; k++) g.push(Math.exp(-0.5 * (k / sig) ** 2));
    const Sb = new Float64Array(S.length);
    for (let t = 0; t < nfr; t++) for (let b = 0; b < NB; b++) {
      let s = 0; for (let k = -K; k <= K; k++) { const bb = b + k; if (bb >= 0 && bb < NB) s += S[t * NB + bb] * g[k + K]; } Sb[t * NB + b] = s;
    }
    const hidx = FB.map((f) => { let i = 0; while (i < NB && FB[i] < 2 * f) i++; return i; });
    const Sh = Float64Array.from(Sb);
    for (let t = 0; t < nfr; t++) for (let b = 0; b < NB; b++) if (hidx[b] < NB) Sh[t * NB + b] += 0.3 * Sb[t * NB + hidx[b]];
    return Sh;
  }
  function clickEnvelope(x, nfr) {
    let M = 1; while (M < x.length) M <<= 1;
    const re = new Float64Array(M), im = new Float64Array(M); re.set(x); C0.fft(re, im, false);
    for (let k = 0; k < M; k++) { const f = (k <= M / 2 ? k : M - k) * FS / M; if (f < 1800 || f > 7000) { re[k] = 0; im[k] = 0; } }
    C0.fft(re, im, true);
    const m = Math.floor(x.length / D.HOP), A = new Float64Array(m);
    for (let j = 0; j < m; j++) { let s = 0; for (let i = j * D.HOP; i < (j + 1) * D.HOP; i++) s += re[i] * re[i]; A[j] = s / D.HOP; }
    const p = pct(A, 98) + 1e-12, out = new Float64Array(nfr + 200);
    for (let j = 0; j < Math.min(m, out.length); j++) out[j] = Math.sqrt(A[j] / p);
    return out;
  }
  function contourScores(Sh, T, A) {
    const NSn = D.NS.length, C = new Float64Array(NCONT * NSn * T).fill(-1);
    for (let c = 0; c < NTONAL; c++) {
      const [shape, a, b, wb] = cspec(c);
      for (let ni = 0; ni < NSn; ni++) {
        const n = D.NS[ni], dur = ((n - 1) * D.HOP + D.NFFT) / FS, L = T - n + 1;
        if (L <= 0) continue;
        const bi = [];
        for (let j = 0; j < n; j++) { const f = track(shape, a, b, (j * D.HOP + D.NFFT / 2) / FS, dur, wb); let k = 0; while (k < NB && FB[k] < f) k++; bi.push(Math.min(k, NB - 1)); }
        const o = (c * NSn + ni) * T;
        for (let t = 0; t < L; t++) { let s = 0; for (let j = 0; j < n; j++) s += Sh[(t + j) * NB + bi[j]]; C[o + t] = s / n; }
      }
    }
    return C;
  }
  function textureFeatures(A, Sh, T) {
    const Dn = D.DUR[D.TEX_LONG], n = D.NS[D.TEX_LONG], L = Math.min(A.length, T + Dn + 10), w = 2 * Math.PI * D.PULSE_HZ * D.HOP / FS;
    const czr = new Float64Array(L + 1), czi = new Float64Array(L + 1), ca = new Float64Array(L + 1), cf = new Float64Array(L + 1);
    for (let j = 0; j < L; j++) { czr[j + 1] = czr[j] + A[j] * Math.cos(w * j); czi[j + 1] = czi[j] - A[j] * Math.sin(w * j); ca[j + 1] = ca[j] + A[j]; }
    for (let j = 0; j < L; j++) { let s = 0; for (let k = j - 2; k <= j + 2; k++) if (k >= 0 && k < L) s += A[k]; cf[j + 1] = cf[j] + Math.abs(A[j] - s / 5); }
    const ct = new Float64Array(T + 1);
    for (let t = 0; t < T; t++) { let mx = 0, sm = 0; for (let b = 0; b < NB; b++) { const v = Sh[t * NB + b]; if (v > mx) mx = v; sm += v; } ct[t + 1] = ct[t] + mx / (sm + 1e-9); }
    const F = [];
    for (let t = 0; t < T; t++) {
      const e = Math.min(t + Dn, L), tot = ca[e] - ca[t] + 1e-6;
      const mod = Math.hypot(czr[e] - czr[t], czi[e] - czi[t]) / tot, fl = (cf[e] - cf[t]) / tot;
      const te = Math.min(t + n, T), ton = (ct[te] - ct[t]) / Math.max(te - t, 1);
      F.push([Math.log(mod + 1e-3), Math.log(fl + 1e-3), Math.log(ton + 1e-3), Math.log(tot / Dn + 1e-3)]);
    }
    return F;
  }
  function textureLL(F) {
    const mu = D.TEX3.mu, va = D.TEX3.var, sd = va.map((r) => r.map(Math.sqrt));
    const lo = [0, 1, 2, 3].map((i) => Math.min(...[0, 1, 2].map((k) => mu[k][i] - 3 * sd[k][i]))), hi = [0, 1, 2, 3].map((i) => Math.max(...[0, 1, 2].map((k) => mu[k][i] + 3 * sd[k][i])));
    const qth = Math.min(...[0, 1, 2].map((k) => mu[k][3] - 2.5 * sd[k][3]));
    const LL = [new Float64Array(F.length), new Float64Array(F.length), new Float64Array(F.length)];
    F.forEach((f0, t) => {
      const quiet = f0[3] < qth, f = f0.map((v, i) => Math.min(hi[i], Math.max(lo[i], v)));
      const ll = [0, 1, 2].map((k) => { let s = 0; for (let i = 0; i < 4; i++) s += (f[i] - mu[k][i]) ** 2 / va[k][i] + Math.log(va[k][i]); return -0.5 * s; });
      const m = Math.max(...ll);
      for (let k = 0; k < 3; k++) LL[k][t] = Math.max(-8, ll[k] - m);
      if (quiet) LL[2][t] = -8;
    });
    return LL;
  }
  function clickOk(A, T) {
    const Dn = D.DUR[D.TEX_LONG], h = Dn >> 1, L = Math.min(A.length, T + Dn + 10), ca = new Float64Array(L + 1);
    for (let j = 0; j < L; j++) ca[j + 1] = ca[j] + A[j];
    const ok = new Uint8Array(T);
    for (let t = 0; t < T; t++) { const a1 = ca[Math.min(t + h, L)] - ca[t], a2 = ca[Math.min(t + Dn, L)] - ca[Math.min(t + h, L)]; ok[t] = Math.min(a1, a2) / (Math.max(a1, a2) + 1e-9) > 0.4 ? 1 : 0; }
    return ok;
  }
  function sylTables(C, T, dips, LL, cok) {
    const NSn = D.NS.length, cd = new Float64Array(T + 1);
    for (let t = 0; t < T; t++) cd[t + 1] = cd[t] + dips[t];
    const SB = new Float64Array(NCONT * 2 * T).fill(-1e3), SE = new Int32Array(NCONT * 2 * T), col = new Float64Array(NTONAL);
    const R = new Float64Array(NTONAL * NSn * T);
    for (let ni = 0; ni < NSn; ni++) {
      const n = D.NS[ni];
      for (let t = 0; t < T; t++) {
        for (let c = 0; c < NTONAL; c++) col[c] = C[(c * NSn + ni) * T + t];
        const m = median(col), pen = (t + n <= T) ? D.DIP_W * D.THETA * (cd[t + n] - cd[t]) / n : 0;
        for (let c = 0; c < NTONAL; c++) R[(c * NSn + ni) * T + t] = n * (col[c] - m - pen - D.THETA);
      }
    }
    for (let c = 0; c < NTONAL; c++) for (let L = 0; L < 2; L++) for (let t = 0; t < T; t++) {
      let best = -Infinity, bi = 0;
      for (let q = 0; q < 5; q++) { const ni = L * 5 + q, v = R[(c * NSn + ni) * T + t]; if (v > best) { best = v; bi = ni; } }
      SB[(c * 2 + L) * T + t] = best; SE[(c * 2 + L) * T + t] = t + D.DUR[bi];
    }
    const o = (NTONAL * 2 + 1) * T, nL = D.NS[D.TEX_LONG];
    for (let t = 0; t < T; t++) {
      SB[o + t] = cok[t] ? nL * (D.KC * (LL[2][t] - Math.max(LL[0][t], LL[1][t]) - D.CLICK_M0) - D.THETA) : -1e3;
      SE[o + t] = t + D.DUR[D.TEX_LONG];
    }
    return { SB, SE };
  }
  function wordTables(SB, SE, T, words, LL) {
    const W = new Float64Array(words.length * T), E = new Int32Array(words.length * T);
    for (let wi = 0; wi < words.length; wi++) {
      const w = words[wi];
      for (let t0 = 0; t0 < T; t0++) {
        let cur = t0, sc = 0;
        for (let j = 0; j < w.length; j++) {
          if (cur >= T) { sc += -1e3; cur = T + 10; continue; }
          const lg = w[j][4], c = cidx(w[j]), o = (c * 2 + lg) * T;
          sc += SB[o + cur]; const end = SE[o + cur];
          if (LL && lg && w[j][0] !== 2 && w[j][3] !== 1) { const k = w[j][3] === 2 ? 1 : 0; sc += D.W_TEX * (LL[k][cur] - Math.max(LL[0][cur], LL[1][cur])); }
          if (j + 1 < w.length) {
            if (end + 1 >= T) { cur = T + 10; continue; }
            const o2 = (cidx(w[j + 1]) * 2 + w[j + 1][4]) * T;
            let bv = -Infinity, bu = 0;
            for (const g of D.GIN) { const u = Math.min(end + g, T - 1); if (SB[o2 + u] > bv) { bv = SB[o2 + u]; bu = u; } }
            cur = bu;
          } else cur = end;
        }
        W[wi * T + t0] = sc; E[wi * T + t0] = cur;
      }
    }
    return { W, E };
  }
  function search(W, E, Wc, Ec, T, start, end, slack = 6) {
    const nW = TOKS.length, nC = CHECKS.length, L = T + 400;
    const V = new Float64Array(L).fill(-Infinity), Bt = new Int32Array(L).fill(-1), Bw = new Int32Array(L).fill(-1), Bg = new Int32Array(L).fill(-1);
    for (let d = -slack; d <= slack; d++) if (start + d >= 0 && start + d < T) V[start + d] = 0;
    const gaps = [[1, D.GWORD], [2, D.GCOMMA], [3, D.GSTOP]], endgap = D.END_GAP * FS / D.HOP;
    let fin = -Infinity, finT = -1, finC = -1;
    for (let t = Math.max(0, start - slack); t < T; t++) {
      if (V[t] === -Infinity) continue;
      for (let i = 0; i < nC; i++) {
        const ce = Ec[i * T + t], ok = end == null ? ce < T : Math.abs(ce + endgap - end) <= slack + 6;
        const v = V[t] + Wc[i * T + t];
        if (ok && v > fin) { fin = v; finT = t; finC = i; }
      }
      for (let w = 0; w < nW; w++) {
        const e = E[w * T + t]; if (e >= T) continue;
        const v = V[t] + W[w * T + t] - D.WORD_COST;
        for (const [gc, opts] of gaps) for (const g of opts) { const u = e + g; if (u < T && v > V[u]) { V[u] = v; Bt[u] = t; Bw[u] = w; Bg[u] = gc; } }
      }
    }
    if (finT < 0) return null;
    const seq = []; let t = finT;
    while (Bt[t] >= 0) { seq.push([Bt[t], Bw[t], Bg[t]]); t = Bt[t]; }
    return { seq: seq.reverse(), ci: finC, finT };
  }
  function findSig(x, tpl, lo) {
    const h = tpl.length >> 1, seg = x.subarray(lo), N = seg.length;
    if (N < 2 * h + 10) return { i: null, score: 0 };
    let M = 1; while (M < N + h) M <<= 1;
    const Xr = new Float64Array(M), Xi = new Float64Array(M); Xr.set(seg); C0.fft(Xr, Xi, false);
    const cs = new Float64Array(N + 1); for (let i = 0; i < N; i++) cs[i + 1] = cs[i] + seg[i] * seg[i];
    const rs = [];
    for (let half = 0; half < 2; half++) {
      const p = tpl.subarray(half * h, half * h + h); let nrm = 0; for (let i = 0; i < h; i++) nrm += p[i] * p[i]; nrm = Math.sqrt(nrm);
      const Tr = new Float64Array(M), Ti = new Float64Array(M); for (let i = 0; i < h; i++) Tr[i] = p[h - 1 - i] / nrm; C0.fft(Tr, Ti, false);
      const Cr = new Float64Array(M), Ci = new Float64Array(M);
      for (let k = 0; k < M; k++) { const g = (k === 0 || k === M / 2) ? 1 : (k < M / 2 ? 2 : 0); Cr[k] = g * (Xr[k] * Tr[k] - Xi[k] * Ti[k]); Ci[k] = g * (Xr[k] * Ti[k] + Xi[k] * Tr[k]); }
      C0.fft(Cr, Ci, true);
      const L = N - h + 1, e = new Float64Array(L); for (let i = 0; i < L; i++) e[i] = Math.sqrt(Math.max(cs[i + h] - cs[i], 1e-12));
      const fl = 0.3 * pct(e.length > 60000 ? e.filter((_, i) => i % Math.ceil(e.length / 50000) === 0) : e, 90);
      const r = new Float64Array(L); for (let i = 0; i < L; i++) r[i] = Math.hypot(Cr[i + h - 1], Ci[i + h - 1]) / Math.max(e[i], fl);
      const o = new Float64Array(L); // sliding max, 97 wide
      for (let i = 0; i < L; i++) { let m = 0; for (let j = Math.max(0, i - 48); j <= Math.min(L - 1, i + 48); j++) if (r[j] > m) m = r[j]; o[i] = m; }
      rs.push(o);
    }
    const n = Math.min(rs[0].length - h, rs[1].length); let bi = -1, bs = -1;
    for (let i = 0; i < n; i++) { const v = Math.min(rs[0][i], rs[1][i + h]); if (v > bs) { bs = v; bi = i; } }
    return { i: bi < 0 ? null : lo + bi, score: bs };
  }
  function decode(xIn) {
    const x = Float64Array.from(xIn);
    let mx = 0; for (const v of x) mx = Math.max(mx, Math.abs(v));
    let s = 12345; const rnd = () => { s = (s * 16807) % 2147483647; return s / 2147483647; };
    for (let i = 0; i < x.length; i += 2) { const u = Math.max(1e-12, rnd()), v = rnd(), r = Math.sqrt(-2 * Math.log(u)); x[i] += r * Math.cos(2 * Math.PI * v) * 1e-3 * mx; if (i + 1 < x.length) x[i + 1] += r * Math.sin(2 * Math.PI * v) * 1e-3 * mx; }
    const { S, nfr, tot } = normSpec(x);
    const pre = C0.findPreamble(x);
    const start = Math.floor((pre.i + 0.26 * FS + 0.06 * FS) / D.HOP);
    const sig = findSig(x, endSig(), Math.floor(pre.i + 0.3 * FS));
    const end = sig.i != null && sig.score > 0.05 ? sig.i / D.HOP : null;
    const Sh = blur(S, nfr), A = clickEnvelope(x, nfr);
    const C = contourScores(Sh, nfr, A), LL = textureLL(textureFeatures(A, Sh, nfr));
    const { SB, SE } = sylTables(C, nfr, dipFrames(tot), LL, clickOk(A, nfr));
    const wt = wordTables(SB, SE, nfr, TOKS.map((t) => LEX[t]), LL), ct = wordTables(SB, SE, nfr, CHECKS, LL);
    let r = search(wt.W, wt.E, ct.W, ct.E, nfr, Math.min(start, nfr - 1), end);
    if (!r && end != null) r = search(wt.W, wt.E, ct.W, ct.E, nfr, Math.min(start, nfr - 1), null);
    if (!r) return { ok: false, toks: [], text: "", info: "nothing heard", pre };
    const toks = [], words = [];
    for (const [t, wi, gc] of r.seq) { toks.push(TOKS[wi]); words.push({ t: t * D.HOP / FS, tok: TOKS[wi] }); if (gc === 2) toks.push(","); else if (gc === 3) toks.push("."); }
    const ids = toks.filter((t) => t in TOK_ID).map((t) => TOK_ID[t]);
    return { ok: r.ci === checkOf(ids), toks, words, text: tokensToText(toks), pre, end, endScore: sig.score };
  }

  root.Chirp3 = { init, cidx, clickTimes, condense, tokensToText, tokensToSeq, synth, sylWave, encodeText, decode, checkOf, get D() { return D; }, get LEX() { return LEX; }, get TOKS() { return TOKS; } };
})(typeof window !== "undefined" ? window : globalThis);
