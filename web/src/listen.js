// Live listening: turns a stream of mic audio into decoded messages.
// Runs inside a Web Worker on the page (see the glue at the bottom) and in Node for tests/listen.js.
// Needs Chirp (chirp-core.js) and Chirp3 (chirp3.js) loaded and Chirp3.init() called.
(function (root) {
  const FS = 48000;
  // Thresholds measured on simulated crowd noise: noise alone scores about 0.08 on both signatures.
  // A real start chirp scores 0.2 or more down to -10 dB. A real sign-off scores 0.38 or more at -5 dB,
  // while a half-arrived message can show a false sign-off at up to 0.14.
  const PRE_MIN = 0.15, END_MIN = 0.25;
  const SIG = 0.26 * FS;          // length of the start chirp and of the sign-off
  const LEAD = Math.floor(0.3 * FS), AFTER_END = Math.floor(0.6 * FS), KEEP_IDLE = 1 * FS;

  // Linear resampler for mics that don't run at 48 kHz. It keeps its phase across chunks.
  function makeResampler(rate) {
    if (rate === FS) return (x) => x;
    const step = rate / FS; let pos = 0, prev = 0;
    return (x) => {
      const out = new Float32Array(Math.max(0, Math.ceil((x.length - pos) / step)));
      let n = 0;
      for (; pos < x.length; pos += step) {
        const i = Math.floor(pos), f = pos - i, a = i === 0 ? prev : x[i - 1], b = x[i];
        // pos indexes the virtual stream [prev, ...x]: index 0 is the last sample of the previous chunk
        out[n++] = a + (b - a) * f;
      }
      pos -= x.length; prev = x[x.length - 1];
      return out.subarray(0, n);
    };
  }

  class Listener {
    constructor({ maxMessageSeconds = 30 } = {}) {
      this.chunks = []; this.len = 0; this.maxMsg = maxMessageSeconds * FS;
    }
    push(x48) { if (x48.length) { this.chunks.push(Float32Array.from(x48)); this.len += x48.length; } }
    buffer() {
      const x = new Float64Array(this.len); let o = 0;
      for (const c of this.chunks) { x.set(c, o); o += c.length; }
      return x;
    }
    drop(n) {
      const x = this.buffer().subarray(Math.min(this.len, Math.max(0, n)));
      this.chunks = [Float32Array.from(x)]; this.len = x.length;
    }
    // Look at what's buffered. Returns {state: "quiet" | "hearing" | "message", result?}.
    poll() {
      if (this.len < 2 * SIG + LEAD) return { state: "quiet" };
      const x = this.buffer(), pre = Chirp.findPreamble(x);
      if (pre.score < PRE_MIN) { this.drop(this.len - KEEP_IDLE); return { state: "quiet" }; }
      const lo = Math.max(0, pre.i - LEAD), r = Chirp3.decode(x.subarray(lo));
      const endAt = r.end == null ? null : lo + r.end * Chirp3.D.HOP;
      if (endAt != null && r.endScore >= END_MIN && this.len - endAt >= AFTER_END) {
        this.drop(endAt + SIG);
        return { state: "message", result: { ok: r.ok, toks: r.toks, text: r.text } };
      }
      // A start chirp with no sign-off for this long was a false start or a lost ending.
      if (this.len - pre.i > this.maxMsg) this.drop(pre.i + SIG);
      return { state: "hearing" };
    }
  }

  root.ChirpListen = { Listener, makeResampler };

  // Worker glue. The page sends {init: v3data, rate}, then {audio: Float32Array} chunks, and {poll: true} once the previous poll has answered.
  if (typeof WorkerGlobalScope !== "undefined" && root instanceof WorkerGlobalScope) {
    let L = null, resample = null;
    root.onmessage = ({ data }) => {
      if (data.init) { Chirp3.init(data.init); L = new Listener(); resample = makeResampler(data.rate); return; }
      if (data.audio) { L.push(resample(data.audio)); return; }
      if (data.poll) {
        const t0 = performance.now();
        try { root.postMessage({ ...L.poll(), ms: performance.now() - t0 }); }
        catch (e) { root.postMessage({ state: "error", error: String(e.message || e) }); }
      }
    };
  }
})(typeof window !== "undefined" ? window : globalThis);
