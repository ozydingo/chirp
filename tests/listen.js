// Live listening on a simulated stream: messages dropped into a long crowd-noise recording,
// fed to the listener in small chunks the way the mic delivers them.
//   node tests/listen.js
const fs = require('fs'), path = require('path');
const W = path.join(__dirname, '..', 'web');
let seed = 7; Math.random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
for (const f of ['chirp-core.js', 'chirp3.js', 'listen.js']) require(path.join(W, 'src', f));
Chirp3.init(JSON.parse(fs.readFileSync(path.join(W, 'data', 'v3data.json'))));
const FS = 48000;

// The page's crowd-noise sample: 24 kHz 16-bit, upsampled the same way the page does it.
const bin = Buffer.from(fs.readFileSync(path.join(W, 'data', 'crowd-noise.b64'), 'utf8').trim(), 'base64');
const n = bin.length >> 1, s = new Float64Array(n);
for (let i = 0; i < n; i++) s[i] = bin.readInt16LE(2 * i) / 32768;
const NZ = new Float64Array(2 * n);
for (let i = 0; i < n; i++) { NZ[2 * i] = s[i]; NZ[2 * i + 1] = 0.5 * (s[i] + s[Math.min(n - 1, i + 1)]); }
let np = 0; for (const v of NZ) np += v * v; np = Math.sqrt(np / NZ.length); for (let i = 0; i < NZ.length; i++) NZ[i] /= np;

function power(x) { let mx = 0, p = 0, c = 0; for (const v of x) mx = Math.max(mx, Math.abs(v)); for (const v of x) if (Math.abs(v) > 0.05 * mx) { p += v * v; c++; } return p / c; }
// A stream of `secs` of crowd noise with each message placed at its start time, at `snr` dB.
// Returns the samples and when each message ends.
function stream(secs, msgs, snr) {
  const enc = msgs.map(([, text]) => Chirp3.encodeText(text).audio), g = Math.sqrt(power(enc[0] || Chirp3.encodeText('ok').audio) / 10 ** (snr / 10));
  const y = new Float64Array(secs * FS), off = Math.floor(Math.random() * NZ.length);
  for (let i = 0; i < y.length; i++) y[i] = g * NZ[(off + i) % NZ.length];
  msgs.forEach(([t], k) => y.set(enc[k].map((v, i) => v + y[t * FS + i]), t * FS));
  return { y, ends: msgs.map(([t], k) => t + enc[k].length / FS) };
}
// Feed `y` (recorded at `rate`) in mic-sized chunks, polling once a second of audio.
function listen(y, rate = FS) {
  const L = new ChirpListen.Listener(), rs = ChirpListen.makeResampler(rate), heard = [], chunk = 4096;
  for (let o = 0, next = rate; o < y.length; o += chunk) {
    L.push(rs(Float32Array.from(y.subarray(o, o + chunk))));
    if (o >= next) { next += rate; const r = L.poll(); if (r.state === 'message') heard.push({ t: o / rate, ...r.result }); }
  }
  return heard;
}
function downsample(y, rate) { const step = FS / rate, out = new Float64Array(Math.floor(y.length / step)); for (let i = 0; i < out.length; i++) { const p = i * step, j = Math.floor(p), f = p - j; out[i] = y[j] + ((y[j + 1] || 0) - y[j]) * f; } return out; }

const MSGS = [[3, 'Where are you?'], [14, 'Meet me at the north gate in 10 minutes'], [22, "I'm by the stage, on the left"], [40, 'Hurry, the show is starting!'], [47, 'Running late, see you soon']];
let fails = 0;
// Each message must be heard exactly once, soon after it ends, and nothing else.
// Word errors at 0 dB are the codec's, not the listener's, so only the quiet room must be word-perfect.
function check(name, heard, msgs, ends, perfect = false) {
  const want = msgs.map(([, t]) => Chirp3.condense(t).join(' '));
  const onTime = heard.every((h, i) => i < ends.length && h.t > ends[i] && h.t < ends[i] + 2.5);
  const right = heard.filter((h, i) => h.toks.join(' ') === want[i]).length;
  const pass = heard.length === msgs.length && onTime && (!perfect || right === msgs.length);
  if (!pass) fails++;
  console.log(`${pass ? 'ok  ' : 'FAIL'} ${name}: heard ${heard.length} of ${msgs.length}${onTime ? '' : ', some late or early'}, ${right} word-perfect`);
  heard.forEach((h) => console.log(`       ${h.t.toFixed(1).padStart(5)} s  ${h.ok ? 'check ok ' : 'check bad'}  ${h.toks.join(' ')}`));
}
let st = stream(60, MSGS, 10); check('quiet room (+10 dB)', listen(st.y), MSGS, st.ends, true);
st = stream(60, MSGS, 0); check('busy crowd (0 dB)', listen(st.y), MSGS, st.ends);
st = stream(60, MSGS, 0); check('44.1 kHz mic, 0 dB', listen(downsample(st.y, 44100), 44100), MSGS, st.ends);
st = stream(60, [], 0); check('crowd only, no messages (0 dB)', listen(st.y), [], st.ends);
console.log(fails ? `${fails} failure(s)` : 'all listen checks passed'); process.exit(fails ? 1 : 0);
