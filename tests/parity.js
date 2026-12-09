// Python <-> JS parity: the browser codec must match the research code exactly.
//   python3 research/export3.py   (writes web/data/v3data.json and tests/vectors/)
//   node tests/parity.js
const fs = require('fs'), path = require('path');
const W = path.join(__dirname, '..', 'web'), VEC = path.join(__dirname, 'vectors');
require(path.join(W, 'src', 'chirp-core.js')); require(path.join(W, 'src', 'chirp3.js'));
Chirp3.init(JSON.parse(fs.readFileSync(path.join(W, 'data', 'v3data.json'))));
const f32 = (f) => { const b = fs.readFileSync(path.join(VEC, f)); return new Float32Array(b.buffer, b.byteOffset, b.length / 4); };
let fails = 0;
for (const v of JSON.parse(fs.readFileSync(path.join(VEC, 'v3vectors.json')))) {
  const toks = Chirp3.condense(v.text), r = Chirp3.decode(Float64Array.from(f32(v.file)));
  const same = JSON.stringify(toks) === JSON.stringify(v.toks) && JSON.stringify(r.toks) === JSON.stringify(v.py_toks) && r.ok === v.py_ok;
  if (!same) fails++;
  console.log(`${same ? 'ok  ' : 'FAIL'} ${v.file.padEnd(18)} "${r.toks.join(' ')}"${same ? '' : ` (python: "${v.py_toks.join(' ')}")`}`);
}
for (const [f, s] of [['v3_click.f32', [2, 1, 0, 0, 1]], ['v3_warb.f32', [0, 2, 2, 1, 1]]]) {
  const p = f32(f), j = Chirp3.sylWave(s, 0.15); let md = 0;
  for (let i = 0; i < p.length; i++) md = Math.max(md, Math.abs(p[i] - j[i]));
  if (md > 1e-5) fails++;
  console.log(`${md > 1e-5 ? 'FAIL' : 'ok  '} synth ${f} max diff ${md.toExponential(1)}`);
}
console.log(fails ? `${fails} failure(s)` : 'all parity checks passed'); process.exit(fails ? 1 : 0);
