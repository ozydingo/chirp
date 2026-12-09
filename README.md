# Chirp

An offline language of whistles, warbles, pulses and clicks that one phone speaks and another decodes. It needs no internet, only phones within earshot. A whistle-based friend locator is planned.

The first milestone is a fun demo, not a product. Work is tracked in the **Chirp** project in Linear (AND-25 onward).

## Repository layout

```
research/   Python research harness (the source of truth for the language)
  v3.py           current language (v1.3): notes, sound rules, lexicon, synthesis, decoder
  vocab.py        condensed "caveman" English: dropped words, folded synonyms, frequency tiers
  codec.py        start-chirp synthesis and sync (from v0); noise.py: simulated crowd/echo channel
  train3.py       trains the texture classifier -> tex3.json
  eval3.py        end-to-end accuracy across noise conditions
  confusion3.py   note-level confusion matrix and word errors by note type
  export3.py      exports web/data/v3data.json and test vectors for tests/parity.js
  archive/        frozen snapshots of earlier versions (v0, v1, v1_2), each runnable on its own
web/        browser version
  src/            chirp-core.js (FFT, start chirp, v0 codec), chirp3.js (v1.3 codec), page.html (demo UI template)
  data/           v3data.json (generated), crowd-noise.b64, results.json
  build.py        assembles the self-contained web/index.html
  index.html      built demo page (also published as a Claude artifact)
tests/      parity.js: checks that the JS codec matches Python exactly
docs/       language.md (design and glossary), results.md (evaluation history)
audio/      listening samples (warble and pulse rates)
```

## Common tasks

```sh
pip install numpy scipy            # research deps
cd research && python3 eval3.py 24 # accuracy across noise conditions (takes a few minutes)
python3 confusion3.py 0 120        # confusion matrix at a 0 dB crowd

# after changing the language in research/: export, rebuild, check parity
cd research && python3 export3.py && cd ..
python3 web/build.py
node tests/parity.js
```

Python is the reference. Any change to the language or decoder is made in `research/`, then ported to `web/src/chirp3.js` and checked with `tests/parity.js`.

## Demo

`web/index.html` is one self-contained page. Open it in a browser to type a message, hear it, see its sonogram, and decode it through simulated crowd noise or from an uploaded recording. Live microphone decoding needs the page served over HTTPS (AND-26).
