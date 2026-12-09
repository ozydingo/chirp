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
  src/            chirp-core.js (FFT, start chirp, v0 codec), chirp3.js (v1.3 codec), listen.js (live mic listening), page.html (demo UI template)
  static/         offline files published next to index.html: service worker, manifest, icons
  data/           v3data.json (generated), crowd-noise.b64, results.json
  build.py        assembles the self-contained web/index.html
  index.html      built demo page (also published as a Claude artifact)
tests/      parity.js: checks that the JS codec matches Python exactly; listen.js: live listening on a simulated stream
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
node tests/listen.js               # after changing web/src/listen.js or the decoder
```

Python is the reference. Any change to the language or decoder is made in `research/`, then ported to `web/src/chirp3.js` and checked with `tests/parity.js`.

## Demo

Live at **https://ozydingo.github.io/chirp/**, published from `main` by `.github/workflows/pages.yml`. Type a message, hear it, see its sonogram, and decode it through simulated crowd noise. On a second phone, tap **Listen** to decode chirps live from the microphone. After one online visit the page works offline and can be added to the home screen.

`web/index.html` is also one self-contained page that works opened from disk or as a Claude artifact, minus the microphone and offline support.

## License

MIT. See `LICENSE`.
