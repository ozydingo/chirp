# Chirp

An offline language of whistles, warbles, pulses and clicks that one phone speaks and another decodes. It needs no internet, only phones within earshot. A whistle-based friend locator is planned.

The first milestone is a fun demo, not a product. Work is tracked in the **Chirp** project in Linear (AND-25 onward).

## Common tasks

```sh
pip install numpy scipy            # research deps
cd research && python3 confusion3.py 0 120   # note confusion matrix at a 0 dB crowd

# after changing the language in research/: export, rebuild, check parity
cd research && python3 export3.py && cd ..
python3 web/build.py
node tests/parity.js
node tests/listen.js               # after changing web/src/listen.js or the decoder
```

Python is the reference. Any change to the language or decoder is made in `research/`, then ported to `web/src/chirp3.js` and checked with `tests/parity.js`.

## Regression suite

`regression/` holds a fixed benchmark: a 180-phrase phrasebook plus random words, played through crowd noise, a reverberant room, a wall echo and music, then decoded. Run it against any version of the language and compare versions pair by pair. CI runs it on every pull request that touches the language and posts the results as a comment, without blocking the merge. See `regression/README.md`.

The suite is a measuring stick, not the target. The decoder is primitive, much like early ASR, so its scores mix how good the vocabulary is with how well this decoder suits it. The vocabulary is still shaped by ear and intuition rather than tuned to the decoder.

```sh
pip install -r regression/requirements.txt
python3 regression/run.py v1 --ref main && python3 regression/run.py v1
python3 regression/report.py regression/results/v1-main.json regression/results/v1-research.json
```

## Demo

Live at **https://www.andrewhschwartz.com/chirp/** (also reachable at ozydingo.github.io/chirp/, which redirects there), published from `main` by `.github/workflows/pages.yml`. Type a message, hear it, see its sonogram, and decode it through simulated crowd noise. On a second phone, tap **Listen** to decode chirps live from the microphone. After one online visit the page works offline and can be added to the home screen.

`web/index.html` is also one self-contained page that works opened from disk or as a Claude artifact, minus the microphone and offline support.

## License

MIT. See `LICENSE`.
