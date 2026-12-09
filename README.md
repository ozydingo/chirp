# Chirp

An offline language of whistles, warbles, pulses and clicks that one phone speaks and another decodes. It needs no internet, only phones within earshot. A whistle-based friend locator is planned.

The first milestone is a fun demo, not a product. Work is tracked in the **Chirp** project in Linear (AND-25 onward).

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

Live at **https://www.andrewhschwartz.com/chirp/** (also reachable at ozydingo.github.io/chirp/, which redirects there), published from `main` by `.github/workflows/pages.yml`. Type a message, hear it, see its sonogram, and decode it through simulated crowd noise. On a second phone, tap **Listen** to decode chirps live from the microphone. After one online visit the page works offline and can be added to the home screen.

`web/index.html` is also one self-contained page that works opened from disk or as a Claude artifact, minus the microphone and offline support.

## License

MIT. See `LICENSE`.
