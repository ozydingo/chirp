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
```

Python is the reference. Any change to the language or decoder is made in `research/`, then ported to `web/src/chirp3.js` and checked with `tests/parity.js`.

## Demo

`web/index.html` is one self-contained page. Open it in a browser to type a message, hear it, see its sonogram, and decode it through simulated crowd noise or from an uploaded recording. Live microphone decoding needs the page served over HTTPS (AND-26).
