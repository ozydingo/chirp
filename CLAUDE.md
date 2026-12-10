# Notes for agents working in this repo

- Work is tracked in the Linear project **Chirp** (team "Andrew", Schwamilton workspace). Read the issue you're working on first; post progress back to it.
- `research/` (Python) is the source of truth. `web/src/chirp3.js` is a port and must match it exactly:
  1. Change Python.
  2. Run `python3 research/export3.py`.
  3. Port the change to JS.
  4. Run `python3 web/build.py`.
  5. Run `node tests/parity.js`, which must print "all parity checks passed".
  6. If the decoder or `web/src/listen.js` changed, run `node tests/listen.js` too.
- Don't edit `web/index.html` or `web/data/v3data.json` by hand. Both are generated.
- Merging to `main` publishes the page to GitHub Pages: `web/index.html` plus everything in `web/static/`.
- When a version changes the language (sound rules, notes, lexicon), freeze the old research files into `research/archive/<version>/` and add a section to `docs/results.md` with numbers from the regression suite (`regression/`, see its README).
- **The regression suite is a measuring stick, not the target.** The decoder is primitive, much like early ASR, so its scores mix two things: how well the vocabulary is designed, and how well this decoder happens to suit those sounds. Vocabulary is still shaped by ear and intuition. Don't tune sounds or words to raise the score, and don't present a score change as the reason a vocabulary change is good or bad. Report the numbers and let them inform the judgment.
- Milestone 1 is a fun, engaging demo. Prefer a richer, more interesting sound over maximum robustness in noise, unless an issue says otherwise.
- Vocabulary for the vocabulary (note, contour, texture, pulse, warble, click train, pluck, sound rules, pauses, check word) is defined in `docs/language.md`. Use those terms.
