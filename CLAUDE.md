# Notes for agents working in this repo

- Work is tracked in the Linear project **Chirp** (team "Andrew", Schwamilton workspace). Read the issue you're working on first; post progress back to it.
- `research/` (Python) is the source of truth. `web/src/chirp3.js` is a port and must match it exactly:
  1. Change Python.
  2. Run `python3 research/export3.py`.
  3. Port the change to JS.
  4. Run `python3 web/build.py`.
  5. Run `node tests/parity.js`, which must print "all parity checks passed".
- Don't edit `web/index.html` or `web/data/v3data.json` by hand. Both are generated.
- When a version changes the language (sound rules, notes, lexicon), freeze the old research files into `research/archive/<version>/` and add a section to `docs/results.md` with eval numbers. Measure on the 600-random-word confusion run as well as the 12-sentence eval; the sentence set alone is too small.
- Milestone 1 is a fun, engaging demo. Prefer a richer, more interesting sound over maximum robustness in noise, unless an issue says otherwise.
- Vocabulary for the vocabulary (note, contour, texture, pulse, warble, click train, pluck, sound rules, pauses, check word) is defined in `docs/language.md`. Use those terms.
