# Regression suite

A fixed, named benchmark for comparing versions of the language fairly (AND-27).

**Scores are a measuring stick, not the target.** The decoder is primitive, much like early ASR, so every score mixes two things: how well the vocabulary is designed, and how well this decoder happens to suit those sounds. Vocabulary is still shaped by ear and intuition. A change that sounds better and scores a little worse can be the right change. Don't tune sounds or words to the decoder to raise the number.

## Running it

```sh
pip install -r regression/requirements.txt
python3 regression/run.py v1                      # the working tree's research/ (about 16 min on 4 cores)
python3 regression/run.py v1 --ref main           # research/ as of any git ref
python3 regression/run.py v1 --target research/archive/v1_2
python3 regression/run.py v1 --quick              # every 4th message, about 4 min; not comparable to full runs

python3 regression/report.py regression/results/v1-research.json          # one run
python3 regression/report.py base.json head.json                          # paired comparison
```

`run.py` writes a results JSON to `regression/results/` (git-ignored). `report.py` prints tables; add `--markdown` for GitHub.

A typical vocabulary iteration: run `--ref main` once, then run the working tree after each change and compare the two.

## What a run does

A **suite** (`suites/<name>/`) is a phrasebook plus a list of channel conditions. A **target** is one version of the language: a research directory whose `vN.py` provides `text_to_tokens`, `tokens_to_seq`, `synth`, `decode` and `LEX`. Each research snapshot is a vocabulary and decoder together, so comparing two refs covers a vocabulary change, a decoder change, or both. Versions from v1.2 on meet the contract.

For each message, the run synthesizes it once, then plays it through every condition and decodes it:

```
phrase ─► target.text_to_tokens ─► synth ─► channel.apply(condition, noise bank) ─► target.decode ─► score
```

Suite v1 has:
- **Phrasebook:** 180 English phrases for the festival use case, in groups: short, meetup, status, question, numbers, help, long, spelled. The input is English, so the vocabulary's condensing rules are part of what's tested, including which words it has to spell out.
- **Random words:** every lexicon word twice, shuffled into 5-word messages (about 124 messages). This covers the whole sound dictionary, not just frequent words.
- **Conditions:**

| Condition | What it simulates |
|---|---|
| clean | phone speaker and mic, clock drift, clipping; no noise |
| crowd+10, crowd0, crowd-5, crowd-10 | 8-voice crowd babble plus stray whistles at that SNR |
| room | crowd +10 dB in a reverberant hall (0.8 s, direct sound 6 dB below the reverb) |
| slapback | crowd +10 dB plus one echo off a wall (80–250 ms later, 2–8 dB quieter) |
| music | festival music at +10 dB: drums, bass, chords and a lead whose harmonics cross the chirp band |

SNR is measured inside the phone speaker band (700–7000 Hz), for the message and for every noise alike, so "crowd +10" and "music +10" mean the same level of in-band noise. This is about 3 dB harsher than `research/noise.py`'s full-band numbers for crowd, so suite results don't continue the older tables in `docs/results.md`.

## Reading the report

- **Headline:** phrasebook messages exactly right, phrasebook word error rate, random-word error rate (all pooled over the noisy conditions), the crowd level at which half of phrases get through, and mean phrase length.
- **By condition** and **by group** tables. Group × condition cells are never shown: at 15–30 messages each they're mostly noise.
- **Text-side columns** (words per message, share spelled out, seconds) come from the vocabulary alone, without decoding. Watch seconds next to accuracy: longer sounds are the easiest accidental win.
- **Word confusions:** the 15 most common mistakes (word → heard as), with both words' notes and the differing notes marked; the words the decoder falls back on most in noise; and a heard-as matrix for the most misheard words, or for the words you pick with `--words where,here,come,go`. `--html <path>` also writes the matrix as a heat map. Counts come from aligning decoded words with true words, so this works on any version.
- **Comparison mode** shows head's value and the change from base. ▲ (better) or ▼ (worse) marks a change unlikely to be noise, from a paired permutation test: p < 0.05 on the headline, p < 0.01 in the larger tables, which have many cells. Unmarked changes are within noise.

Pitfalls:
- Word error rate counts at most a message's own word count per message, so a decode full of inserted words counts as all wrong, not as 300% wrong. Otherwise the hardest condition would dominate every pooled number.
- Exact-match and WER on phrases are scored against each version's own condensed tokens. If a version folds or drops more words, that never counts as an error, and WER's denominator changes. Random-word WER doesn't have this problem.
- Random-word messages are drawn from each version's own lexicon, so when the lexicon grows they test different words.
- False accepts (check word passed, text wrong) are rare, single-digit counts; only a big excess over chance (about 1 in 128 wrong decodes) means something.

## Fair comparison

- The channel (`channel.py`) belongs to the suite, not to the language, so a target's own `research/noise.py` can't change the test.
- Noise is set against a fixed playback level, not the message's own loudness. Every target's audio is scaled to the same peak first, as a phone at full volume would play it. So a vocabulary with peakier sounds really is quieter on average, as it would be on a real speaker.
- Each message gets one noise bank from a seed derived from its text, built from 16-second chunks. Every condition and every version hear the same crowd, music and echo for that message, even if one version's message is longer, so comparisons are paired and much tighter than two independent runs.
- Targets run in fresh (spawned) worker processes with their own directory first on the import path, so modules from two versions never mix.
- Each results file records the suite fingerprint (a hash of the suite files, `suite.py`, `channel.py`, `worker.py` and the pinned library versions) and the target's commit and file hash. `report.py` refuses to compare runs with different fingerprints.

## Changing the suite

Changing a phrase, a condition, `suite.py`, `channel.py`, `worker.py` or the library pins changes the fingerprint, and old results stop being comparable. Re-running a baseline is cheap (`--ref`), so fix bugs in place. Make a new suite directory (`v2`) when the content changes meaningfully, and delete the old one once nothing refers to it.

## CI

`.github/workflows/regression.yml` runs on pull requests and pushes to `main` that touch `research/`, `regression/` or the workflow (markdown-only changes are skipped). On a PR it runs the PR's language and the base branch's language, both with the PR's suite, and posts the paired report in the job summary and as one PR comment, updated on each push.

Results are cached by (runner image and Python version, suite fingerprint, `research/` tree). After a push to `main` has run, PRs on that base reuse its result instead of rerunning it. Caches unused for 7 days expire, and a PR that changes the suite always reruns both.

It never blocks a merge: it isn't a required check. It shows a red X only if the harness itself crashes. On fork PRs the comment step can't write, and the report is only in the job summary.

## Not in v1

- Simplification of phrases: not part of the system yet.
- Real phone-to-phone recordings.
- The JavaScript decoder: `tests/parity.js` already ties it to the Python reference.
- A note-level confusion matrix: inferring notes from chosen words would mostly map the lexicon's layout. `research/confusion3.py` measures note confusion with true note timing, using the current decoder's internals. The word confusion table marks which notes differ in each confused pair instead.
