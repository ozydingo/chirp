# Regression suite: design (draft for review)

Ticket: AND-27.

## Position
The suite is a measuring stick, not a target. The decoder is primitive, like early ASR, so its scores mix two things: how good the vocabulary is, and how well this particular decoder happens to suit those sounds. Vocabulary decisions are still driven by ear and intuition. A vocabulary change that sounds better but scores a little worse can be the right change. Don't tune the vocabulary to the decoder.

## Problem
- The 12-sentence eval swings ~10 points on a vocabulary reshuffle; it can't tell versions apart.
- Eval code (`eval3.py`, `confusion3.py`) is tied to the current version's internals, so old and new versions can't be measured the same way.
- The channel (`noise.py`) lives next to the language and can drift with it, silently changing the test.
- No automatic report on PRs.

## System shape
A **suite** is a frozen, named bundle owned by `regression/`: a phrasebook, a set of channel conditions, seeds, trial counts and scoring. A **target** is the system under test: one language version (vocabulary, sound dictionary, synthesizer, decoder). Running a suite against a target gives one results JSON and a printed table.

```
 regression/suites/v1/            target (any version)
   phrases.txt  (groups)          research/v3.py  | archive/v1_2/v2.py | git ref
   suite.json   (conditions,      ─ text_to_tokens  (English -> tokens: vocabulary)
                 seeds, counts)   ─ LEX/CHECKS      (tokens -> sounds: sound dictionary)
 regression/channel.py (frozen)   ─ synth, decode
          │                                │
          └──────────► run.py ◄────────────┘
                         │ per trial: tokens -> synth -> channel(cond) -> decode -> score
                         ▼
                results/<name>.json  ──► report.py (tables)   compare.py A B (paired diff)
```

Interface:
```
python3 regression/run.py v1                         # working tree research/v3.py
python3 regression/run.py v1 --target archive/v1_2   # another version's module dir
python3 regression/run.py v1 --ref main              # research/ at a git ref
python3 regression/run.py v1 --lexicon <ref|file>    # swap only the sound dictionary (LEX/CHECKS)
python3 regression/run.py v1-quick                   # ~1/5 the trials, for local iteration
python3 regression/compare.py base.json head.json    # paired differences with confidence intervals
```

### Phrasebook (v1)
About 200 English phrases written for the festival/meetup use case, in groups: short (1–3 words), meetup and location, status and plans, questions, numbers and times, emergencies and help, long (10+ words), and names/places that must be spelled out. English is the input, so the vocabulary's condensing rules are part of what's tested. Plus a **random-words** group: 120 messages of 5 tokens drawn uniformly from the target's own lexicon (600 words), which exercises the whole sound dictionary rather than just frequent words.

### Conditions (v1)
| Name | What |
|---|---|
| clean | phone speaker + mic band limits, clock drift, clipping; no noise |
| crowd+10, crowd0, crowd-5, crowd-10 | 8-voice babble plus stray whistles at that SNR (today's channel) |
| room | crowd +10 dB in a reverberant room (diffuse tail, 0.2–0.9 s) |
| slapback | crowd +10 dB plus one discrete echo off a wall (80–250 ms, −2 to −8 dB) — **new** |
| music | 0 dB of synthetic festival music: melody, chords, bass, drums — tonal interference — **new** |
| far | distant phone: air-absorption low-pass, room tail, crowd 0 dB — **new** |

### Metrics
Per condition, per group, and overall:
- **Message accuracy**: decoded text exactly right. Wilson 95% interval.
- **Word error rate**: edit distance over tokens / true tokens. Bootstrap 95% interval over messages.
- **Check-word pass rate**, and **false accepts**: check passed but text wrong (the dangerous error).
- **Message length**: mean seconds of audio. A version can buy accuracy with longer sounds; this keeps that visible.
- **Note confusion (word-derived)**: for same-length word substitutions, compare the true and decoded words' notes position by position, by note category (flat, rise, fall, arch, dip, warble, X+pulse, clicks). Needs only the target's LEX, so it works on every version. Not the same as `confusion3.py`, which uses the decoder's internals and true timing.
- **Word errors by note type**: error rate of words containing each note category.

Headline: mean message accuracy and WER over all conditions except clean, printed first.

### Fairness and reproducibility
- The channel is a frozen copy in `regression/channel.py`; suite v1 always uses it, whatever the target's own `noise.py` says.
- Separate random streams: the synth's jitter is seeded per phrase; the channel noise per (phrase, condition). Noise is generated to a fixed 8 s bucket and cropped, so two versions whose messages fit the same bucket hear identical noise. That makes `compare.py`'s paired differences much tighter than independent runs.
- Each target runs in its own worker processes, so `v3`, `vocab`, `codec` modules from different versions never collide.

### CI
`.github/workflows/regression.yml` on pull requests: run suite v1 on the PR head and on the base branch in parallel, then compare. Posts the summary to the job summary and a single updated PR comment. Never blocks: not a required check, and the job exits 0 unless the harness itself crashes. On push to `main` it runs once and uploads the results as an artifact.

### Additions beyond the ask
slapback, music and far conditions; message length; false accepts; paired compare with intervals; `--lexicon` swap; `v1-quick`; running old versions (v1.2) as a baseline.

### Not in v1
Simplification of phrases (not a system feature yet). Real phone-to-phone recordings (V2). JS decoder (parity tests already tie it to Python).
