# Research harness

Python 3 with `numpy` and `scipy`. Run scripts from this folder.

| Script | What it does |
|---|---|
| `v3.py` | The language, v1.3. `python3 v3.py` prints vocabulary stats. Exposes `text_to_tokens`, `tokens_to_seq`, `synth`, `decode`, `LEX`, `CHECKS`. |
| `vocab.py` | Condensed English (`condense(text)`), word tiers, synonym folding. `python3 vocab.py` shows examples. |
| `train3.py` | Retrains the texture classifier (smooth / pulse / clicks) and writes `tex3.json`. Rerun after changing notes or the channel. |
| `eval3.py N` | Message and word accuracy over N messages per condition. `eval3.py N quick` runs three conditions only. |
| `confusion3.py SNR N` | Note confusion matrix and word errors by note type on N random 5-word messages. |
| `export3.py` | Writes `../web/data/v3data.json` and the parity test vectors in `../tests/vectors/`. |
| `noise.py` | The simulated channel: crowd babble, whistles, echo, speaker and mic band limits, drift, clipping. |
| `codec.py` | v0 codec. Still used for the start chirp and its sync. |

Environment knobs for experiments:
- `V2_TH`: syllable threshold.
- `V2_WC`: per-word cost.
- `V2_DECAY`: pluck decay.
- `V2_DIPTH`: gap detection.
- `V3_KC`, `V3_M0`: click evidence weight and margin.
- `V3_WT`: texture weight.
- `V3_TEXW`: texture's share of word distance.
- `V3_LEXSEED`: tie-break seed for building the lexicon (default 11). Other seeds give equally principled reshuffles of which word gets which sound.

The `V2_*` names are inherited from v1.2 and still apply.

`archive/` holds frozen, self-contained snapshots of v0, v1 and v1.2.
