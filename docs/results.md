# Evaluation history

All results are simulated. The channel (`research/noise.py`) adds:
- 8-voice crowd babble with fricatives, plus interfering whistles;
- optional room echo (0.2–0.9 s, with the direct sound −8 to +8 dB relative to the echo);
- phone speaker and mic band limits;
- ±300 ppm clock drift and clipping.

Crowd loudness is measured across all frequencies. Most crowd energy sits below the chirp band.

## Whole message decoded correctly (12-sentence set, 24 messages per condition)

| Condition | v0 | v1 | v1.1 | v1.2 | v1.3 |
|---|---|---|---|---|---|
| Quiet | 100% | 100% | 100% | 100% | 100% |
| +10 dB | 100% | 92% | 100% | 92% | 79% |
| 0 dB | 100% | 88% | 100% | 83% | 75% |
| −5 dB | 96% | 58% | 83% | 54% | 58% |
| −10 dB | 92% | 21% | 17% | 33% | 17% |
| +10 dB with echo | — | 71% | 96% | 83% | 67% |

The 12-sentence set is too small. A vocabulary rebuild reassigns those words' sounds and can swing it by 10 points, so treat the random-word results below as the better comparison.

## Word errors on 600 random words (5 words per message)

| | v1.2 | v1.3 |
|---|---|---|
| 0 dB | 5.6% | 2.8% |
| −5 dB | 11% | 8.8% |

## Note confusion at a 0 dB crowd (true note timing given)

| Note | v1.2 heard right | v1.3 heard right | v1.3 main confusion |
|---|---|---|---|
| Flat | 85% | 79% | arch 5%, rise 5% |
| Rise | 95% | 95% | arch 3% |
| Fall | 92% | 92% | dip 4% |
| Arch | 89% | 92% | rise 4% |
| Dip | 92% | 92% | rise 4% |
| Warble | 97% | 91% | clicks 5% |
| Pulse (any contour) | not heard (decoder ignored it) | 67–100% | flat+pulse heard as flat 22%; dip+pulse heard as dip 21% |
| Clicks | 28–46% (three rates) | 74% (one type) | fall 14% |

Words containing clicks: 23% misheard in v1.2, 15% in v1.3. `docs/confusion-v1.2.html` is the original v1.2 heat map.

## Listening samples
- `audio/Warble_demo.mp3`: warble rates 8–45 Hz, trill, clicks, and a sample phrase.
- `audio/Warble_rates.mp3`: warble at 12/15/20/30 Hz on 75, 150 and 220 ms notes; deep warble; pulse at 12–50 Hz.
