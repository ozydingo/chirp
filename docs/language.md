# The Chirp language (v1.3)

## Glossary
- **Note** (or phoneme): one sound unit, either short (75 ms) or long (150 ms).
- **Pitch level:** A–D = 1.5, 2.2, 3.3 and 4.8 kHz.
- **Contour:** the shape of a note's pitch. Flat, rise, fall, **arch** (up then down within one note) or **dip** (down then up).
- **Texture:** something laid over a long note's contour.
  - **Smooth:** a clean whistle.
  - **Warble:** the pitch wobbles at 15 Hz. Flat notes only.
  - **Pulse:** loudness switches on and off 50 times a second, with soft edges. Somewhere between a sine and a square flutter.
- **Click train:** pitchless 4 ms bursts of band-limited noise (1.5–7 kHz). A word's clicks are steady, speeding up or slowing down. That rhythm is flavor only: all click trains count as one note type.
- **Pluck:** every whistled note starts with a 6 ms attack, then fades to 55% loudness, so note edges are audible.
- **Sound rules:** the rules for which notes may follow which (see below).
- **Pauses:** in-word (22 ms), between words (110 ms), comma (280 ms), stop (450 ms). Each play adds human-like jitter: ±12% on notes and ±20% on pauses.
- **Start chirp / sign-off chirp:** a "wheee-oo" sweep opens a message, and the reverse closes it.
- **Check word:** a final word carrying a 7-bit checksum of the message, so wrong decodes are flagged.

## Sound rules
1. A word opens with a smooth whistle.
2. Only a word's last note may be long.
3. Texture and click trains go only on that long last note, so there's time to hear them.
4. Warble goes only on flat notes. A wobble on a glide is muddy.
5. The pitch jumps at every note boundary. So an arch (one note, one attack) can't be confused with a rise then a fall (two notes, two attacks, a jump between). This echoes the Obligatory Contour Principle in phonology.
6. Any two words must differ by at least 2 steps. A contour step counts 1 per pitch level; a texture difference counts 1; length counts 1; whistle vs. clicks counts 4.

## Vocabulary
- **Condensed English.** Articles, "to be" and most prepositions are dropped, and tense is stripped. Pronouns fold together (I/me/my → *me*), and synonyms share one word, newspeak-style (bathroom/restroom → *toilet*). Unknown words are spelled out letter by letter.
- **Frequency tiers.** The most common words get the shortest sounds:
  - 1 note: 16 slots (? ! yes no me you here where go come now ok what wait help).
  - 2 notes: digits plus the top ~50 words.
  - 3 notes: the rest of the core list, plus letters and 128 check words.
  - 4 notes: the planned growth tier.
- **Building the lexicon.** Candidate words are generated from the sound rules, then picked greedily so every pair keeps the minimum distance. Click endings get a third of their fair share, because they're the hardest notes to hear.

## Decoder
1. Find the start and sign-off chirps with a two-half matched filter.
2. **Pitch:** read from a 512-sample (10.7 ms) spectrogram with a 2 ms hop. Each note shape is scored along its exact pitch path (including the warble wobble), relative to the other shapes.
3. **Texture:** read from a 2 ms loudness envelope in the 1.8–7 kHz band. It measures 50 Hz modulation (pulse), flicker (clicks and pulse), tonality (one peak vs. spread out) and loudness. A Gaussian classifier (`tex3.json`) turns these into smooth, pulse or clicks.
4. **Search:** find the most likely sequence of real words and pauses (comma and stop come from pause length), ending in a check word just before the sign-off chirp.

## History
- **v0:** fixed rhythm. 16 smooth glide syllables, Reed–Solomon error correction over GF(16). Very robust, but monotonous.
- **v1:** free timing, pauses, textures, sound rules, caveman vocabulary, search over real words.
- **v1.1:** 15 Hz warble; textured notes are always long.
- **v1.2:** arches and dips, click trains, pluck envelope, 7-bit check word.
- **v1.3:** two-resolution listening (pitch from 10 ms spectra, texture from a 2 ms envelope). Clicks became one note type made of noise bursts, and pulse and warble now carry meaning.
