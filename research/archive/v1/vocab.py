"""Condensed ("caveman") vocabulary for the chirp language, in frequency tiers.

Tier = how many syllables a word gets. Frequent words get short sounds (like Zipf's law in real languages).
Overflow from a tier spills to the next longer word length, which is also the growth path:
  1 syllable: 16 slots   2 syllables: ~58   3 syllables: ~370   4 syllables: ~2,000+
"""
import re

TIER1 = ["?", "!", "<sp>", "yes", "no", "me", "you", "here", "where", "go", "come", "now", "ok", "what", "wait", "help"]

DIGITS = list("0123456789")

TIER2 = """we they there when who why how meet see find look stop stay leave call need want have know
think like good bad more later soon minute hour left right near far front back food drink water toilet car
home phone friend lost ready thanks move dead""".split()

TIER3 = """he she it this that and or but if with for from sorry please hi bye maybe can get give take bring
hear tell say ask talk walk run sit stand dance sing eat play watch follow turn pass cross buy pay send start
end open closed full empty busy free big small long short high low new old same other happy sad fun scary safe
careful danger hungry thirsty tired cold hot fine sick hurt emergency police medic security info inside outside
behind between across around away side middle top bottom edge north south east west stage exit entrance gate
door bar tent table seat row section ticket shop line crowd show music building room floor stairs parking
street road corner bridge park field tree fence sign flag light tower sun rain shade station train bus ride
coffee beer wine pizza snack lunch dinner breakfast ice-cream money card picture battery signal baby kids mom
dad dog bag keys wallet jacket today tonight tomorrow morning afternoon evening night time early late again
also always never very really too only still almost all some many nothing something everyone someone toward first last next
before after because so then hurry slow fast quiet loud on-my-way be-right-back almost-there see-you-soon
sorry-late twenty thirty hundred half""".split()

LETTERS = list("abcdefghijklmnopqrstuvwxyz")

# Growth tier (4 syllables): not in the pilot, listed to show where the language goes next.
TIER4_PREVIEW = """burger fries tacos merch wristband elevator fountain statue bus-stop first-aid lost-and-found
headache injured charging wifi video glasses hat wallet ticket-booth vip backstage camping sunscreen""".split()

# Newspeak-style folding: many English words share one chirp word.
SYN = {
    "hello": "hi", "hey": "hi", "goodbye": "bye", "okay": "ok", "sure": "ok", "alright": "ok", "yeah": "yes",
    "yep": "yes", "nope": "no", "not": "no", "never": "never", "restroom": "toilet", "bathroom": "toilet",
    "mother": "mom", "father": "dad", "children": "kids", "kid": "kids", "great": "good", "awesome": "good",
    "nice": "good", "terrible": "bad", "awful": "bad", "large": "big", "little": "small", "cell": "phone",
    "taxi": "ride", "uber": "ride", "cab": "ride", "i": "me", "my": "me", "mine": "me", "myself": "me",
    "your": "you", "yours": "you", "us": "we", "our": "we", "them": "they", "their": "they", "him": "he",
    "his": "he", "her": "she", "its": "it", "thank": "thanks", "thx": "thanks", "towards": "toward",
    "afterwards": "after", "dangerous": "danger", "quickly": "fast", "quick": "fast", "slowly": "slow",
    "everybody": "everyone", "somebody": "someone", "nobody": "no", "bar": "bar", "drinks": "drink",
    "cannot": "no", "gonna": "go", "wanna": "want", "gotta": "need", "must": "need", "should": "need",
    "by": "near", "next": "next", "anything": "something", "anyone": "someone", "dying": "dead", "die": "dead",
    "died": "dead", "moving": "move", "could": "can", "might": "maybe", "perhaps": "maybe", "lot": "many", "lots": "many", "much": "many",
}
CONTRACTIONS = {
    "i'm": "me", "i'll": "me", "i've": "me have", "i'd": "me", "you're": "you", "you'll": "you", "we're": "we",
    "we'll": "we", "they're": "they", "it's": "it", "that's": "that", "let's": "we", "where's": "where",
    "what's": "what", "who's": "who", "don't": "no", "can't": "no", "won't": "no", "isn't": "no",
    "aren't": "no", "doesn't": "no", "didn't": "no", "wasn't": "no", "couldn't": "no",
}
IRREGULAR = {
    "went": "go", "gone": "go", "going": "go", "goes": "go", "came": "come", "coming": "come", "saw": "see",
    "seen": "see", "found": "find", "got": "get", "gave": "give", "took": "take", "brought": "bring",
    "told": "tell", "said": "say", "ran": "run", "ate": "eat", "bought": "buy", "paid": "pay", "sent": "send",
    "heard": "hear", "sat": "sit", "stood": "stand", "met": "meet", "thought": "think", "knew": "know",
    "people": "everyone", "feet": "far",
}
# Dropped entirely: meaning survives without them.
DROP = set("""a an the is are am be was were been being to of at in on do does did will would shall just um uh
really""".split()) - {"really"}
PHRASES = [("on my way", "on-my-way"), ("be right back", "be-right-back"), ("almost there", "almost-there"),
           ("see you soon", "see-you-soon"), ("ice cream", "ice-cream"), ("sorry i'm late", "sorry-late"),
           ("running late", "sorry-late"), ("in front", "front")]

ALL_WORDS = set(TIER1 + DIGITS + TIER2 + TIER3 + LETTERS)


def lemma(w):
    if len(w) == 1 and w in SYN:  # "i" is the word me, not the letter i
        return SYN[w]
    if w in ALL_WORDS:
        return w
    if w in IRREGULAR:
        return IRREGULAR[w]
    if w in SYN:
        return SYN[w]
    for suf, add in (("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"), ("es", ""), ("s", ""), ("ly", "")):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            stem = w[: -len(suf)] + add
            if stem in ALL_WORDS:
                return stem
            if len(stem) > 2 and stem[-1] == stem[-2] and stem[:-1] in ALL_WORDS:  # stopped -> stop
                return stem[:-1]
            if stem in SYN:
                return SYN[stem]
    return None


def condense(text):
    """English -> list of chirp tokens (caveman English). Unknown words are spelled out."""
    t = " " + text.lower().replace("’", "'") + " "
    for a, b in PHRASES:
        t = re.sub(r"(?<![a-z'])" + re.escape(a) + r"(?![a-z'])", b, t)
    toks = []
    for m in re.finditer(r"[a-z0-9'\-]+|[?!.,]", t):
        w = m.group(0)
        if w in ",.?!":
            toks.append(w)
            continue
        if w in CONTRACTIONS:
            toks += CONTRACTIONS[w].split()
            continue
        if w in DROP:
            continue
        if w.isdigit():
            toks += list(w) + ["<sp>"]
            continue
        lw = lemma(w) or lemma(w.replace("'", ""))
        if lw and " " not in lw and lw not in ALL_WORDS:
            lw = None
        if lw and (len(lw) > 1 or not lw.isalpha()):
            toks.append(lw)
        else:
            w2 = re.sub(r"[^a-z0-9]", "", w)
            if w2:
                toks += list(w2) + ["<sp>"]
    # tidy: no <sp> before punctuation/end; collapse repeated "me me"; no leading/trailing pauses
    out = []
    for i, tk in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if tk == "<sp>" and (nxt is None or not (len(nxt) == 1 and nxt.isalnum())):
            continue
        if out and tk == out[-1] and tk in ("me", "you", "we", "no"):
            continue
        if tk in ",." and (not out or out[-1] in ",."):
            continue
        out.append(tk)
    while out and out[-1] in ",.":
        out.pop()
    return out


if __name__ == "__main__":
    print(len(TIER1), len(TIER2) + 10, len(TIER3), "letters", len(LETTERS))
    for s in ["Meet me at the north gate in 10 minutes", "I'm by the stage, on the left", "Where are you?",
              "I'll find you. Don't move!", "We're going to get some food, want anything?", "My phone is dying",
              "Is Zoltan at the Ferris wheel?", "Running late, see you soon", "The kids went to the bathroom"]:
        print(f"{s!r:52} -> {' '.join(condense(s))}")
