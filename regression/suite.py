"""Suite definition: reading a suite directory, drawing its random-word messages, and its fingerprint.
Fingerprinted along with channel.py and worker.py: anything here that changes a message changes the suite."""
import glob, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def digest(paths, base=ROOT):
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda p: os.path.relpath(p, base)):
        h.update(os.path.relpath(p, base).encode()); h.update(open(p, "rb").read())
    return h.hexdigest()[:16]


def load_suite(name):
    d = os.path.join(HERE, "suites", name)
    if not os.path.isdir(d):
        sys.exit(f"no suite {name!r} in {os.path.join(HERE, 'suites')}")
    spec = json.load(open(os.path.join(d, "suite.json")))
    phrases, group = [], None
    for line in open(os.path.join(d, "phrases.txt")):
        line = line.strip()
        if line.startswith("## "):
            group = line[3:].strip()
        elif line and not line.startswith("#"):
            phrases.append((group, line))
    # the suite's identity: its files, the code that draws messages (this file), plays the channel and scores, and the pinned libraries
    files = glob.glob(os.path.join(d, "*")) + [os.path.join(HERE, f) for f in ("suite.py", "channel.py", "worker.py", "requirements.txt")]
    return spec, phrases, digest(files)


def random_messages(suite, lex, spec):
    """Balanced draw: every lexicon word appears `repeats` times, in seeded random order, k words per message."""
    rng = np.random.default_rng(seed(suite, "random-words"))
    toks = sorted(t for t in lex if t != "<sp>")  # <sp> only ends spelled words
    seq = np.concatenate([rng.permutation(toks) for _ in range(spec["repeats"])]).tolist()
    k = spec["words_per_message"]
    return [seq[i:i + k] for i in range(0, len(seq), k)]
