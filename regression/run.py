#!/usr/bin/env python3
"""Run a named regression suite against one version of the language and write a results JSON.

  python3 regression/run.py v1                          # working tree: research/
  python3 regression/run.py v1 --target research/archive/v1_2
  python3 regression/run.py v1 --ref main               # research/ as of a git ref
  python3 regression/run.py v1 --quick                  # a quarter of the messages; not comparable to full runs
Then: python3 regression/report.py <results.json> [<other results.json>]
"""
import argparse, glob, hashlib, io, json, multiprocessing as mp, os, re, subprocess, sys, tarfile, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], check=True, capture_output=True).stdout


def checkout_ref(ref):
    """Extract research/ at a git ref into a cache directory keyed by its tree hash."""
    tree = git("rev-parse", f"{ref}:research").decode().strip()
    d = os.path.join(HERE, ".cache", tree)
    if not os.path.isdir(os.path.join(d, "research")):
        tmp = tempfile.mkdtemp(dir=os.path.join(HERE, ".cache") if os.path.isdir(os.path.join(HERE, ".cache")) else None)
        tarfile.open(fileobj=io.BytesIO(git("archive", ref, "research"))).extractall(tmp, filter="data")
        os.makedirs(os.path.dirname(d), exist_ok=True)
        os.rename(tmp, d)  # atomic: an interrupted extraction never looks complete
    return os.path.join(d, "research"), git("rev-parse", ref).decode().strip()


def find_module(d):
    """The language module in a research directory: the one vN.py that defines decode()."""
    mods = [os.path.basename(p)[:-3] for p in glob.glob(os.path.join(d, "v[0-9]*.py"))
            if re.search(r"^def decode\(", open(p).read(), re.M)]
    if len(mods) != 1:
        sys.exit(f"expected one vN.py with decode() in {d}, found {mods or 'none'}; pass --module")
    return mods[0]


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
    # the suite's identity: its files, the code that draws messages, plays the channel and scores, and the pinned libraries
    files = glob.glob(os.path.join(d, "*")) + [os.path.join(HERE, f) for f in ("channel.py", "worker.py", "run.py", "requirements.txt")]
    return spec, phrases, digest(files)


def random_messages(suite, lex, spec):
    """Balanced draw: every lexicon word appears `repeats` times, in seeded random order, k words per message."""
    import worker
    rng = np.random.default_rng(worker.seed(suite, "random-words"))
    toks = sorted(lex)
    seq = np.concatenate([rng.permutation(toks) for _ in range(spec["repeats"])]).tolist()
    k = spec["words_per_message"]
    return [seq[i:i + k] for i in range(0, len(seq), k)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--target", help="a research directory (default: research/)")
    g.add_argument("--ref", help="a git ref; its research/ is extracted and run")
    ap.add_argument("--module", help="language module name, if the directory has several vN.py")
    ap.add_argument("--quick", action="store_true", help="every 4th message only; marked non-comparable with full runs")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    ap.add_argument("-o", "--out", help="results file (default: regression/results/<suite>-<label>.json)")
    ap.add_argument("--label", help="name for this run in reports (default: ref, or the directory)")
    ap.add_argument("--fingerprint", action="store_true", help="print the suite's fingerprint and exit")
    a = ap.parse_args()

    spec, phrases, suite_fp = load_suite(a.suite)
    if a.fingerprint:
        return print(suite_fp)
    sha = None
    if a.ref:
        target, sha = checkout_ref(a.ref)
    else:
        target = os.path.abspath(a.target or os.path.join(ROOT, "research"))
    module = a.module or find_module(target)
    label = a.label or a.ref or os.path.relpath(target, ROOT)
    conds = spec["conditions"]

    sys.path.insert(0, HERE)
    ctx = mp.get_context("spawn")  # fresh interpreters: no module from another version can leak in
    with ctx.Pool(a.jobs, initializer=_init, initargs=(target, module, conds)) as pool:
        lex = pool.apply(_lexicon)
        msgs = [dict(suite=a.suite, group=g, key=t, text=t) for g, t in phrases]
        rnd = random_messages(a.suite, lex, spec["random_words"])
        msgs += [dict(suite=a.suite, group="random-words", key=i, toks=m) for i, m in enumerate(rnd)]
        if a.quick:
            msgs = msgs[::spec["quick_every"]]
        t0, results = time.time(), []
        for i, r in enumerate(pool.imap_unordered(_run, msgs)):
            results.append(r)
            if sys.stderr.isatty() or (i + 1) % 25 == 0:
                print(f"\r{i + 1}/{len(msgs)} messages, {time.time() - t0:.0f} s", end="" if sys.stderr.isatty() else "\n",
                      file=sys.stderr, flush=True)
        print(file=sys.stderr)
    order = {(m["group"], str(m["key"])): i for i, m in enumerate(msgs)}
    results.sort(key=lambda r: order[(r["group"], str(r["key"]))])

    dirty = None
    if not a.ref:
        try:
            dirty = bool(git("status", "--porcelain", "--", target).strip())
            sha = git("rev-parse", "HEAD").decode().strip()
        except subprocess.CalledProcessError:
            pass
    out = dict(
        suite=a.suite, suite_fingerprint=suite_fp, quick=a.quick, label=label, module=module,
        target=dict(dir=os.path.relpath(target, ROOT), commit=sha, uncommitted_changes=dirty,
                    fingerprint=digest(glob.glob(os.path.join(target, "*.py")) + glob.glob(os.path.join(target, "*.json")), target)),
        conditions=conds, headline_excludes=spec["headline_excludes"], snr50_conditions=spec["snr50_conditions"],
        lexicon=lex, messages=results, seconds=round(time.time() - t0),
    )
    path = a.out or os.path.join(HERE, "results", f"{a.suite}-{re.sub(r'[^A-Za-z0-9_.-]+', '_', label)}{'-quick' if a.quick else ''}.json")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(out, open(path, "w"), separators=(",", ":"))
    print(path)


def _init(target, module, conds):
    sys.path.insert(1, HERE)
    import worker
    worker.init(target, module, conds)


def _lexicon():
    import worker
    return worker.lexicon()


def _run(msg):
    import worker
    return worker.run_message(msg)


if __name__ == "__main__":
    main()
