#!/usr/bin/env python3
"""Tables from regression results. One file: that run's results. Two files: base vs head, paired.

  python3 regression/report.py results/v1-research.json
  python3 regression/report.py base.json head.json [--markdown]

Intervals are 95%, from a bootstrap that resamples messages (all conditions of a message move together).
In a comparison both runs heard the same noise per message, so differences are paired; the ▲/▼ markers come from a
permutation test that swaps base and head within messages.
"""
import argparse, json, sys
import numpy as np

B = 2000
RANDOM = "random-words"


class Run:
    def __init__(self, path):
        d = json.load(open(path))
        self.d, self.path = d, path
        self.label = d["label"]
        self.conds = [c["name"] for c in d["conditions"]]
        self.noisy = [c for c in self.conds if c not in d["headline_excludes"]]
        self.msgs = d["messages"]
        self.keys = [(m["group"], str(m["key"])) for m in self.msgs]
        self.groups = list(dict.fromkeys(m["group"] for m in self.msgs))
        self.lex = d["lexicon"]
        self.snrs = {c["name"]: c.get("snr") for c in d["conditions"]}

    def sel(self, group=None, phrases=None):
        """Indices of messages: one group, or all phrasebook groups (phrases=True), or random words (False)."""
        return np.array([i for i, m in enumerate(self.msgs)
                         if (group is None or m["group"] == group) and
                         (phrases is None or (m["group"] != RANDOM) == phrases)], int)

    def per_msg(self, what, conds):
        """Numerator and denominator per message, summed over conditions."""
        num, den = [], []
        for m in self.msgs:
            n = len([t for t in m["toks"] if t not in (",", ".")])
            ts = [m["trials"][c] for c in conds]
            if what == "acc":
                num.append(sum(t["exact"] for t in ts)); den.append(len(ts))
            elif what == "wer":  # capped per message: a garbage decode counts as all wrong, not more, so floor conditions don't dominate
                num.append(sum(min(t["edits"], n) for t in ts)); den.append(n * len(ts))
            elif what == "check":
                num.append(sum(t["ok"] for t in ts)); den.append(len(ts))
            elif what == "pause":  # pause errors among messages whose words were right
                num.append(sum(t["exact"] and not t["pauses_ok"] for t in ts)); den.append(sum(t["exact"] for t in ts))
        return np.array(num, float), np.array(den, float)


def weights(n, rng):
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(float)


def ratio(num, den, W=None):
    s = num.sum() / max(den.sum(), 1e-9)
    if W is None:
        return s, None
    bs = (W @ num) / np.maximum(W @ den, 1e-9)
    return s, np.percentile(bs, [2.5, 97.5])


def snr50(run, idx):
    """Crowd SNR at which half the messages decode exactly: a logistic fit over the crowd ladder."""
    from scipy.optimize import minimize
    cs = [c for c in run.d["snr50_conditions"]]
    x = np.array([run.snrs[c] for c in cs], float)
    k = np.array([sum(run.msgs[i]["trials"][c]["exact"] for i in idx) for c in cs], float)
    n = len(idx)

    def nll(p):
        q = np.clip(1 / (1 + np.exp(-(x - p[0]) / max(p[1], 0.3))), 1e-6, 1 - 1e-6)
        return -(k * np.log(q) + (n - k) * np.log(1 - q)).sum()
    acc = k / max(n, 1)
    if acc.min() > 0.5:
        return f"below {x.min():+.0f} dB"
    if acc.max() < 0.5:
        return f"above {x.max():+.0f} dB"
    res = minimize(nll, [float(np.median(x)), 3.0], method="Nelder-Mead")
    return float(np.clip(res.x[0], x.min(), x.max()))


def table(rows, header, md):
    if md:
        out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
        out += ["| " + " | ".join(r) + " |" for r in rows]
    else:
        w = [max(len(str(r[i])) for r in rows + [header]) for i in range(len(header))]
        out = ["  ".join(str(h).ljust(w[i]) if i == 0 else str(h).rjust(w[i]) for i, h in enumerate(header))]
        out += ["  ".join(str(c).ljust(w[i]) if i == 0 else str(c).rjust(w[i]) for i, c in enumerate(r)) for r in rows]
    return "\n".join(out)


def pct(v, d=0):
    return f"{100 * v:.{d}f}%"


class Single:
    def __init__(self, run):
        self.dropped = 0
        self.r = run
        self.rng = np.random.default_rng(0)

    def cell(self, what, idx, conds, ci=False, better=+1, alpha=None):
        num, den = self.r.per_msg(what, conds)
        W = weights(len(idx), self.rng) if ci else None
        s, iv = ratio(num[idx], den[idx], W)
        return pct(s) + (f" ({100 * iv[0]:.0f}–{100 * iv[1]:.0f})" if ci else "")


class Paired:
    """Base vs head on the same messages: each cell is head's value and the change from base."""

    def __init__(self, a, b):
        common = set(a.keys) & set(b.keys)
        self.dropped = len(set(a.keys) ^ set(b.keys))
        for x in (a, b):  # random-word message count follows lexicon size; compare the messages both runs have
            keep = [i for i, k in enumerate(x.keys) if k in common]
            x.msgs = [x.msgs[i] for i in keep]; x.keys = [x.keys[i] for i in keep]
        b.msgs = [b.msgs[b.keys.index(k)] for k in a.keys]; b.keys = list(a.keys)
        self.a, self.r = a, b
        self.rng = np.random.default_rng(0)

    def cell(self, what, idx, conds, ci=True, better=+1, alpha=0.05):
        """Marker from a sign-flip permutation test: swap base and head within random messages. Exact for sparse
        changes (4 of 4 messages improving gives p = 0.125, not a mark), which a bootstrap is not."""
        na, da = self.a.per_msg(what, conds)
        nb, db = self.r.per_msg(what, conds)
        na, da, nb, db = na[idx], da[idx], nb[idx], db[idx]
        sa, sb = ratio(na, da)[0], ratio(nb, db)[0]
        diff = (na != nb) | (da != db)
        mark = ""
        if diff.any():
            F = self.rng.random((B, len(idx))) < 0.5
            pa = np.where(F, nb, na) @ np.ones(len(idx)), np.where(F, db, da) @ np.ones(len(idx))
            pb = np.where(F, na, nb) @ np.ones(len(idx)), np.where(F, da, db) @ np.ones(len(idx))
            perm = pb[0] / np.maximum(pb[1], 1e-9) - pa[0] / np.maximum(pa[1], 1e-9)
            p = (1 + np.sum(np.abs(perm) >= abs(sb - sa) - 1e-12)) / (B + 1)
            if p < alpha:
                mark = " ▲" if (sb - sa) * better > 0 else " ▼"
        return f"{pct(sb)} ({100 * (sb - sa):+.1f}{mark})"


def report(runs, md, phrases_only):
    r = runs[-1]
    paired = len(runs) == 2
    if paired:
        a = runs[0]
        for f in ("suite", "suite_fingerprint", "quick"):
            if a.d[f] != r.d[f]:
                sys.exit(f"can't compare: {f} differs ({a.d[f]} vs {r.d[f]}). Re-run both with the same suite.")
    if phrases_only:
        for x in runs:
            keep = [i for i, m in enumerate(x.msgs) if m["group"] != RANDOM]
            x.msgs = [x.msgs[i] for i in keep]; x.keys = [x.keys[i] for i in keep]
            x.groups = [g for g in x.groups if g != RANDOM]
    S = Paired(runs[0], r) if paired else Single(r)
    if S.dropped:
        out_note = f"{S.dropped} messages are in only one run (the lexicon size changed) and are left out."
    else:
        out_note = None
    P, R = r.sel(phrases=True), r.sel(phrases=False)
    out = []
    title = f"{runs[0].label} → {r.label}" if paired else r.label
    t = r.d["target"]
    out.append(f"{'## ' if md else ''}Regression suite {r.d['suite']}: {title}{' (quick: not comparable to full runs)' if r.d['quick'] else ''}")
    out.append(f"target {t['dir']} ({r.d['module']}) at {(t['commit'] or '?')[:9]}"
               f"{' + uncommitted changes' if t['uncommitted_changes'] else ''}; suite fingerprint {r.d['suite_fingerprint']}")
    out.append("")
    if paired:
        out.append("Cells show head's value and the change from base, in points. ▲ (better) or ▼ (worse) marks a change unlikely "
                   "to be noise: a paired permutation test at p < 0.05 for the headline, and p < 0.01 in the larger tables below. "
                   "Unmarked changes are within noise.")
    if out_note:
        out.append(out_note)
    out.append("Scores are a measuring stick, not the goal: they mix vocabulary quality with how well this decoder suits it.")
    out.append("")

    # headline
    rows = [["Phrasebook messages exactly right (noisy conditions)", S.cell("acc", P, r.noisy, True)],
            ["Phrasebook word error rate (noisy conditions)", S.cell("wer", P, r.noisy, True, better=-1)]]
    if len(R):
        rows.append(["Random-word error rate (noisy conditions)", S.cell("wer", R, r.noisy, True, better=-1)])
    s50 = snr50(r, P)
    fmt = lambda v: v if isinstance(v, str) else f"{v:+.1f} dB"
    base50 = snr50(runs[0], P) if paired else None
    rows.append(["Crowd level where half of phrases get through (lower is better)", fmt(s50) +
                 (f" (base {fmt(base50)})" if paired else "")])
    sec = np.mean([r.msgs[i]["seconds"] for i in P])
    rows.append(["Mean phrase length (seconds of audio)", f"{sec:.2f}" + (f" ({sec - np.mean([runs[0].msgs[i]['seconds'] for i in P]):+.2f})" if paired else "")])
    out += ["Headline" if not md else "### Headline", "", table(rows, ["", "value"], md), ""]

    # by condition
    rows = []
    def fa_count(x, c):
        ts = [m["trials"][c] for m in x.msgs]
        return f"{sum(t['ok'] and not t['exact'] for t in ts)}/{sum(not t['exact'] for t in ts)}"

    for c in r.conds:
        row = [c, S.cell("acc", P, [c], alpha=0.01), S.cell("wer", P, [c], better=-1, alpha=0.01)]
        if len(R):
            row.append(S.cell("wer", R, [c], better=-1, alpha=0.01))
        row += [S.cell("pause", P, [c], better=-1, alpha=0.01), S.cell("check", P, [c], alpha=0.01),
                (f"{fa_count(runs[0], c)} → " if paired else "") + fa_count(r, c)]
        rows.append(row)
    hdr = ["condition", "phrases exact", "phrase WER"] + (["random-word WER"] if len(R) else []) + ["pause errors", "check passed", "false accepts"]
    out += ["By condition" if not md else "### By condition", "", table(rows, hdr, md), "",
            "pause errors: a comma or stop wrong, among messages whose words were right.",
            "false accepts: check word passed but words wrong, out of wrong decodes, all messages. v1.3's 7-bit check passes a wrong decode by chance about 1 in 128.", ""]

    # by group, pooled over noisy conditions
    rows = []
    for g in r.groups:
        idx = r.sel(group=g)
        ms = [r.msgs[i] for i in idx]
        ntok = np.mean([len([t for t in m["toks"] if t not in (",", ".")]) for m in ms])
        letters = sum(m["letters"] for m in ms) / max(1, sum(len([t for t in m["toks"] if t not in (",", ".")]) for m in ms))
        rows.append([g, str(len(idx)), S.cell("acc", idx, r.noisy, alpha=0.01), S.cell("wer", idx, r.noisy, better=-1, alpha=0.01),
                     f"{ntok:.1f}", pct(letters), f"{np.mean([m['seconds'] for m in ms]):.2f}"])
    out += ["By group (noisy conditions pooled)" if not md else "### By group (noisy conditions pooled)", "",
            table(rows, ["group", "messages", "exact", "WER", "words/msg", "spelled", "seconds"], md), "",
            "words/msg, spelled (share of words spelled letter by letter) and seconds come from the vocabulary alone, no decoding.",
            "WER on phrases counts each version's own tokens, so it shifts when condensing changes; random-word WER doesn't.", ""]

    # random-word diagnostics
    if len(R):
        out += ["Random words: word errors by sound (noisy conditions pooled)" if not md else "### Random words: word errors by sound", ""]
        for title_, keyf in (("notes in word", lambda t: str(r.lex[t]["notes"])), ("last note", lambda t: r.lex[t]["last"])):
            tot, err = {}, {}
            for i in R:
                m = r.msgs[i]
                for c in r.noisy:
                    for t in m["toks"]:
                        if t in r.lex:
                            tot[keyf(t)] = tot.get(keyf(t), 0) + 1
                    for t in m["trials"][c]["missed"]:
                        if t in r.lex:
                            err[keyf(t)] = err.get(keyf(t), 0) + 1
            rows = [[k, str(tot[k] // len(r.noisy)), pct(err.get(k, 0) / tot[k], 1)] for k in sorted(tot)]
            out += [table(rows, [title_, "words", "misheard"], md), ""]
        out += ["A diagnostic: notes, tiers and lexicon neighbors are confounded, so read these as hints, not causes.", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--phrases-only", action="store_true", help="leave out the random-word messages")
    a = ap.parse_args()
    if len(a.results) > 2:
        sys.exit("give one results file, or two to compare")
    print(report([Run(p) for p in a.results], a.markdown, a.phrases_only))


if __name__ == "__main__":
    main()
