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


class Confusion:
    """Word confusions over the noisy conditions, from aligning heard words against true words."""

    def __init__(self, run):
        self.run = run
        self.seen, self.pairs = {}, {}  # seen: true word -> occurrences; pairs: (true, heard or None) -> count
        for m in run.msgs:
            want = [t for t in m["toks"] if t not in (",", ".")]
            for c in run.noisy:
                for t in want:
                    self.seen[t] = self.seen.get(t, 0) + 1
                for t, h in m["trials"][c]["errors"]:
                    if t is not None:
                        self.pairs[(t, h)] = self.pairs.get((t, h), 0) + 1

    def wrong(self, t):
        return sum(n for (a, _), n in self.pairs.items() if a == t)

    def sound(self, t, other=None, md=False):
        """A word's notes, with the notes that differ from `other` (same length) marked."""
        if t is None:
            return ""
        ns = self.run.lex.get(t, {}).get("sound", ["?"])
        os_ = self.run.lex.get(other, {}).get("sound") if other else None
        if os_ and len(os_) == len(ns):
            ns = [(f"**{n}**" if md else f"[{n}]") if n != o else n for n, o in zip(ns, os_)]
        return " · ".join(ns)

    def top_pairs(self, k):
        return sorted(((n, t, h) for (t, h), n in self.pairs.items()), key=lambda x: (-x[0], x[1], str(x[2])))[:k]

    def top_words(self, k):
        return sorted(self.seen, key=lambda t: (-self.wrong(t), t))[:k]

    def matrix(self, rows):
        """Columns: the row words, then what they were most often heard as, then other words and missed."""
        cols = list(rows)
        extra = {}
        for (t, h), n in self.pairs.items():
            if t in rows and h is not None and h not in cols:
                extra[h] = extra.get(h, 0) + n
        cols += sorted(extra, key=lambda h: -extra[h])[:max(0, 14 - len(cols))]
        grid = []
        for t in rows:
            n = self.seen.get(t, 0)
            row = [(n - self.wrong(t)) if c == t else self.pairs.get((t, c), 0) for c in cols]
            other = sum(v for (a, h), v in self.pairs.items() if a == t and h is not None and h not in cols)
            grid.append((t, n, row + [other, self.pairs.get((t, None), 0)]))
        return cols + ["other", "missed"], grid


def confusion_section(run, base, md, words, top):
    C = Confusion(run)
    Cb = Confusion(base) if base else None
    out = ["### Word confusions" if md else "Word confusions (noisy conditions pooled, all messages)", ""]
    rows = []
    for n, t, h in C.top_pairs(15):
        row = [t, h or "(missed)", str(n), pct(n / C.seen[t], 1)]
        if Cb:
            row.append(str(Cb.pairs.get((t, h), 0)))
        row += [C.sound(t, h, md), C.sound(h, t, md)]
        rows.append(row)
    out += [table(rows, ["word", "heard as", "times", "of its uses"] + (["base times"] if Cb else []) + ["word's notes", "heard word's notes"], md), ""]
    out += ["Notes that differ between the two words are " + ("in bold." if md else "in [brackets]."), ""]
    sinks = {}
    for m in run.msgs:
        for c in run.noisy:
            for t, h in m["trials"][c]["errors"]:
                if h is not None:
                    sinks[h] = sinks.get(h, 0) + 1
    top_s = sorted(sinks.items(), key=lambda x: -x[1])[:6]
    out += ["Heard by mistake most often (in place of another word, or inserted): " +
            ", ".join(f"{h} {n} ({C.sound(h)})" for h, n in top_s) + ".", ""]
    sel = words or C.top_words(top)
    cols, grid = C.matrix(sel)
    rows = [[t, str(n)] + [(pct(v / n) if n and v else "·") for v in vals] for t, n, vals in grid]
    out += ["Heard as (share of each word's uses)" + ("" if words else f": the {len(sel)} most misheard words"), "",
            table(rows, ["word", "uses"] + cols, md), ""]
    if not words:
        out += ["Pick the words with --words, e.g. --words where,here,come,go.", ""]
    return out, (cols, grid)


def heatmap(path, run, cols, grid):
    """A self-contained HTML heat map of the same matrix."""
    import html
    cells = []
    for t, n, vals in grid:
        tds = "".join(
            f'<td style="background:rgba({"40,120,60" if c == t else "200,60,40"},{(v / n if n else 0) ** 0.5:.2f})" '
            f'title="{html.escape(t)} heard as {html.escape(c)}: {v}/{n}">{round(100 * v / n) if n and v else ""}</td>'
            for c, v in zip(cols, vals))
        cells.append(f'<tr><th title="{html.escape(" · ".join(run.lex.get(t, {}).get("sound", [])))}">{html.escape(t)}</th>{tds}</tr>')
    head = "".join(f'<th title="{html.escape(" · ".join(run.lex.get(c, {}).get("sound", [])))}"><div>{html.escape(c)}</div></th>' for c in cols)
    open(path, "w").write(f"""<!DOCTYPE html><meta charset="utf-8"><title>Word confusions: {html.escape(run.label)}</title>
<style>body{{font:13px system-ui;margin:24px}}table{{border-collapse:collapse}}td,th{{border:1px solid #ddd;padding:3px 6px;text-align:center}}
thead th div{{writing-mode:vertical-rl;transform:rotate(180deg)}}tbody th{{text-align:right}}</style>
<h1>Word confusions: {html.escape(run.label)}</h1><p>Share of each word's uses (rows) heard as each word (columns), noisy conditions pooled.
Green is heard right. Hover a word for its notes.</p>
<table><thead><tr><th></th>{head}</tr></thead><tbody>{"".join(cells)}</tbody></table>""")


def report(runs, md, phrases_only, words=None, top=10, html_path=None):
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
    if md:
        out += ["<details><summary>Diagnostics: errors by sound, word confusions</summary>", ""]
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
                    for t in (e[0] for e in m["trials"][c]["errors"] if e[0]):
                        if t in r.lex:
                            err[keyf(t)] = err.get(keyf(t), 0) + 1
            rows = [[k, str(tot[k] // len(r.noisy)), pct(err.get(k, 0) / tot[k], 1)] for k in sorted(tot)]
            out += [table(rows, [title_, "words", "misheard"], md), ""]
        out += ["A diagnostic: notes, tiers and lexicon neighbors are confounded, so read these as hints, not causes.", ""]

    conf, (cols, grid) = confusion_section(r, runs[0] if paired else None, md, words, top)
    out += conf + (["</details>"] if md else [])
    if html_path:
        heatmap(html_path, r, cols, grid)
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--phrases-only", action="store_true", help="leave out the random-word messages")
    ap.add_argument("--words", help="comma-separated words for the confusion matrix (default: the most misheard)")
    ap.add_argument("--top", type=int, default=10, help="how many of the most misheard words to show (default 10)")
    ap.add_argument("--html", help="also write the confusion matrix as an HTML heat map to this path")
    a = ap.parse_args()
    if len(a.results) > 2:
        sys.exit("give one results file, or two to compare")
    words = [w.strip() for w in a.words.split(",")] if a.words else None
    print(report([Run(p) for p in a.results], a.markdown, a.phrases_only, words, a.top, a.html))


if __name__ == "__main__":
    main()
