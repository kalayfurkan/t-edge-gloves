"""DTW sign recognition on the recorded takes (recordings/<word>/*.csv from web/sign_recorder.html).

Every take is a template (1-NN):
    python tools\\dtw_sign.py eval                 # leave-one-out: each take vs all the others
    python tools\\dtw_sign.py test                 # newest take of each word (3rd+) vs the older takes
    python tools\\dtw_sign.py compare              # leave-one-out for several feature / weight variants
    python tools\\dtw_sign.py search               # grid over the cost weights (small data: overfits, read as a hint)
    python tools\\dtw_sign.py classify FILE.csv    # one take vs every recording

Fewer templates per word, side by side: all, medoid1, medoid2, dba1, dba2 (see dtw_core.py):
    python tools\\dtw_sign.py templates                     # each take vs templates built WITHOUT that take
    python tools\\dtw_sign.py templates --holdout session   # ... built without its whole calibration session
    python tools\\dtw_sign.py templates --holdout person    # ... built without that person's takes
    python tools\\dtw_sign.py split --templates "who!=fuat take=1,2" --queries "who=fuat"
                                                            # Fuat's takes vs templates from the 1st + 2nd takes

Take filters (--templates, --queries, --use), separated by spaces, all must hold:
    who=furkan,fuat   who!=fuat   word=yes,milk   word!=milk   date=20261220   date!=20261221
    take=1,2   take=-1   the n-th take of each word by recording time, counted among the takes that pass the
                         other filters (-1 = newest). Takes recorded without a name have who "?".

Options (all modes): --root recordings --fingers five|avg|ring|mid --orient aligned|raw --no-trim
                     --frames 100 --radius 15 --w-flex 1 --w-tilt 0 --w-orient 1 --w-acc 0.5 --json OUT
Template options:    --methods all,dba1,dba2,medoid1,medoid2 --outlier 2.5 --min-cluster 2 --split-ratio 1.3
                     --dba-iter 10 --who-default NAME (name for takes recorded without one)
Design and cost terms: see tools/dtw_core.py. Pure Python, no extra packages.
"""
import argparse
import itertools
import json
import pathlib
import re
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dtw_core as dc  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
METHOD_HELP = {"all": "every take is a template", "medoid1": "the most typical take of each word",
               "medoid2": "the most typical take of each of 2 groups", "dba1": "1 DTW average (DBA) per word",
               "dba2": "1 DTW average per group, 2 groups per word"}


# ------------------------------------------------------------------------------------------ results
def result_row(q, ranked, templates, template_takes):
    """One query against a set of templates. template_takes: the recordings the templates came from."""
    rank = next((r + 1 for r, (w, _, _) in enumerate(ranked) if w == q.word), None)
    own = next((s for w, s, _ in ranked if w == q.word), None)
    other = next(((w, s, n) for w, s, n in ranked if w != q.word), None)
    same_word = [t for t in template_takes if t.word == q.word]
    return {"take": q.name, "word": q.word, "who": q.person or "?",
            "pred": ranked[0][0] if ranked else None, "score": ranked[0][1] if ranked else None,
            "template": ranked[0][2] if ranked else None, "rank": rank, "own": own,
            "other_word": other[0] if other else None, "other": other[1] if other else None,
            # margin: distance to the nearest WRONG word / to the nearest RIGHT word (> 1 = correct)
            "margin": (other[1] / own) if (other and own) else None,
            "top3": [(w, round(s, 4)) for w, s, _ in ranked[:3]],
            "templates": len(templates), "words": len({t.word for t in templates}),
            "cross_session": bool(same_word) and all(t.session != q.session for t in same_word)}


def run_queries(cfg, cache, queries, templates, template_takes):
    rows = []
    for q in queries:
        tpl = [t for t in templates if not t.path or t.path != q.path]       # never compare a take with itself
        ranked = dc.rank_words([(t, cache.dist(q, t, cfg)) for t in tpl])
        rows.append(result_row(q, ranked, tpl, [t for t in template_takes if t.path != q.path]))
    return rows


def summarize(rows):
    rs = [r for r in rows if r["own"] is not None]               # skipped: no template of the query's word
    n, ok = len(rs), sum(r["pred"] == r["word"] for r in rs)
    margins = [r["margin"] for r in rs if r["margin"]]
    cross = [r for r in rs if r["cross_session"]]
    return {"n": n, "skipped": len(rows) - n, "correct": ok, "acc": ok / n if n else 0.0,
            "mean_rank": statistics.mean(r["rank"] for r in rs) if rs else 0.0,
            "median_margin": statistics.median(margins) if margins else 0.0,
            "min_margin": min(margins) if margins else 0.0,
            "cross_n": len(cross), "cross_ok": sum(r["pred"] == r["word"] for r in cross),
            "per_query": statistics.mean(r["templates"] for r in rs) if rs else 0.0,
            "per_word": statistics.mean(r["templates"] / r["words"] for r in rs if r["words"]) if rs else 0.0}


def print_results(res, title, cfg):
    print(f"\n{title}")
    print(f"config: {cfg.describe()}")
    w = max(len(r["take"]) for r in res) + 2
    print(f"{'take':{w}}{'true':12}{'predicted':12}{'':5}{'margin':>7}  {'rank':>4}  nearest wrong word")
    for r in res:
        if r["own"] is None:
            print(f"{r['take']:{w}}{r['word']:12}(no template of this word)")
            continue
        mark = "ok" if r["pred"] == r["word"] else "MISS"
        mg = f"{r['margin']:.2f}x" if r["margin"] else "-"
        print(f"{r['take']:{w}}{r['word']:12}{r['pred']:12}{mark:5}{mg:>7}  {r['rank']:>4}  "
              f"{r['other_word'] or '-'} ({r['other']:.4f} vs {r['own']:.4f})")
    s = summarize(res)
    print(f"\nAccuracy {s['correct']}/{s['n']} ({100 * s['acc']:.0f}%)   "
          f"other-calibration-session matches {s['cross_ok']}/{s['cross_n']}   "
          f"margin median {s['median_margin']:.2f}x, worst {s['min_margin']:.2f}x   mean rank {s['mean_rank']:.2f}")
    print("margin = distance to the nearest WRONG word / distance to the nearest RIGHT word; above 1 = correct.")
    errs = [r for r in res if r["own"] is not None and r["pred"] != r["word"]]
    if errs:
        print("Confusions: " + ", ".join(f"{r['word']} -> {r['pred']}" for r in errs))
    return s


def finger_summary(cache, cfg, queries, templates):
    """Same queries with each middle+ring source, to compare them."""
    print("\nFinger sets, same queries:")
    rows = []
    for fs in dc.FINGER_SETS:
        s = summarize(run_queries(dc.with_(cfg, fingers=fs), cache, queries, templates, templates))
        label = {"five": "five sensors", "avg": "avg (middle+ring)", "ring": "ring only", "mid": "middle only"}[fs]
        print(f"   {label:20}{s['correct']:>3}/{s['n']:<3} margin median {s['median_margin']:.2f}x, worst {s['min_margin']:.2f}x")
        rows.append({"fingers": fs, **s})
    return rows


# -------------------------------------------------------------------------------------- selection
FILTER_RE = re.compile(r"(who|word|date|take)(!=|=)(.*)")


def select(takes, spec):
    """Indices of the takes matching a filter string (see the module docstring)."""
    idx, take_sel = list(range(len(takes))), None
    for tok in (spec or "").split():
        m = FILTER_RE.fullmatch(tok)
        if not m:
            raise SystemExit(f"bad filter '{tok}': use who=, word=, date=, take= (or != for who / word / date)")
        key, op, val = m.groups()
        vals = [v.strip().lower() for v in val.split(",") if v.strip()]
        if key == "take":
            if op != "=":
                raise SystemExit("take= only (e.g. take=1,2 or take=-1)")
            take_sel = [int(v) for v in vals]
            continue
        get = {"who": lambda t: (t.person or "?").lower(), "word": lambda t: t.word.lower(),
               "date": lambda t: t.stamp[:8]}[key]
        idx = [i for i in idx if (get(takes[i]) in vals) == (op == "=")]
    if take_sel is not None:
        by_word = {}
        for i in idx:                                            # takes are sorted by (word, time)
            by_word.setdefault(takes[i].word, []).append(i)
        keep = {ix[n - 1] if n > 0 else ix[n] for ix in by_word.values() for n in take_sel if -len(ix) <= n <= len(ix) and n}
        idx = [i for i in idx if i in keep]
    return idx


def describe_set(takes):
    who, words = {}, {}
    for t in takes:
        who[t.person or "?"] = who.get(t.person or "?", 0) + 1
        words[t.word] = words.get(t.word, 0) + 1
    per = sorted(set(words.values()))
    per_s = f"{per[0]}" if len(per) == 1 else f"{per[0]}-{per[-1]}"
    return (f"{len(takes)} takes, {len(words)} words ({per_s} per word), who: "
            + ", ".join(f"{w} {n}" for w, n in sorted(who.items())))


# ------------------------------------------------------------------------------------ template runs
def run_methods(cfg, opts, cache, methods, folds):
    """folds: [(query takes, template takes)]. Templates are built per fold from its template takes only.
    -> ({method: rows}, {method: {word: build info}} of the first fold, {method: seconds})"""
    built, rows = {}, {m: [] for m in methods}
    infos, secs = {m: {} for m in methods}, {m: 0.0 for m in methods}
    for fi, (qs, ts) in enumerate(folds):
        by_word = {}
        for t in ts:
            by_word.setdefault(t.word, []).append(t)
        for m in methods:
            t0 = time.time()
            tpl = []
            for w in sorted(by_word):
                key = (m, w, tuple(t.path for t in by_word[w]))
                if key not in built:
                    built[key] = dc.build_word_templates(by_word[w], cfg, m, opts, cache)
                tpl += built[key][0]
                if fi == 0:
                    infos[m][w] = built[key][1]
            rows[m] += run_queries(cfg, cache, qs, tpl, ts)
            secs[m] += time.time() - t0
    return rows, infos, secs


def print_methods(rows, methods, secs):
    print(f"\n{'method':10}{'templates/word':>15}{'accuracy':>20}{'worst margin':>14}{'median margin':>15}"
          f"{'compared/query':>16}{'time':>8}   what it is")
    sums = {}
    for m in methods:
        s = sums[m] = summarize(rows[m])
        acc = f"{s['correct']}/{s['n']}" + (f" ({s['skipped']} skipped)" if s["skipped"] else "")
        print(f"{m:10}{s['per_word']:>15.1f}{acc:>20}{s['min_margin']:>13.2f}x{s['median_margin']:>14.2f}x"
              f"{s['per_query']:>16.0f}{secs[m]:>7.1f}s   {METHOD_HELP[m]}")
    ref = rows[methods[0]]
    if not ref:
        return sums
    w = max(len(r["take"]) for r in ref) + 2
    print(f"\n{'query':{w}}{'true':11}" + "".join(f"{m:>16}" for m in methods))
    for k, r0 in enumerate(ref):
        cells = []
        for m in methods:
            r = rows[m][k]
            if r["own"] is None:
                cells.append("no template")
            else:
                mark = "ok" if r["pred"] == r["word"] else r["pred"][:9]
                cells.append(f"{mark} {r['margin']:.2f}x" if r["margin"] else mark)
        print(f"{r0['take']:{w}}{r0['word']:11}" + "".join(f"{c:>16}" for c in cells))
    print("cell: ok (or the wrong word it picked) and the margin = nearest wrong word / nearest right word; above 1 = correct.")
    return sums


def print_build_infos(infos, methods):
    lines = []
    for m in methods:
        if m == "all" or not infos[m]:
            continue
        by_n, notes, dropped = {}, {}, []
        for w, inf in sorted(infos[m].items()):
            by_n.setdefault(len(inf["groups"]), []).append(w)
            if inf["note"]:
                notes.setdefault(inf["note"], []).append(w)
            dropped += inf["dropped"]
        parts = [f"{len(ws)} word{'s' if len(ws) != 1 else ''} with {n} template{'s' if n != 1 else ''}"
                 for n, ws in sorted(by_n.items(), reverse=True)]
        extra = [f"{note}: {', '.join(ws)}" for note, ws in notes.items()]
        if dropped:
            extra.append("outliers dropped: " + ", ".join(dropped))
        lines.append(f"  {m:8} " + "; ".join(parts) + (f"  ({' | '.join(extra)})" if extra else ""))
    if lines:
        print("\nHow the templates came out:")
        print("\n".join(lines))


# ----------------------------------------------------------------------------------------- commands
def cfg_from_args(a):
    return dc.Config(frames=a.frames, radius=a.radius, fingers=a.fingers, orient=a.orient, trim=not a.no_trim,
                     w_flex=a.w_flex, w_tilt=a.w_tilt, w_orient=a.w_orient, w_acc=a.w_acc)


def opts_from_args(a):
    return dc.TemplateOpts(outlier=a.outlier, min_cluster=a.min_cluster, split_ratio=a.split_ratio, dba_iter=a.dba_iter)


def methods_from_args(a):
    ms = [m.strip() for m in a.methods.split(",") if m.strip()]
    bad = [m for m in ms if m not in dc.METHODS]
    if bad:
        raise SystemExit(f"unknown method {', '.join(bad)}; use {', '.join(dc.METHODS)}")
    return ms


def load(a):
    root = pathlib.Path(a.root)
    if not root.is_absolute():
        root = ROOT / root
    takes = dc.load_recordings(root)
    if a.who_default:
        for t in takes:
            if not t.person:
                t.person = a.who_default
    words = sorted({t.word for t in takes})
    print(f"{len(takes)} takes, {len(words)} words from {root}")
    return takes


def cmd_eval(a):
    takes, cfg, cache = load(a), cfg_from_args(a), dc.Cache()
    t0 = time.time()
    res = run_queries(cfg, cache, takes, takes, takes)
    s = print_results(res, "Leave-one-out: every take against all other takes", cfg)
    fr = finger_summary(cache, cfg, takes, takes)
    print(f"({time.time() - t0:.1f} s)")
    return {"mode": "eval", "config": cfg.describe(), "summary": s, "results": res, "fingers": fr}


def cmd_test(a):
    takes, cfg, cache = load(a), cfg_from_args(a), dc.Cache()
    by_word = {}
    for i, t in enumerate(takes):
        by_word.setdefault(t.word, []).append(i)
    qi = [ix[-1] for w, ix in sorted(by_word.items()) if len(ix) >= a.min_takes]
    if not qi:
        print(f"No word has {a.min_takes} or more takes yet: record one more take of each word, then run this again.")
        return None
    queries = [takes[i] for i in qi]
    templates = [t for i, t in enumerate(takes) if i not in set(qi)]
    res = run_queries(cfg, cache, queries, templates, templates)
    s = print_results(res, f"Test: newest take of each word with >= {a.min_takes} takes, against the older takes only", cfg)
    fr = finger_summary(cache, cfg, queries, templates)
    skipped = [w for w, ix in sorted(by_word.items()) if len(ix) < a.min_takes]
    if skipped:
        print(f"Words with fewer than {a.min_takes} takes (templates only, not tested): {', '.join(skipped)}")
    return {"mode": "test", "config": cfg.describe(), "summary": s, "results": res, "fingers": fr}


VARIANTS = [
    ("default", {}),
    ("prework-like (5 fingers, u clipped 0..1, raw quat, no tilt, no trim, equal w)",
     dict(fingers="five", clip01=True, orient="raw", trim=False, w_flex=1, w_tilt=0, w_orient=1, w_acc=1)),
    ("fingers: one middle+ring (average)", dict(fingers="avg")),
    ("fingers: ring only", dict(fingers="ring")),
    ("fingers: middle only", dict(fingers="mid")),
    ("no trim", dict(trim=False)),
    ("u clipped 0..1", dict(clip01=True)),
    ("orientation: raw quaternion", dict(orient="raw")),
    ("with tilt (w_tilt 1)", dict(w_tilt=1)),
    ("without flex", dict(w_flex=0)),
    ("without orientation", dict(w_orient=0)),
    ("without acceleration", dict(w_acc=0)),
    ("flex only", dict(w_tilt=0, w_orient=0, w_acc=0)),
    ("radius 8", dict(radius=8)),
    ("radius 25", dict(radius=25)),
    ("frames 50, radius 8", dict(frames=50, radius=8)),
]


def cmd_compare(a):
    takes, base, cache = load(a), cfg_from_args(a), dc.Cache()
    print(f"\nLeave-one-out, {len(takes)} takes. Base: {base.describe()}")
    print(f"{'variant':78}{'acc':>8}{'margin med':>12}{'worst':>8}{'rank':>6}")
    rows = []
    for name, kw in VARIANTS:
        cfg = dc.with_(base, **kw)
        s = summarize(run_queries(cfg, cache, takes, takes, takes))
        rows.append({"variant": name, "config": cfg.describe(), **s})
        print(f"{name:78}{s['correct']:>4}/{s['n']:<3}{s['median_margin']:>11.2f}x{s['min_margin']:>7.2f}x{s['mean_rank']:>6.2f}")
    return {"mode": "compare", "rows": rows}


def cmd_search(a):
    takes, base, cache = load(a), cfg_from_args(a), dc.Cache()
    grid = [0, 0.5, 1, 2]
    rows = []
    for wt, wo, wa in itertools.product(grid, grid, grid):
        cfg = dc.with_(base, w_flex=1, w_tilt=wt, w_orient=wo, w_acc=wa)
        s = summarize(run_queries(cfg, cache, takes, takes, takes))
        rows.append((s["correct"], s["min_margin"], s["median_margin"], cfg))
    rows.sort(key=lambda r: (-r[0], -r[1], -r[2]))
    print(f"\nWeight search (w_flex = 1), leave-one-out on {len(takes)} takes. Top 15 by accuracy, then worst margin:")
    print(f"{'w_tilt':>7}{'w_orient':>9}{'w_acc':>7}{'acc':>8}{'worst':>8}{'median':>8}")
    for ok, mn, md, cfg in rows[:15]:
        print(f"{cfg.w_tilt:>7g}{cfg.w_orient:>9g}{cfg.w_acc:>7g}{ok:>5}/{len(takes):<2}{mn:>7.2f}x{md:>7.2f}x")
    print("With few takes per word this overfits easily: prefer settings that are good across their neighbours.")
    return {"mode": "search", "rows": [{"w_tilt": c.w_tilt, "w_orient": c.w_orient, "w_acc": c.w_acc,
                                        "correct": ok, "min_margin": mn, "median_margin": md} for ok, mn, md, c in rows]}


def cmd_classify(a):
    takes, cfg = load(a), cfg_from_args(a)
    out = []
    for f in a.files:
        q = dc.load_take(f)
        ranked, margin = dc.classify(q, takes, cfg)
        print(f"\n{pathlib.Path(f).name}: {ranked[0][0]}  (margin {margin:.2f}x)")
        for w, s, n in ranked[:5]:
            print(f"   {w:14}{s:.4f}   nearest template {n}")
        out.append({"file": str(f), "ranked": ranked[:5], "margin": margin})
    return {"mode": "classify", "results": out}


def cmd_split(a):
    takes, cfg, opts, methods, cache = load(a), cfg_from_args(a), opts_from_args(a), methods_from_args(a), dc.Cache()
    qi = select(takes, a.queries)
    if not qi:
        print(f"\nNo take matches --queries \"{a.queries}\" yet. Takes per person: "
              + describe_set(takes).split("who: ")[1])
        return None
    ti = select(takes, a.templates)
    both = set(ti) & set(qi)
    if both:
        print(f"note: {len(both)} takes match both --templates and --queries; they are used as queries only.")
        ti = [i for i in ti if i not in both]
    if not ti:
        print(f"\nNo template takes left (--templates \"{a.templates}\").")
        return None
    T, Q = [takes[i] for i in ti], [takes[i] for i in qi]
    print(f"\nTemplates from: {describe_set(T)}   [--templates \"{a.templates}\"]")
    print(f"Queries:        {describe_set(Q)}   [--queries \"{a.queries}\"]")
    print(f"config: {cfg.describe()}")
    rows, infos, secs = run_methods(cfg, opts, cache, methods, [(Q, T)])
    sums = print_methods(rows, methods, secs)
    print_build_infos(infos, methods)
    return {"mode": "split", "templates": a.templates, "queries": a.queries, "config": cfg.describe(),
            "summary": sums, "results": rows}


def cmd_templates(a):
    takes, cfg, opts, methods, cache = load(a), cfg_from_args(a), opts_from_args(a), methods_from_args(a), dc.Cache()
    U = [takes[i] for i in select(takes, a.use)]
    key = {"take": lambda t: t.path, "session": lambda t: t.session,
           "person": lambda t: (t.person or "?").lower()}[a.holdout]
    groups = {}
    for t in U:
        groups.setdefault(key(t), []).append(t)
    if len(groups) < 2:
        print(f"\nOnly one {a.holdout} in the data: nothing to hold out.")
        return None
    folds = [(qs, [t for t in U if key(t) != g]) for g, qs in groups.items()]
    what = {"take": "that take", "session": "its whole calibration session", "person": "that person's takes"}[a.holdout]
    print(f"\nEach take against templates built WITHOUT {what} ({len(folds)} folds).")
    print(f"Takes: {describe_set(U)}" + (f"   [--use \"{a.use}\"]" if a.use else ""))
    print(f"config: {cfg.describe()}")
    rows, _, secs = run_methods(cfg, opts, cache, methods, folds)
    order = {t.path: k for k, t in enumerate(U)}                 # print in recording order
    for m in methods:
        rows[m].sort(key=lambda r: order[next(t.path for t in U if t.name == r["take"])])
    sums = print_methods(rows, methods, secs)
    skipped = [r["take"] for r in rows[methods[0]] if r["own"] is None]
    if skipped:
        print(f"skipped (no take of the same word outside the held-out {a.holdout}): {', '.join(skipped)}")
    return {"mode": "templates", "holdout": a.holdout, "use": a.use, "config": cfg.describe(),
            "summary": sums, "results": rows}


def main():
    ap = argparse.ArgumentParser(description="DTW sign recognition on recordings/")
    ap.add_argument("mode", choices=["eval", "test", "compare", "search", "classify", "templates", "split"])
    ap.add_argument("files", nargs="*", help="takes to classify (classify mode)")
    d, o = dc.Config(), dc.TemplateOpts()
    ap.add_argument("--root", default="recordings")
    ap.add_argument("--fingers", default=d.fingers, choices=dc.FINGER_SETS)
    ap.add_argument("--orient", default=d.orient, choices=dc.ORIENT_MODES)
    ap.add_argument("--no-trim", action="store_true")
    ap.add_argument("--frames", type=int, default=d.frames)
    ap.add_argument("--radius", type=int, default=d.radius)
    ap.add_argument("--w-flex", type=float, default=d.w_flex)
    ap.add_argument("--w-tilt", type=float, default=d.w_tilt)
    ap.add_argument("--w-orient", type=float, default=d.w_orient)
    ap.add_argument("--w-acc", type=float, default=d.w_acc)
    ap.add_argument("--min-takes", type=int, default=3, help="test mode: words need this many takes")
    ap.add_argument("--methods", default="all,dba1,dba2,medoid1,medoid2", help="templates / split: methods to compare")
    ap.add_argument("--holdout", default="take", choices=["take", "session", "person"], help="templates mode")
    ap.add_argument("--use", default="", help="templates mode: only these takes (filter)")
    ap.add_argument("--templates", default="", help="split mode: template takes (filter; default: all non-queries)")
    ap.add_argument("--queries", default="", help="split mode: query takes (filter)")
    ap.add_argument("--outlier", type=float, default=o.outlier)
    ap.add_argument("--min-cluster", type=int, default=o.min_cluster)
    ap.add_argument("--split-ratio", type=float, default=o.split_ratio)
    ap.add_argument("--dba-iter", type=int, default=o.dba_iter)
    ap.add_argument("--who-default", default="", help="name for takes recorded without one")
    ap.add_argument("--json", help="also write the results to this JSON file")
    a = ap.parse_args()
    if a.mode == "classify" and not a.files:
        ap.error("classify needs at least one .csv")
    if a.mode == "split" and not a.queries:
        ap.error('split needs --queries, e.g. --queries "who=fuat"')
    out = {"eval": cmd_eval, "test": cmd_test, "compare": cmd_compare, "search": cmd_search,
           "classify": cmd_classify, "templates": cmd_templates, "split": cmd_split}[a.mode](a)
    if a.json and out is not None:
        pathlib.Path(a.json).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
