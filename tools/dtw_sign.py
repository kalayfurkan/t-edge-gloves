"""DTW sign recognition on the recorded takes (recordings/<word>/*.csv from web/sign_recorder.html).

    python tools\\dtw_sign.py eval                 # leave-one-out: each take vs all the others
    python tools\\dtw_sign.py test                 # newest take of each word (3rd+) vs the older takes
    python tools\\dtw_sign.py compare              # leave-one-out for several feature / weight variants
    python tools\\dtw_sign.py search               # grid over the cost weights (small data: overfits, read as a hint)
    python tools\\dtw_sign.py classify FILE.csv    # one take vs every recording

Options (all modes): --root recordings --fingers avg|five|ring|mid --orient aligned|raw --no-trim
                     --frames 100 --radius 15 --w-flex 1 --w-tilt 0 --w-orient 1 --w-acc 0.5 --json OUT
Design and cost terms: see tools/dtw_core.py. Pure Python, no extra packages.
"""
import argparse
import itertools
import json
import pathlib
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dtw_core as dc  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent


class Matrix:
    """Symmetric DTW distances between all takes, with the per-pair cost terms cached (weights can change)."""

    def __init__(self, takes):
        self.takes = takes
        self.groups = {}        # (feature_key, radius, i, j) -> (groups, N)

    def dist(self, i, j, cfg):
        if i > j:
            i, j = j, i
        key = (cfg.feature_key(), cfg.radius, i, j)
        if key not in self.groups:
            fa, fb = dc.features(self.takes[i], cfg), dc.features(self.takes[j], cfg)
            self.groups[key] = dc.pair_groups(fa, fb, cfg.radius)
        g, N = self.groups[key]
        return dc.dtw_from_groups(g, N, cfg.radius, cfg)

    def run(self, cfg, queries, templates):
        """-> list of result dicts, one per query index."""
        out = []
        for qi in queries:
            scores = [(self.takes[ti], self.dist(qi, ti, cfg)) for ti in templates if ti != qi]
            ranked = dc.rank_words(scores)
            q = self.takes[qi]
            rank = next((r + 1 for r, (w, _, _) in enumerate(ranked) if w == q.word), None)
            own = next((s for w, s, _ in ranked if w == q.word), None)
            other = next(((w, s, n) for w, s, n in ranked if w != q.word), None)
            out.append({"take": q.name, "word": q.word, "pred": ranked[0][0], "score": ranked[0][1],
                        "template": ranked[0][2], "rank": rank, "own": own,
                        "other_word": other[0] if other else None, "other": other[1] if other else None,
                        # correct-class margin: nearest wrong word / nearest right word (> 1 means correct)
                        "margin": (other[1] / own) if (other and own) else None,
                        "top3": [(w, round(s, 4)) for w, s, _ in ranked[:3]],
                        "cross_session": all(self.takes[ti].session != q.session
                                             for ti in templates if ti != qi and self.takes[ti].word == q.word)})
        return out


def summarize(res):
    n = len(res)
    ok = sum(r["pred"] == r["word"] for r in res)
    margins = [r["margin"] for r in res if r["margin"]]
    cross = [r for r in res if r["cross_session"]]
    return {"n": n, "correct": ok, "acc": ok / n if n else 0.0,
            "mean_rank": statistics.mean(r["rank"] for r in res if r["rank"]) if res else 0,
            "median_margin": statistics.median(margins) if margins else 0.0,
            "min_margin": min(margins) if margins else 0.0,
            "cross_n": len(cross), "cross_ok": sum(r["pred"] == r["word"] for r in cross)}


def print_results(res, title, cfg):
    print(f"\n{title}")
    print(f"config: {cfg.describe()}")
    w = max(len(r["take"]) for r in res) + 2
    print(f"{'take':{w}}{'true':12}{'predicted':12}{'':5}{'margin':>7}  {'rank':>4}  nearest wrong word")
    for r in res:
        mark = "ok" if r["pred"] == r["word"] else "MISS"
        mg = f"{r['margin']:.2f}x" if r["margin"] else "-"
        print(f"{r['take']:{w}}{r['word']:12}{r['pred']:12}{mark:5}{mg:>7}  {r['rank']:>4}  "
              f"{r['other_word'] or '-'} ({r['other']:.4f} vs {r['own']:.4f})" if r["own"] else "")
    s = summarize(res)
    print(f"\nAccuracy {s['correct']}/{s['n']} ({100 * s['acc']:.0f}%)   "
          f"other-calibration-session matches {s['cross_ok']}/{s['cross_n']}   "
          f"margin median {s['median_margin']:.2f}x, worst {s['min_margin']:.2f}x   mean rank {s['mean_rank']:.2f}")
    print("margin = distance to the nearest WRONG word / distance to the nearest RIGHT word; above 1 = correct.")
    errs = [r for r in res if r["pred"] != r["word"]]
    if errs:
        print("Confusions: " + ", ".join(f"{r['word']} -> {r['pred']}" for r in errs))
    return s


def finger_summary(m, cfg, queries, templates):
    """Same queries with each middle+ring source, to compare them."""
    print("\nMiddle+ring source, same queries:")
    rows = []
    for fs in dc.FINGER_SETS:
        s = summarize(m.run(dc.with_(cfg, fingers=fs), queries, templates))
        label = {"five": "five sensors", "avg": "avg (middle+ring)", "ring": "ring only", "mid": "middle only"}[fs]
        print(f"   {label:20}{s['correct']:>3}/{s['n']:<3} margin median {s['median_margin']:.2f}x, worst {s['min_margin']:.2f}x")
        rows.append({"fingers": fs, **s})
    return rows


def cfg_from_args(a):
    return dc.Config(frames=a.frames, radius=a.radius, fingers=a.fingers, orient=a.orient, trim=not a.no_trim,
                     w_flex=a.w_flex, w_tilt=a.w_tilt, w_orient=a.w_orient, w_acc=a.w_acc)


def load(a):
    root = pathlib.Path(a.root)
    if not root.is_absolute():
        root = ROOT / root
    takes = dc.load_recordings(root)
    words = sorted({t.word for t in takes})
    print(f"{len(takes)} takes, {len(words)} words from {root}")
    return takes


def cmd_eval(a):
    takes, cfg = load(a), cfg_from_args(a)
    m = Matrix(takes)
    t0 = time.time()
    res = m.run(cfg, range(len(takes)), range(len(takes)))
    s = print_results(res, "Leave-one-out: every take against all other takes", cfg)
    fr = finger_summary(m, cfg, range(len(takes)), range(len(takes)))
    print(f"({time.time() - t0:.1f} s)")
    return {"mode": "eval", "config": cfg.describe(), "summary": s, "results": res, "fingers": fr}


def cmd_test(a):
    takes, cfg = load(a), cfg_from_args(a)
    by_word = {}
    for i, t in enumerate(takes):
        by_word.setdefault(t.word, []).append(i)
    queries = [ix[-1] for w, ix in sorted(by_word.items()) if len(ix) >= a.min_takes]
    if not queries:
        print(f"No word has {a.min_takes} or more takes yet: record one more take of each word, then run this again.")
        return None
    templates = [i for i in range(len(takes)) if i not in set(queries)]
    skipped = [w for w, ix in sorted(by_word.items()) if len(ix) < a.min_takes]
    m = Matrix(takes)
    res = m.run(cfg, queries, templates)
    s = print_results(res, f"Test: newest take of each word with >= {a.min_takes} takes, against the older takes only", cfg)
    fr = finger_summary(m, cfg, queries, templates)
    if skipped:
        print(f"Words with fewer than {a.min_takes} takes (templates only, not tested): {', '.join(skipped)}")
    return {"mode": "test", "config": cfg.describe(), "summary": s, "results": res, "fingers": fr}


VARIANTS = [
    ("default", {}),
    ("prework-like (5 fingers, u clipped 0..1, raw quat, no tilt, no trim, equal w)",
     dict(fingers="five", clip01=True, orient="raw", trim=False, w_flex=1, w_tilt=0, w_orient=1, w_acc=1)),
    ("fingers: five", dict(fingers="five")),
    ("fingers: ring only", dict(fingers="ring")),
    ("fingers: middle only", dict(fingers="mid")),
    ("no trim", dict(trim=False)),
    ("u clipped 0..1", dict(clip01=True)),
    ("orientation: raw quaternion", dict(orient="raw")),
    ("without flex", dict(w_flex=0)),
    ("without tilt", dict(w_tilt=0)),
    ("without orientation", dict(w_orient=0)),
    ("without acceleration", dict(w_acc=0)),
    ("flex only", dict(w_tilt=0, w_orient=0, w_acc=0)),
    ("tilt + orientation only", dict(w_flex=0, w_acc=0)),
    ("radius 8", dict(radius=8)),
    ("radius 25", dict(radius=25)),
    ("frames 50, radius 8", dict(frames=50, radius=8)),
]


def cmd_compare(a):
    takes, base = load(a), cfg_from_args(a)
    m = Matrix(takes)
    idx = range(len(takes))
    print(f"\nLeave-one-out, {len(takes)} takes. Base: {base.describe()}")
    print(f"{'variant':78}{'acc':>8}{'margin med':>12}{'worst':>8}{'rank':>6}")
    rows = []
    for name, kw in VARIANTS:
        cfg = dc.with_(base, **kw)
        s = summarize(m.run(cfg, idx, idx))
        rows.append({"variant": name, "config": cfg.describe(), **s})
        print(f"{name:78}{s['correct']:>4}/{s['n']:<3}{s['median_margin']:>11.2f}x{s['min_margin']:>7.2f}x{s['mean_rank']:>6.2f}")
    return {"mode": "compare", "rows": rows}


def cmd_search(a):
    takes, base = load(a), cfg_from_args(a)
    m = Matrix(takes)
    idx = range(len(takes))
    grid = [0, 0.5, 1, 2]
    rows = []
    for wt, wo, wa in itertools.product(grid, grid, grid):
        cfg = dc.with_(base, w_flex=1, w_tilt=wt, w_orient=wo, w_acc=wa)
        s = summarize(m.run(cfg, idx, idx))
        rows.append((s["correct"], s["min_margin"], s["median_margin"], cfg))
    rows.sort(key=lambda r: (-r[0], -r[1], -r[2]))
    print(f"\nWeight search (w_flex = 1), leave-one-out on {len(takes)} takes. Top 15 by accuracy, then worst margin:")
    print(f"{'w_tilt':>7}{'w_orient':>9}{'w_acc':>7}{'acc':>8}{'worst':>8}{'median':>8}")
    for ok, mn, md, cfg in rows[:15]:
        print(f"{cfg.w_tilt:>7g}{cfg.w_orient:>9g}{cfg.w_acc:>7g}{ok:>5}/{len(takes):<2}{mn:>7.2f}x{md:>7.2f}x")
    print("With 2 takes per word this overfits easily: prefer settings that are good across their neighbours.")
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


def main():
    ap = argparse.ArgumentParser(description="DTW sign recognition on recordings/")
    ap.add_argument("mode", choices=["eval", "test", "compare", "search", "classify"])
    ap.add_argument("files", nargs="*", help="takes to classify (classify mode)")
    d = dc.Config()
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
    ap.add_argument("--json", help="also write the results to this JSON file")
    a = ap.parse_args()
    if a.mode == "classify" and not a.files:
        ap.error("classify needs at least one .csv")
    out = {"eval": cmd_eval, "test": cmd_test, "compare": cmd_compare, "search": cmd_search,
           "classify": cmd_classify}[a.mode](a)
    if a.json and out is not None:
        pathlib.Path(a.json).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
