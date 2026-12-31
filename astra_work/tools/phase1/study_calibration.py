"""Sensitivity to broader independent taught calibration in the compressed system."""
from collections import Counter
from dataclasses import replace

from protocols import development, build_folds
from signals import load_signal
from study import gallery_groups, run, rejection_summary, save
from study_folds import check, reserve
from study_match import GRID


def alternate(dev):
    words = {t.word for t in dev}
    sizes = Counter(r.group for r in dev)
    result = []
    for base in build_folds(dev):
        if base.protocol != "open":
            continue
        query = base.queries[0].group
        target = query[0]
        largest = max((g for g in sizes if g[0]==target), key=sizes.get)
        held = {largest} if largest != query else reserve(target, query)
        allowed = [t for t in dev if t.group!=query and t.word not in base.unknown]
        for kind in ("own", "xtgt"):
            if kind == "xtgt":
                refs = tuple(t for t in allowed if t.who!=target)
                cal = tuple(t for t in allowed if t.who==target)
            else:
                refs = tuple(t for t in allowed if t.who==target and t.group not in held)
                taught = {t.word for t in refs}
                cal = tuple(t for t in allowed if t.group in held and t.word in taught)
            labels = {t.word for t in refs} | base.unknown
            queries = tuple(t for t in base.queries if t.word in labels)
            if not queries:
                continue
            f = replace(base, protocol=kind, gallery=refs, queries=queries, calibration=cal)
            check(f,words)
            result.append(f)
    for kind in ("own","xtgt"):
        trials = Counter(r for f in result if f.protocol==kind for r in f.queries if r.word in f.unknown)
        if trials != Counter(dev):
            raise ValueError("Missing unknown query")
    return result


def main():
    dev = development()
    folds = alternate(dev)
    m = next(m for m in GRID if m.name=="DBA-Scale")
    vectors = [m.vector(load_signal(r)) for r in dev]
    rows, limits = run(m, vectors, gallery_groups(folds))
    summaries = rejection_summary(rows, ("own","xtgt"))
    save("broader.csv",summaries)
    save("broader_limits.csv",limits)
    save("broader_trials.csv",rows)
    for p in ("own","xtgt"):
        sizes = [len(f.calibration) for f in folds if f.protocol==p]
        print(p, min(sizes),max(sizes))
        for r in summaries:
            if r["target"]=="all" and r["regime"]==p:
                print(r["rule"],r["false_accepts"],r["far"],r["kept"],r["known"],r["retention"])


if __name__=="__main__":
    main()
