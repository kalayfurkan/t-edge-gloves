"""Verify trial logs and add descriptive matched-retention ROC statistics.

This stage never supplies a cutoff to the matcher. It reads no recording.
"""

import csv
import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import groupby

from protocols import development
from study import OUT, pct, save, rejection_summary, closed_summary
from study_folds import REGIMES, TWINS, study_folds
from study_match import GRID, SCORES


def read(name):
    with (OUT/name).open(encoding="utf8") as f:
        yield from csv.DictReader(f)


def roc95(rows, idx):
    """Interpolate unknown ranks at 95% known retention within signer and label split."""
    known = defaultdict(list)
    unknown = []
    for r in rows:
        stratum = r["target"], r["block"]
        score = r["values"][idx]
        if r["unknown"]:
            unknown.append((stratum, score, r["twin"]))
        else:
            known[stratum].append(score)
    bands = {}
    for stratum, xs in known.items():
        xs.sort()
        k = .95*len(xs)
        value = xs[math.ceil(k)-1]
        # A tied block enters the ROC as one step. Interpolate that
        # entire step, never break ties by take order or query label.
        lo, hi = bisect_left(xs, value), bisect_right(xs, value)
        bands[stratum] = (xs[lo-1] if lo else -math.inf, value, (k-lo)/(hi-lo))
    total = twin = 0.
    for stratum, score, is_twin in unknown:
        lower, upper, fraction = bands[stratum]
        mass = 1. if score <= lower else fraction if score <= upper else 0.
        total += mass
        twin += mass*is_twin
    return pct(total, len(unknown)), pct(twin, len(unknown)), pct(total-twin, len(unknown))


def verify_trial(row, fold, dev, limits, rules):
    t = dev[int(row["index"])]
    for key in ("index","fold","unknown","twin","exposed"):
        row[key] = int(row[key])
    row["block"] = tuple(sorted(fold.unknown))
    row["values"] = list(map(float, row["scores"].split()))
    taught = {r.word for r in fold.gallery}
    checks = [row["regime"]==fold.protocol, t in fold.queries, t.word==row["word"],
              row["target"]==t.who, row["pred"] in taught, row["unknown"]==(t.word in fold.unknown),
              row["twin"]==(frozenset((t.word,row["pred"])) in TWINS),
              row["exposed"]==any(frozenset((t.word,w)) in TWINS for w in taught),
              all(math.isfinite(v) for v in row["values"])]
    if fold.calibration:
        observed = "".join("1" if score <= limits[row["method"],row["fold"],rule] else "0"
                           for rule,score in zip(rules,row["values"]))
        checks.extend([len(row["values"])==len(rules), observed==row["accepts"]])
        if "margin" in rules:
            checks.append(observed[SCORES.index("ratio")]==observed[SCORES.index("margin")])
    if not all(checks):
        raise ValueError(f"Bad trial for {t.take}, fold {row['fold']}")


def main():
    dev = development()
    folds = study_folds(dev)
    separate = {int(r["index"]) for r in read("windows.csv") if r["separate"]=="1"}
    limits = {}
    for r in read("thresholds.csv"):
        n = int(r["n"])
        if len(folds[int(r["fold"])].calibration)!=n or int(r["retained"])<math.ceil(.95*n):
            raise ValueError("Invalid calibration size or retention")
        limits[r["method"],int(r["fold"]),r["rule"]] = float(r["limit"])
    stored = {r["method"]:r for r in read("closed.csv")}
    rejection = {(r["method"],r["regime"],r["rule"],r["target"]):r for r in read("rejection.csv")}
    expected = Counter((i,t.index) for i,f in enumerate(folds) for t in f.queries)
    output, collisions, changes, finished = [], [], [], []
    for name, group in groupby(read("trials.csv"),key=lambda r:r["method"]):
        method = next(m for m in GRID if m.name==name)
        rules = SCORES if method.rejection else SCORES[:1]
        finished.append(name)
        rows = list(group)
        for r in rows:
            verify_trial(r,folds[int(r["fold"])],dev,limits,rules)
        if Counter((r["fold"],r["index"]) for r in rows)!=expected:
            raise ValueError(f"Coverage error in {name}")
        if {k:str(v) for k,v in closed_summary(rows,separate).items()} != stored[name]:
            raise ValueError(f"Closed metric mismatch for {name}")
        outcomes = {(r["regime"],r["index"]):r["pred"]==r["word"]
                    for r in rows if r["regime"] not in REGIMES}
        if name == "DiagBand":
            anchor = outcomes
        for p in ("same","cross0","cross1","cross2"):
            keys = [k for k in outcomes if k[0]==p]
            changes.append(dict(method=name, protocol=p, eligible=len(keys),
                                gained=sum(not anchor[k] and outcomes[k] for k in keys),
                                lost=sum(anchor[k] and not outcomes[k] for k in keys)))
        for summary in rejection_summary(rows):
            p, rule, target = (summary[k] for k in ("regime","rule","target"))
            if {k:str(v) for k,v in summary.items()} != rejection[name,p,rule,target]:
                raise ValueError(f"Rejection metric mismatch for {name}")
            subset = [r for r in rows if r["regime"]==p and target in ("all",r["target"])]
            idx = rules.index(rule)
            rank, twin, other = roc95(subset,idx)
            output.append(dict(**summary, roc95=rank, twin_pp95=twin, other_pp95=other))
            if target=="all":
                c = Counter((r["word"],r["pred"],r["twin"]) for r in subset
                            if r["unknown"] and r["accepts"][idx]=="1")
                for (word,pred,twin),n in c.most_common():
                    collisions.append(dict(method=name, regime=p, rule=rule, word=word,
                                           pred=pred, twin=twin, accepted=n))
    if finished!=[m.name for m in GRID]:
        raise ValueError("Incomplete study")
    save("open.csv",output)
    save("collisions.csv",collisions)
    save("paired.csv",changes)
    print("Verified", len(finished)*len(expected), "trial rows,",len(limits),"calibrated cutoffs")


if __name__=="__main__":
    main()
