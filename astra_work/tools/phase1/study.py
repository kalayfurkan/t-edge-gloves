"""Run the Phase 1B development comparison. The 1A benchmark is independent."""
import csv
import math
from collections import defaultdict
import json

from matching import cutoff
from protocols import ROOT, development, checked_bytes
from signals import load_signal, encode
from study_folds import REGIMES, TWINS, study_folds
from study_match import Gallery, GRID, SCORES

OUT = ROOT / "build" / "phase1" / "1b"


def save(name, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pct(n, k):
    return round(100*n/k, 4) if k else None


def windows(dev, signals):
    rows = []
    for r, s in zip(dev, signals):
        separate = json.loads(checked_bytes(r, "json"))["cal_rounds"].get("thumb_separate", False)
        old = encode(s)[1]
        new = encode(s, finger_trim=True)[1]
        rows.append(dict(index=r.index, who=r.who, wearing=r.cal_time, separate=int(separate),
                         onset=old[0], finger_onset=new[0], last=old[1], finger_last=new[1],
                         rest=old[2], finger_rest=new[2], fallback=int(old[3]), finger_fallback=int(new[3]),
                         **{f"span{k}": (x-y)*1000 for k, (x,y) in enumerate(zip(s.opened,s.closed))}))
    save("windows.csv", rows)
    return {r["index"] for r in rows if r["separate"]}


def gallery_groups(folds):
    cases = defaultdict(list)
    for no, f in enumerate(folds):
        cases[tuple(r.index for r in f.gallery)].append((no, f))
    return cases.values()


def run(method, vectors, groups):
    rows, thresholds = [], []
    for cases in groups:
        gallery = cases[0][1].gallery
        g = Gallery(method, gallery, vectors)
        if method.rejection and any(f.protocol in REGIMES for _, f in cases):
            g.cohorts(vectors)
        cache = {}
        def infer(r):
            if r.index not in cache:
                pred, scores = g.infer(vectors[r.index])
                if not all(map(math.isfinite, scores)):
                    raise ValueError("Invalid score")
                cache[r.index] = pred, scores
            return cache[r.index]
        for no, f in cases:
            limits = ()
            if f.calibration:
                cal = [infer(t)[1] for t in f.calibration]
                limits = tuple(cutoff(c) for c in zip(*cal))
                for rule, value, obs in zip(SCORES, limits, zip(*cal)):
                    thresholds.append(dict(method=method.name, fold=no, rule=rule, limit=value,
                                           n=len(obs), retained=sum(v <= value for v in obs)))
            labels = set(g.words)
            for r in f.queries:
                pred, scores = infer(r)
                support = ("", "")
                if method.reduction == "dba" and f.protocol in ("cross1","cross2"):
                    support = g.support_predictions(vectors[r.index], r.who)
                rows.append(dict(method=method.name, fold=no, regime=f.protocol, target=r.who,
                                 index=r.index, word=r.word, pred=pred, first=support[0], mix=support[1],
                                 unknown=int(r.word in f.unknown), twin=int(frozenset((r.word,pred)) in TWINS),
                                 exposed=int(any(frozenset((r.word,w)) in TWINS for w in labels)),
                                 scores=" ".join(map(str, scores)),
                                 accepts="".join("1" if d <= t else "0" for d,t in zip(scores, limits))))
    return rows, thresholds


def closed_summary(rows, separate):
    result = dict(method=rows[0]["method"])
    paired = {r["index"] for r in rows if r["regime"] == "cross2"}
    for regime in ("same", "cross0", "cross1", "cross2"):
        subset = [r for r in rows if r["regime"] == regime]
        groups = {"all":subset}
        for target in ("fuat", "furkan"):
            groups[target] = [r for r in subset if r["target"] == target]
        if regime == "same":
            for mode in ("standard","separate"):
                groups[mode] = [r for r in groups["furkan"] if (r["index"] in separate)==(mode=="separate")]
        else:
            groups["paired"] = [r for r in subset if r["index"] in paired]
        for group, part in groups.items():
            key = f"{regime}_{group}"
            result[key+"_n"] = len(part)
            for pred in ("pred","first","mix"):
                n = sum(r["word"] == r[pred] for r in part)
                result[key+"_"+pred] = n if part[0][pred] else ""
    return result


def rejection_summary(rows, regimes=REGIMES):
    summaries = []
    for regime in regimes:
        subset = [r for r in rows if r["regime"] == regime]
        for rule_idx, rule in enumerate(SCORES[:len(subset[0]["accepts"])]):
            for target in ("all", "fuat", "furkan"):
                part = [r for r in subset if target=="all" or r["target"] == target]
                u = [r for r in part if r["unknown"]]
                k = [r for r in part if not r["unknown"]]
                accepted = [r for r in u if r["accepts"][rule_idx]=="1"]
                kept = [r for r in k if r["accepts"][rule_idx]=="1"]
                exposed = sum(r["exposed"] for r in u)
                twins = sum(r["twin"] for r in accepted)
                summaries.append(dict(method=rows[0]["method"], regime=regime, rule=rule, target=target,
                                      unknown=len(u), false_accepts=len(accepted), twin=twins,
                                      other=len(accepted)-twins, exposed=exposed, no_twin=len(u)-exposed,
                                      no_twin_fa=sum(not r["exposed"] for r in accepted),
                                      known=len(k), kept=len(kept),
                                      identified=sum(r["word"]==r["pred"] for r in kept),
                                      far=pct(len(accepted), len(u)), retention=pct(len(kept), len(k))))
    return summaries


def verify_anchor(closed, metrics):
    with (ROOT/"docs"/"phase1_metrics.csv").open() as f:
        old = {r["method"]: r for r in csv.DictReader(f)}
    for row in closed:
        name = row["method"]
        if name not in ("DiagBand", "Rot-med"):
            continue
        for p in ("same", "cross0", "cross1", "cross2"):
            for target in ("all","fuat","furkan"):
                key = f"{p}_{target}"
                if row[key+"_pred"] != int(old[name][key+"_correct"]):
                    raise ValueError(f"Historical classification mismatch {name} {key}")
        pooled = next(r for r in metrics if r["method"]==name and r["regime"]=="pool"
                      and r["rule"]=="distance" and r["target"]=="all")
        for new, prior in (("false_accepts","false_accepts"), ("kept","retained"), ("identified","identified")):
            if pooled[new] != int(old[name][prior]):
                raise ValueError(f"Historical rejection mismatch {name} {new}")


def main():
    dev = development()
    folds = study_folds(dev)
    groups = gallery_groups(folds)
    print(len(folds), "folds,", len(groups), "distinct galleries")
    save("folds.csv", [dict(fold=i, regime=f.protocol, unknown=" ".join(sorted(f.unknown)),
                            **{role:" ".join(str(t.index) for t in getattr(f,role))
                               for role in ("gallery","calibration","queries")})
                       for i,f in enumerate(folds)])
    signals = [load_signal(r) for r in dev]
    separate = windows(dev, signals)
    features, closed, metrics, thresholds = {}, [], [], []
    with (OUT/"trials.csv").open("w", encoding="utf8", newline="") as log:
        for i, m in enumerate(GRID):
            if m.encoding not in features:
                features[m.encoding] = [m.vector(s) for s in signals]
            rows, limits = run(m, features[m.encoding], groups)
            if i == 0:
                writer = csv.DictWriter(log, list(rows[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            log.flush()
            thresholds.extend(limits)
            summary = closed_summary(rows, separate)
            closed.append(summary)
            scores = rejection_summary(rows)
            metrics.extend(scores)
            verify_anchor(closed, metrics)
            print(m.name, [summary[p+"_all_pred"] for p in ("same","cross0","cross1","cross2")],
                  [(r["regime"], r["far"], r["retention"]) for r in scores
                   if r["rule"]=="distance" and r["target"]=="all"], flush=True)
            save("closed.csv", closed)
            save("rejection.csv", metrics)
    save("thresholds.csv", thresholds)


if __name__ == "__main__":
    main()
