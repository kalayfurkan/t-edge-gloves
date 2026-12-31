"""Audit the Rotation and DiagBand development errors in sensor units."""

import csv
import math
from collections import Counter, defaultdict
from statistics import median

from benchmark import OUT, write_rows
from matching import METHODS, FOLLOW_UP, diagonal_weights
from protocols import development
from signals import CHANNELS, LENGTH, dot, load_signal

SELECTED = [m for m in METHODS + FOLLOW_UP if m.name in ("Rotation", "DiagBand")]


def rotation(v):
    a = (v[5]+1, v[6], v[7])
    b = (v[8], v[9]+1, v[10])
    c = (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    return a+b+c


def alignment(query, template, weights, radius):
    """Recover the minimum-cost banded path for attribution only."""
    dim = CHANNELS
    cost, previous = {(0, 0): 0.}, {}
    for i in range(1, LENGTH+1):
        a = query[(i-1)*dim:i*dim]
        for j in range(max(1, i-radius), min(LENGTH, i+radius)+1):
            b = template[(j-1)*dim:j*dim]
            options = ((i-1, j-1), (i-1, j), (i, j-1))
            parent = min(options, key=lambda p: cost.get(p, math.inf))
            cost[i, j] = cost[parent] + sum(w*(x-y)**2 for w, x, y in zip(weights, a, b))
            previous[i, j] = parent
    p = (LENGTH, LENGTH)
    distance = math.sqrt(cost[p]/LENGTH)
    bend, angle, accel = [], [], []
    while p != (0, 0):
        i, j = p
        a, b = query[(i-1)*dim:i*dim], template[(j-1)*dim:j*dim]
        bend.extend(x-y for x, y in zip(a[:5], b[:5]))
        cosine = (dot(rotation(a), rotation(b))-1)/2
        angle.append(math.degrees(math.acos(max(-1., min(1., cosine)))))
        accel.extend(4*(x-y) for x, y in zip(a[11:], b[11:]))
        p = previous[p]
    def rms(xs):
        return math.sqrt(sum(x*x for x in xs) / len(xs))
    return distance, rms(bend), rms(angle), rms(accel)


def analyze(method, dev, vectors):
    by_id = {t.take: t for t in dev}
    features = {t.take: vectors[t.index] for t in dev}
    with (OUT / "folds.csv").open(encoding="utf-8") as f:
        gallery = {r["fold"]: r["gallery"].split() for r in csv.DictReader(f)}
    totals, errors, by_fold = Counter(), defaultdict(list), {}
    n = 0
    with (OUT / "trials.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] != method.name:
                continue
            n += 1
            protocol, true, pred = r["protocol"], r["word"], r["prediction"]
            if protocol == "open":
                if r["unknown"] == "True" and r["accepted"] == "True":
                    totals["false_accept", r["who"], true, pred] += 1
                continue
            totals[protocol, r["who"], true, pred] += 1
            if true == pred:
                continue
            fold = r["fold"]
            if fold not in by_fold:
                refs = [by_id[t] for t in gallery[fold]]
                w = method.weights()
                by_fold[fold] = diagonal_weights(refs, vectors, w) if method.diagonal else w
            def closest(word):
                return min(alignment(features[r["take"]], features[t], by_fold[fold], method.radius)
                           for t in gallery[fold] if by_id[t].word == word)
            wrong, correct = closest(pred), closest(true)
            if not math.isclose(wrong[0], float(r["distance"]), abs_tol=1e-5):
                raise ValueError("Inconsistent DTW path")
            errors[protocol, *sorted((true, pred))].append(wrong+correct)
    if n != 3057:
        raise ValueError("Incomplete run. Finish benchmark.py first.")
    counts_by_word = [dict(method=method.name, protocol=p, target=s, word=w, prediction=y, count=n)
                      for (p, s, w, y), n in sorted(totals.items())]
    keys = [f"{side}_{metric}" for side in ("wrong", "correct")
            for metric in ("distance", "bend", "degrees", "accel")]
    rows = []
    for (protocol, a, b), samples in sorted(errors.items(), key=lambda item: -len(item[1])):
        counts = [sum(totals[protocol, who, x, y] for who in ("fuat", "furkan"))
                  for x, y in ((a, b), (b, a))]
        rows.append(dict(method=method.name, protocol=protocol, a=a, b=b, a_to_b=counts[0], b_to_a=counts[1],
                         **{k: round(median(col), 3) for k, col in zip(keys, zip(*samples))}))
    return counts_by_word, rows


def main():
    dev = development()
    # The two methods use the same unweighted representation.
    vectors = [SELECTED[0].features(load_signal(t)) for t in dev]
    data = [analyze(method, dev, vectors) for method in SELECTED]
    write_rows("confusions.csv", [r for counts, _ in data for r in counts])
    write_rows("pair_diagnostics.csv", [r for _, pairs in data for r in pairs])


if __name__ == "__main__":
    main()
