"""Interleaved wall timing on the original zero-shot queries, with S3 scenarios."""
import math
import statistics
import time
from collections import defaultdict

from protocols import development, build_folds
from signals import load_signal
from study import save
from study_match import GRID, Gallery


def estimate(variant, timing, mode="nearest"):
    n = 348 if variant.reduction == "all" else 100
    # Scenario uses two signers and 50 labels. DBA construction is offline.
    flash = n * (32*14*4 + 2) + 14*4 + 4
    ram = 420*13*4 + 32*14*4 + 2*33*4 + 2048 + 50*4
    low, high = 1_000_000, 5_000_000
    if variant.fingers:
        low += 100_000
        high += 600_000
    if variant.soft:
        low += 160*100
        high += 160*500
    if variant.affine:
        ram += 32*9 + 32*14*4 + 128
    if mode == "scores":
        flash += 50*3*4 + 9*4  # spread, Z cohort mean/sd, additional cutoffs
        low += 5000
        high += 25000
    if mode == "support":
        ram += 50*4
    def latency(cycles, prep, fit):
        cost = 268*cycles + 100
        if variant.affine:
            cost += 268*cycles + fit
        return round((prep+n*cost)/240000, 3)
    return dict(method=variant.name, mode=mode, samples=len(timing),
                median_ms=round(statistics.median(timing), 5),
                p95_ms=round(sorted(timing)[math.ceil(.95*len(timing))-1],5),
                templates=n, flash_B=flash, ram_B=ram,
                low_ms=latency(76, low, 5000), high_ms=latency(228, high, 20000))


def main():
    dev = development()
    signals = [load_signal(t) for t in dev]
    folds = build_folds(dev)
    features = {}
    models = defaultdict(list)
    for variant in GRID:
        if variant.encoding not in features:
            features[variant.encoding] = [variant.vector(s) for s in signals]
        vectors = features[variant.encoding]
        for who in ("fuat", "furkan"):
            refs = tuple(t for t in dev if t.who != who)
            models[who].append(("nearest", Gallery(variant, refs, vectors)))
            if variant.rejection:
                scored = Gallery(variant, refs, vectors)
                scored.cohorts(vectors)
                models[who].append(("scores", scored))
    timings = defaultdict(list)
    # All measured paths start at raw in-memory per-take input. No disk I/O
    # or gallery setup is timed. Check each live result against cached input.
    for t in dev:
        variants = models[t.who]
        shift = t.index % len(variants)
        for mode, matcher in variants[shift:]+variants[:shift]:
            m = matcher.variant
            start = time.perf_counter_ns()
            actual = matcher.infer(m.vector(signals[t.index]))
            dt = (time.perf_counter_ns()-start)/1e6
            if actual != matcher.infer(features[m.encoding][t.index]):
                raise ValueError("Timing path disagrees with evaluation")
            timings[m,mode].append(dt)
    for fold in folds:
        if fold.protocol not in ("cross1","cross2"):
            continue
        for m in GRID:
            if m.reduction != "dba":
                continue
            matcher = Gallery(m, fold.gallery, features[m.encoding])
            for t in fold.queries:
                start = time.perf_counter_ns()
                matcher.support_predictions(m.vector(signals[t.index]), t.who)
                timings[m,"support"].append((time.perf_counter_ns()-start)/1e6)
    results = [estimate(m, times, mode) for (m,mode),times in timings.items()]
    save("costs.csv", results)
    for r in results:
        print(r["method"], r["mode"], r["samples"], r["median_ms"], r["p95_ms"])


if __name__ == "__main__":
    main()
