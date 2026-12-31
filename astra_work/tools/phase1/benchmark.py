"""Run the predeclared grid on development data and save all trial decisions."""

import csv
import hashlib
import math
import platform
import statistics
import time
from collections import Counter, defaultdict

from matching import Bank, Matcher, METHODS, FOLLOW_UP, cutoff
from protocols import ROOT, build_folds, development
from signals import LENGTH, encode, load_signal

OUT = ROOT / "build" / "phase1"


def write_rows(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def time_queries(banks, dev, signals, folds):
    """Rotate method order every query to spread scheduling and clock variations."""
    models = {}
    for f in folds:
        if f.protocol == "cross0":
            who = f.queries[0].who
            if who not in models:
                models[who] = [Matcher(bank, f.gallery) for bank in banks]
    timings = {}
    for r in dev:
        candidates = models[r.who]
        shift = r.index % len(candidates)
        for matcher in candidates[shift:] + candidates[:shift]:
            start = time.perf_counter_ns()
            label, d = matcher.infer(signals[r.index])
            elapsed = (time.perf_counter_ns() - start) / 1e6
            timings[matcher.bank.method.name, r.index] = (label, d, elapsed)
    return timings


def evaluate(bank, timings, folds):
    method = bank.method
    results = []
    for number, f in enumerate(folds):
        matcher = Matcher(bank, f.gallery)
        threshold = None
        if f.calibration:
            threshold = cutoff([matcher.classify(bank.rows[r.index])[1] for r in f.calibration])
        for r in f.queries:
            elapsed = None
            label, d = matcher.classify(bank.rows[r.index])
            if f.protocol == "cross0":
                pred, score, elapsed = timings[method.name, r.index]
                if (label, d) != (pred, score):
                    raise ValueError("Inconsistent cached and live results")
            if not math.isfinite(d):
                raise ValueError("Invalid distance")
            results.append(dict(method=method.name, protocol=f.protocol, fold=number,
                                who=r.who, take=r.take, word=r.word, prediction=label,
                                unknown=r.word in f.unknown, distance=d, threshold=threshold,
                                accepted=threshold is None or d <= threshold,
                                templates=len(matcher.gallery), milliseconds=elapsed))
    return results


def percent(n, d):
    return round(100*n/d, 3)


def closed(rows):
    totals = Counter(r["word"] for r in rows)
    right = Counter(r["word"] for r in rows if r["word"] == r["prediction"])
    return dict(n=len(rows), words=len(totals), correct=sum(right.values()),
                top1=percent(sum(right.values()), len(rows)),
                macro=round(100*statistics.mean(right[w]/totals[w] for w in totals), 3))


def open_set(rows):
    unknown = [r for r in rows if r["unknown"]]
    known = [r for r in rows if not r["unknown"]]
    fa = sum(r["accepted"] for r in unknown)
    kept = sum(r["accepted"] for r in known)
    correct = sum(r["accepted"] and r["word"] == r["prediction"] for r in known)
    return dict(unknown=len(unknown), false_accepts=fa, far=percent(fa, len(unknown)),
                known=len(known), retained=kept, retention=percent(kept, len(known)),
                identified=correct, accepted_correct=percent(correct, len(known)))


def summarize(results):
    by_protocol = defaultdict(list)
    for r in results:
        by_protocol[r["protocol"]].append(r)
    paired = {r["take"] for r in by_protocol["cross2"]}
    stats = {"method": results[0]["method"]}
    for protocol in ("same", "cross0", "cross1", "cross2"):
        for target in ("all", "fuat", "furkan"):
            rows = [r for r in by_protocol[protocol] if target in ("all", r["who"])]
            for k, v in closed(rows).items():
                stats[f"{protocol}_{target}_{k}"] = v
            if protocol != "same":
                common = [r for r in rows if r["take"] in paired]
                stats[f"{protocol}_{target}_paired"] = closed(common)["top1"]
    stats.update(open_set(by_protocol["open"]))
    return stats


def footprint(method, results, dev):
    timing = sorted(r["milliseconds"] for r in results if r["milliseconds"] is not None)
    n = len({(r.who, r.word) for r in dev}) if method.medoid else len(dev)
    dim = method.dim
    cells = sum(abs(i-j) <= max(0, method.radius)
                for i in range(LENGTH) for j in range(LENGTH))
    # Explicit S3 planning scenarios. No processor or memory timing is measured here.
    flash = n * (LENGTH * dim * 4 + 2) + dim * 4 + 4
    ram = 420 * 13 * 4 + LENGTH * dim * 4 + 2048
    if method.radius > 0:
        ram += 2*(LENGTH+1)*4
    if method.radius > 0:
        low, high = 4*dim + 20, 12*dim + 60
    elif method.radius < 0:
        low, high = 8*dim + 8, 20*dim + 32
    else:
        low, high = 4*dim + 8, 12*dim + 32
    def estimate(cycles, prep):
        return round((prep + n*(cycles*cells + 100))/240000, 2)
    return dict(method=method.name, pc_n=len(timing),
                pc_median_ms=round(statistics.median(timing), 4),
                pc_p95_ms=round(timing[math.ceil(.95*len(timing))-1], 4),
                board_templates=n, cells_per_template=cells, template_flash_B=flash,
                work_ram_B=ram, board_low_ms=estimate(low, 1_000_000),
                board_high_ms=estimate(high, 5_000_000))


def main():
    dev = development()
    folds = build_folds(dev)
    print("Verified", len(folds), "folds. Python", platform.python_version(), platform.processor())
    signals = [load_signal(r) for r in dev]
    OUT.mkdir(parents=True, exist_ok=True)
    diagnostics = []
    for r, signal in zip(dev, signals):
        _, (lo, hi, n, fallback) = encode(signal)
        diagnostics.append(dict(take=r.take, onset_bound_ms=lo, end_bound_ms=hi,
                                end_ms=signal.t[-1], rest_samples=n, fallback=fallback))
    write_rows("windows.csv", diagnostics)
    write_rows("folds.csv", [
        dict(fold=i, protocol=f.protocol, gallery=" ".join(r.take for r in f.gallery),
             calibration=" ".join(r.take for r in f.calibration),
             queries=" ".join(r.take for r in f.queries), unknown=" ".join(sorted(f.unknown)))
        for i, f in enumerate(folds)])
    summaries, costs = [], []
    banks = [Bank(m, signals) for m in METHODS + FOLLOW_UP]
    timings = time_queries(banks, dev, signals, folds)
    with (OUT / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        for i, bank in enumerate(banks):
            method = bank.method
            results = evaluate(bank, timings, folds)
            if not i:
                writer = csv.DictWriter(f, list(results[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(results)
            stats = summarize(results)
            summaries.append(stats)
            costs.append(footprint(method, results, dev))
            print(method.name, *(stats[k] for k in ("same_all_top1", "cross0_all_top1",
                  "cross1_all_top1", "cross2_all_top1", "far", "retention")), flush=True)
    write_rows("metrics.csv", summaries)
    write_rows("costs.csv", costs)
    print("Metrics SHA-256", hashlib.sha256((OUT/"metrics.csv").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
