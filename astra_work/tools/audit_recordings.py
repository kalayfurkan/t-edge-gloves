"""One-time corpus inventory and read-only signal checks. Subsequent runs use dev only."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "recordings" if (ROOT / "recordings").is_dir() else ROOT.parent / "recordings"
MANIFEST = ROOT / "docs" / "phase1_split.csv"
# Chosen by label coverage alone. Never reselect sessions on signal quality.
LOCKED = {("fuat", "2026-12-24T17:15:01.559Z"),
          ("furkan", "2026-12-29T17:01:36.317Z")}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
WINDOWS = (80, 160, 240, 320, 400)


def summary(values):
    """Minimum, interpolated P05, median, P95 and maximum."""
    a = sorted(values)
    def pct(p):
        x = p * (len(a) - 1)
        i = int(x)
        return round(a[i] + (x - i) * (a[math.ceil(x)] - a[i]), 3)
    return [pct(p) for p in (0, .05, .5, .95, 1)]


def inspect(raw, m):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    cols = list(reader)
    def channel(k):
        a = [float(row[k]) for row in cols]
        if not all(map(math.isfinite, a)):
            raise ValueError(f"Non-finite {k}")
        return a

    t = channel("t_ms")
    intervals = [b - a for a, b in zip(t, t[1:])]
    duration = (t[-1] - t[0]) / 1000
    v = [channel(f"v{i}") for i in range(5)]
    smooth = [channel(f"m{i}") for i in range(5)]
    acc = list(zip(*(channel(k) for k in ("ax", "ay", "az"))))
    qs = list(zip(*(channel("q" + k) for k in "wxyz")))
    norms = [math.hypot(*q) for q in qs]
    qs = [tuple(x / n for x in q) for q, n in zip(qs, norms)]
    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))
    angles = [math.degrees(2 * math.acos(min(1, abs(dot(q, qs[0])))))
              for q in qs]
    flags = Counter(int(x) for x in channel("flags"))
    issues = []
    if len(t) != m["frames"] or abs(duration - m["duration_s"]) > .002:
        issues.append("frame/duration mismatch")
    if m["lost_frames"] or min(intervals) <= 0 or max(intervals) > 12:
        issues.append("timing")
    if any(f & ~8 for f in flags):
        issues.append("hardware flags")
    if min(norms) < .99 or max(norms) > 1.01:
        issues.append("non-unit quaternion")
    if any(min(a) <= 0 for a in v):
        issues.append("invalid volts")
    spans = [a - b for a, b in zip(m["v_open"], m["v_closed"])]
    if len(spans) != 5 or min(spans) <= 0 or not all(map(math.isfinite, spans)):
        raise ValueError("Invalid calibration span")
    # Descriptive checks only. Neither stillness nor finger offset proves a flat palm.
    quiet = {}
    for ms in WINDOWS:
        n = sum(x - t[0] < ms for x in t)
        quiet[ms] = max(angles[:n]) <= 3 and max(math.dist(x, acc[0]) for x in acc[:n]) <= .75
        if ms == 160:
            rest = [median(a[:n]) for a in v]
            noise = [max(a[:n]) - min(a[:n]) for a in v]
    offsets = [(a - b) / s for a, b, s in zip(m["v_open"], rest, spans)]
    if median(offsets) >= .75:
        issues.append("closed-like start")
    outside = [min(a) < lo - .01 or max(a) > hi + .01
               for a, lo, hi in zip(smooth, m["v_closed"], m["v_open"])]
    steps = [sum(b - a <= -.019999 for a, b in zip(x, x[1:])) for x in v]
    return dict(frames=len(t), seconds=duration, rate=(len(t) - 1) / duration,
                dt=(min(intervals), max(intervals)), flags=flags, quiet=quiet, issues=issues,
                spans=spans, offsets=offsets, noise=noise, outside=outside, steps=steps,
                flips=sum(dot(a, b) < 0 for a, b in zip(qs, qs[1:])),
                q_error=max(abs(1 - x) for x in norms),
                lost=m["lost_frames"], link=m["link"], reused=m["cal_reused"],
                thumb=m["cal_rounds"].get("thumb_separate", False))


def audit(lock=False):
    if lock:
        if MANIFEST.exists():
            raise FileExistsError("Split is frozen. Run without --lock for dev only.")
        paths = {p.with_suffix("") for p in RAW.glob("*/*.csv")}
        if paths != {p.with_suffix("") for p in RAW.glob("*/*.json")}:
            raise ValueError("Orphan CSV or JSON")
        ids = sorted(p.relative_to(RAW).as_posix() for p in paths)
        expected = {}
    else:
        from phase1.protocols import development, matches_digest
        expected = {r.take: r for r in development()}
        ids = list(expected)
        # Inventory names only. Never load a later take into a frozen split.
        with MANIFEST.open(encoding="utf-8") as f:
            frozen = {r["take"] for r in csv.DictReader(f)}
        current = {p.with_suffix("").relative_to(RAW).as_posix() for p in RAW.glob("*/*.csv")}
        print(f"Frozen snapshot: {len(frozen)} takes. Outside snapshot: {len(current - frozen)} CSVs.")
    data, inventory, calibrations, seen = [], [], {}, set()
    for take in ids:
        path = RAW / take
        meta = path.with_suffix(".json").read_bytes()
        m = json.loads(meta)
        key = m["who"], m["cal_time"]
        split = "locked" if key in LOCKED else "dev"
        if not lock and split != "dev":
            raise ValueError("Unexpected locked wearing")
        if path.parent.name != m["word"] or m["map"] != ["B0", "A1", "A0", "A2", "A3"]:
            raise ValueError(f"Label or wiring mismatch in {take}")
        cal = (m["v_open"], m["v_closed"], m["cal_rounds"])
        if calibrations.setdefault(key, cal) != cal:
            raise ValueError(f"Inconsistent calibration in {take}")
        raw = path.with_suffix(".csv").read_bytes()
        csv_hash = hashlib.sha256(raw).hexdigest()
        if csv_hash in seen:
            raise ValueError(f"Duplicate signal file {take}")
        seen.add(csv_hash)
        row = dict(take=take, who=key[0], cal_time=key[1], word=m["word"], split=split,
                   csv_sha256=csv_hash, json_sha256=hashlib.sha256(meta).hexdigest())
        if not lock:
            r = expected[take]
            if (r.group != key or r.word != m["word"] or not matches_digest(raw, r.csv_sha256)
                    or not matches_digest(meta, r.json_sha256)):
                raise ValueError(f"Changed take {take}")
        inventory.append(row)
        try:
            data.append(dict(**row, **inspect(raw, m)))
        except Exception as exc:
            raise ValueError(f"Audit failed at {take}") from exc
    if lock:
        dev = [r for r in data if r["split"] == "dev"]
        if (len(data), len(calibrations), len(dev)) != (428, 29, 348):
            raise ValueError("Unexpected inventory")
        report(data, "All, one-time inventory")
        report(dev, "Development")
        with MANIFEST.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=inventory[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(inventory)
    else:
        report(data, "Development")


def report(rows, title):
    print("\n", title, "percentiles = min, p05, median, p95, max")
    groups = {(r["who"], r["cal_time"]): r for r in rows}
    print(len(rows), "takes,", len(groups), "wearings,", len({k[1] for k in groups}), "cal_times")
    words = defaultdict(lambda: defaultdict(list))
    for r in rows:
        words[r["word"]][r["who"]].append(r["cal_time"])
    print("word  fuat takes/wearings  furkan takes/wearings")
    for word, signers in sorted(words.items()):
        print(word, *(f"{len(v)}/{len(set(v))}" for v in (signers["fuat"], signers["furkan"])))
    for who in ("fuat", "furkan"):
        sub = [r for r in rows if r["who"] == who]
        print(who, len(sub), "takes,", len({r['cal_time'] for r in sub}), "wearings,",
              len({r['word'] for r in sub}), "words, seconds", summary(r["seconds"] for r in sub))
        for k in (1, 2):
            eligible = [r for r in sub if len(set(words[r["word"]][who])) > k]
            print(k, "other wearings:", len(eligible), "takes,", len({r["word"] for r in eligible}), "words")
    for k in ("frames", "seconds", "rate"):
        print(k, summary(r[k] for r in rows))
    print("total frames", sum(r["frames"] for r in rows), "dt range",
          min(r["dt"][0] for r in rows), max(r["dt"][1] for r in rows))
    print("lost", sum(r["lost"] for r in rows), "flags", sum((r["flags"] for r in rows), Counter()))
    print("max quaternion norm error", max(r["q_error"] for r in rows),
          "sign flips", sum(r["flips"] for r in rows))
    print("link", Counter(r["link"] for r in rows), "reused", sum(r["reused"] for r in rows))
    print("separate thumb", sum(r["thumb"] for r in groups.values()), "wearings,",
          sum(r["thumb"] for r in rows), "takes")
    print("quiet prefixes", {ms: sum(r["quiet"][ms] for r in rows) for ms in WINDOWS})
    for i, name in enumerate(FINGERS):
        print(name, "span mV", summary(1000*r["spans"][i] for r in groups.values()),
              "start offset (spans)", summary(r["offsets"][i] for r in rows),
              "start p-p mV", summary(1000*r["noise"][i] for r in rows),
              "outside", sum(r["outside"][i] for r in rows),
              "20 mV drops", sum(r["steps"][i] for r in rows))
    print("outside any", sum(any(r["outside"]) for r in rows))
    print("issues", Counter(k for r in rows for k in r["issues"]))
    for r in rows:
        if r["issues"] and r["split"] == "dev":
            print(r["take"], r["issues"], "dt", r["dt"], "offsets", [round(x, 2) for x in r["offsets"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", action="store_true", help="Initial inventory only, refuses to overwrite")
    audit(parser.parse_args().lock)
