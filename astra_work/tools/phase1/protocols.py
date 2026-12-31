"""Deterministic Phase 1 development protocols. There is no final-test mode."""

import csv
import hashlib
import io
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs" / "phase1_split.csv"
DIGEST = "38e2148b5c4df29e3b627f4e77dfbfc8c1d194ce6d663a7a99a9c9ff1a9d07a0"
LOCKED = {("fuat", "2026-12-24T17:15:01.559Z"),
          ("furkan", "2026-12-29T17:01:36.317Z")}


@dataclass(frozen=True)
class Take:
    index: int
    take: str
    who: str
    cal_time: str
    word: str
    csv_sha256: str
    json_sha256: str

    @property
    def group(self):
        return self.who, self.cal_time


def development():
    raw = MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Frozen manifest changed")
    dev = []
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        locked = (row["who"], row["cal_time"]) in LOCKED
        if row.pop("split") != ("locked" if locked else "dev"):
            raise ValueError("Unexpected split")
        if not locked:
            dev.append(Take(len(dev), **row))
    return tuple(dev)


@lru_cache(maxsize=1)
def allowed_takes():
    return frozenset(development())


def checked_bytes(take, suffix):
    if take not in allowed_takes() or suffix not in ("csv", "json"):
        raise ValueError("Cannot read a take outside the frozen development allowlist")
    path = (ROOT / "recordings" / take.take).with_suffix("." + suffix)
    raw = path.read_bytes()
    if not matches_digest(raw, getattr(take, suffix + "_sha256")):
        raise ValueError(f"Changed measurement {take.take}")
    return raw


def matches_digest(raw, digest):
    """Git checkouts can change line endings on these text-only measurements."""
    if hashlib.sha256(raw).hexdigest() == digest:
        return True
    lf = raw.replace(b"\r\n", b"\n")
    return any(hashlib.sha256(data).hexdigest() == digest
               for data in (lf, lf.replace(b"\n", b"\r\n")))


@dataclass(frozen=True)
class Fold:
    protocol: str
    gallery: tuple
    queries: tuple
    calibration: tuple = ()
    unknown: frozenset = frozenset()

    def check(self, words):
        parts = (self.gallery, self.calibration, self.queries)
        seen = set(LOCKED)
        for part in parts:
            groups = {r.group for r in part}
            if groups & seen or len(set(part)) != len(part):
                raise ValueError("Overlapping wearing or duplicate take")
            seen.update(groups)
        target = self.queries[0].who
        if len({r.group for r in self.queries}) != 1:
            raise ValueError("A fold must query exactly one wearing")
        taught = {r.word for r in self.gallery}
        if not self.gallery or self.unknown & (taught | {r.word for r in self.calibration}):
            raise ValueError("Invalid gallery or untaught label leakage")
        if self.protocol == "open":
            if (taught != words - self.unknown or len(self.unknown) != 10
                    or len(self.calibration) < 20):
                raise ValueError("Invalid open-set coverage")
        elif any(r.word not in taught for r in self.queries):
            raise ValueError("Unsupported closed-set query")
        elif self.protocol == "same":
            if any(r.who != target for r in self.gallery):
                raise ValueError("Other signer in same-signer fold")
        else:
            k = int(self.protocol[-1])
            support = [r for r in self.gallery if r.who == target]
            counts = Counter(r.word for r in support)
            if (taught != words or any(n != k for n in counts.values())
                    or len({(r.word, r.group) for r in support}) != len(support)
                    or any(counts[r.word] != k for r in self.queries)):
                raise ValueError("Incorrect target support")


def cross_fold(dev, group, queries, shots):
    who = group[0]
    source = tuple(r for r in dev if r.who != who)
    if not shots:
        return Fold("cross0", source, queries)
    candidates = defaultdict(dict)
    for r in sorted(dev, key=lambda x: (x.cal_time, x.take)):
        if r.who == who and r.group != group:
            candidates[r.word].setdefault(r.group, r)
    support = {w: list(v.values())[:shots] for w, v in candidates.items() if len(v) >= shots}
    gallery = source + tuple(r for word in sorted(support) for r in support[word])
    return Fold(f"cross{shots}", gallery, tuple(r for r in queries if r.word in support))


CALIBRATION = (
    (("fuat", "2026-12-22T22:18:06.258Z"), ("fuat", "2026-12-22T22:02:11.315Z")),
    (("furkan", "2026-12-28T12:23:38.806Z"), ("furkan", "2026-12-26T11:53:49.697Z")),
)


def build_folds(dev):
    words = sorted({r.word for r in dev})
    folds = []
    for group in sorted({r.group for r in dev}):
        queries = tuple(r for r in dev if r.group == group)
        own = tuple(r for r in dev if r.who == group[0] and r.group != group)
        taught = {r.word for r in own}
        folds.append(Fold("same", own, tuple(r for r in queries if r.word in taught)))
        for k in range(3):
            folds.append(cross_fold(dev, group, queries, k))
        reserved = {backup if group == primary else primary for primary, backup in CALIBRATION}
        for offset in range(5):
            unknown = frozenset(words[offset::5])
            allowed = [r for r in dev if r.group != group and r.word not in unknown]
            gallery = tuple(r for r in allowed if r.group not in reserved)
            cal = tuple(r for r in allowed if r.group in reserved)
            folds.append(Fold("open", gallery, queries, cal, unknown))

    folds = [f for f in folds if f.queries]
    for fold in folds:
        fold.check(set(words))
    for protocol, expected in (("same", (194, 147)), ("cross0", (196, 152)),
                               ("cross1", (194, 147)), ("cross2", (165, 122))):
        queries = [r for f in folds if f.protocol == protocol for r in f.queries]
        counts = Counter(r.who for r in queries)
        if len(set(queries)) != len(queries) or (counts["fuat"], counts["furkan"]) != expected:
            raise ValueError(f"Unexpected coverage for {protocol}")
    for unknown, n in ((True, 1), (False, 4)):
        counts = Counter(r for f in folds if f.protocol == "open"
                         for r in f.queries if (r.word in f.unknown) == unknown)
        if counts != Counter({r: n for r in dev}):
            raise ValueError("Open-set trials are incomplete")
    return folds


if __name__ == "__main__":
    plan = build_folds(development())
    print("Checked", len(plan), "folds")
    for name in ("same", "cross0", "cross1", "cross2", "open"):
        subset = [f for f in plan if f.protocol == name]
        print(name, len(subset), "folds,", sum(len(f.queries) for f in subset), "queries")
    sizes = [len(f.calibration) for f in plan if f.calibration]
    print("Taught-only calibration size", min(sizes), "to", max(sizes))
