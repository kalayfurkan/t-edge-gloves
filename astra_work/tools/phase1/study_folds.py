"""Phase 1B. Use only the 348 entries from the frozen development manifest."""
from collections import Counter
from dataclasses import replace

from protocols import CALIBRATION, LOCKED, build_folds

# Predeclared unordered confusable pairs from the project notes and Phase 1A.
# These categories describe glove ambiguity, not linguistic equivalence.
PAIRS = (
    ("let_me_see", "see"), ("best", "better"), ("I_love_you", "oh_I_see"),
    ("my", "please"), ("hello", "will"), ("dont_like", "hot"),
    ("friday", "soon_1"), ("friday", "thank_you"), ("friday", "light_2"),
    ("soon_1", "thank_you"), ("soon_1", "light_2"), ("thank_you", "light_2"),
)
TWINS = {frozenset(p) for p in PAIRS}
REGIMES = ("pool", "own", "xsrc", "xtgt")
EXTRA = (("fuat", "2026-12-24T18:27:31.878Z"), ("fuat", "2026-12-24T19:35:04.666Z"))


def reserve(who, query):
    return {b if a == query else a for a, b in (*CALIBRATION, EXTRA) if a[0] == who}


def check(f, words):
    seen = set(LOCKED)
    for rows in (f.gallery, f.calibration, f.queries):
        groups = {r.group for r in rows}
        if groups & seen or not rows or len(set(rows)) != len(rows):
            raise ValueError("Overlapping or empty fold")
        seen.update(groups)
    target = f.queries[0].who
    source = "fuat" if target == "furkan" else "furkan"
    roles = {"own": (target, target), "xsrc": (source, source), "xtgt": (source, target)}
    if f.protocol != "pool":
        for part, who in zip((f.gallery, f.calibration), roles[f.protocol]):
            if {r.who for r in part} != {who}:
                raise ValueError("Wrong signer role")
    taught = {r.word for r in f.gallery}
    if (len({r.group for r in f.queries}) != 1 or len(f.unknown) != 10
            or f.unknown & taught or not {r.word for r in f.calibration} <= taught
            or not {r.word for r in f.queries} <= taught | f.unknown
            or (f.protocol != "own" and taught != words - f.unknown)):
        raise ValueError("Leakage or missing taught class")


def study_folds(dev):
    if len(dev) != 348 or len({r.group for r in dev}) != 27:
        raise ValueError("Phase 1B requires the original development inventory")
    words = {r.word for r in dev}
    folds = []
    for original in build_folds(dev):
        if original.protocol != "open":
            folds.append(original)
            continue
        query = original.queries[0].group
        target = query[0]
        source = "fuat" if target == "furkan" else "furkan"
        allowed = [r for r in dev if r.group != query and r.word not in original.unknown]
        folds.append(replace(original, protocol="pool"))
        for regime, ref, threshold in (("own", target, target), ("xsrc", source, source),
                                        ("xtgt", source, target)):
            reserved = reserve(threshold, query)
            gallery = tuple(r for r in allowed if r.who == ref and r.group not in reserved)
            taught = {r.word for r in gallery}
            cal = tuple(r for r in allowed if r.group in reserved and r.word in taught)
            queries = tuple(r for r in original.queries if r.word in taught | original.unknown)
            if queries:
                folds.append(replace(original, protocol=regime, gallery=gallery,
                                     calibration=cal, queries=queries))
    for regime in REGIMES:
        subset = [f for f in folds if f.protocol == regime]
        for f in subset:
            check(f, words)
        counts = Counter(r for f in subset for r in f.queries if r.word in f.unknown)
        if counts != Counter(dev):
            raise ValueError("Every take must be unknown once")
    return folds


if __name__ == "__main__":
    from protocols import development
    study = study_folds(development())
    for regime in REGIMES:
        fs = [f for f in study if f.protocol == regime]
        print(regime, len(fs), "folds", sum(len(f.queries) for f in fs), "queries")
        for sizes in ([len(f.calibration) for f in fs], [len({r.word for r in f.gallery}) for f in fs]):
            print(min(sizes), max(sizes))
