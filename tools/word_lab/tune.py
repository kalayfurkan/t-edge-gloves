"""Step 2: the settings of the best models, from scratch. Training takes only, the same tests and the same rule as compare.py (top of tests.py).

The three best models of compare.py all average a DTW with the convolution model. So the parts are tuned alone first and then mixed:

    python tools\\word_lab\\tune.py convolution     the convolution model
    python tools\\word_lab\\tune.py dtw             the DTW against every single take
    python tools\\word_lab\\tune.py fused           the fused DTW, one template per word and person
    python tools\\word_lab\\tune.py mix             averages of the best parts: how much each one counts, and whose score rejects untaught words

Every part starts with random combinations of all settings in GRID. Then one setting at a time is changed around the best one by the rule, and
again around the new best. The settings of the 20 and 31 words are one point of the grid like any other. Saved in results_50/tune_*.json; what
is there is not run again.

points       points per sign                                  median    finger median window in ms (also decides the cut)
margin       seconds kept around the sign on top of 0.1 s     share, rotation, movement   weight of fingers, rotation, acceleration
by_movement  points placed where the hand moves               speed     weight of finger speed next to the finger values (speed.py)
hold         alpha of the convolution model for every response of its filters. The other settings: models.py"""
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

from data import JOBS, Clean, arguments, load, plan
import numpy as np
import models
import speed
import tests

TAKES = dict(points=(25, 50, 75, 100), median=(0., 50., 100., 170., 250.), margin=(0., .2, 9.))
CHANNELS = dict(share=(.5, 1., 2., 4.), movement=(0., .25, .5, 1., 2.))
GRID = {
    "convolution": dict(fingers=("cut", "01", "own", "flat"), count=(750, 1500, 3000), length=(5, 7, 9, 13), thirds=(1, 3), hold=(.03, .1, .3, 1.),
                        copies=(0, 2), shake=(.05, .1, .2)) | CHANNELS | TAKES,
    "dtw": dict(fingers=("cut", "01", "own", "flat"), window=(.08, .16, .24)) | CHANNELS | TAKES,
    "fused": dict(table=(0., .25, .5, .75, 1.), price=(.01, .02, .05, .1, .2), pull=(.05, .2, 1.), link=(0., 6., 30.), limits=((0., 1.), (-.25, 1.25), (-.5, 1.5), (-.5, 2.)),
                  window=(.08, .16, .24), fingers=(.5, 1., 2.), movement=(0., .25, .5, 1.)) | TAKES | dict(points=(25, 50)),
}
LATER = {                                                          # only tried around the best one: costly settings, and values beyond the grid
    "convolution": dict(by_movement=(.5, .9), speed=(.5, 1.), shake=(.3, .4), copies=(4,)),
    "dtw": dict(by_movement=(.5, .9), speed=(.5, 1.), window=(.04, .32)),
    "fused": dict(by_movement=(.5,)),
}
RANDOM = {"convolution": 60, "dtw": 40, "fused": 24}               # random combinations, then rounds of one setting at a time until the best stays
ROUNDS = {"convolution": 3, "dtw": 2, "fused": 2}                  # the best, at most this many. The fused DTW gets fewer: 1 to 2 minutes of a core each


_weights, _balanced = {}, tests.balanced


def _remember(y, who):
    """tests.balanced(), worked out once per test: ranking a thousand mixes would ask for the same weights again and again."""
    key = y.tobytes(), who.tobytes()
    if key not in _weights:
        _weights[key] = _balanced(y, who)
    return _weights[key]


tests.balanced = _remember


def spec(part, x):
    """Settings -> spec. Settings that change nothing are left out, so that equal versions have equal specs."""
    x = {k: list(v) if isinstance(v, tuple) else v for k, v in x.items()}
    if not x.get("copies", 1):
        x.pop("shake", None)
    if part == "fused":
        outside = {k: x.pop(k) for k in models.SAMPLING if k in x}
        return models.per_person(dict(kind="fused", **x)) | outside
    if part == "convolution":
        x["alpha"] = round(x.pop("hold") * 2 * x["count"], 3)
    how = x.pop("speed", None)
    x = dict(kind={"convolution": "conv", "dtw": "plain"}[part], **x)
    return x if how is None else speed.with_speed(x, 1., how, 100., "sign")


def name(part, x):
    return f"{part}: " + ", ".join(f"{k} {v}" for k, v in x.items() if not (k == "shake" and not x["copies"]))


def tune(res, part, clean):
    grid, rounds, rg = GRID[part], ROUNDS[part], np.random.default_rng(50)
    tried = [{k: v[rg.integers(len(v))] for k, v in grid.items()} for _ in range(RANDOM[part])]
    known = lambda: {name(part, x): x for x in tried}
    best = None
    for r in range(rounds + 1):
        specs = {n: spec(part, x) for n, x in known().items()}
        res.run(specs, clean)
        first, before = res.ranking(list(specs)), best
        best = known()[first[0]]
        print(f"\n{part}, {'random combinations' if not r else f'round {r}, one setting at a time'}: {len(specs)} versions so far. Best by the rule:")
        res.table(first[:6])
        if best == before:
            return print("The best one did not change any more.")
        if r < rounds:
            tried += [best | {k: v} for k in grid | LATER[part] for v in grid.get(k, ()) + LATER[part].get(k, ()) if best.get(k) != v]


SEEDS = 3                                                         # sets of random filters per convolution version, averaged: less luck
CONVOLUTIONS = ((0,), (1,), (0, 1), (0, 2), (1, 2), (0, 1, 2))     # which of the three best convolution versions, each with another finger input
WITH = {"": (), "dtw 1": (("dtw", 0),), "dtw 2": (("dtw", 1),), "fused": (("fused", 0),), "dtw 1 + fused": (("dtw", 0), ("fused", 0))}
DTW_SHARE = (.1, .2, .3, .4, .5)
SIZE = {"convolution": 1., "dtw": 1., "fused": 30.}                # brings the three kinds of scores to about the same size


def best_versions(one, part, k):
    """The best version by the rule for every finger input, best first: parts that see the fingers differently make different mistakes."""
    groups = {}
    for n in one.r["models"]:
        groups.setdefault(n.split("fingers ")[1].split(",")[0] if part != "fused" else "", []).append(n)
    return sorted((one.ranking(g)[0] for g in groups.values()), key=one.error)[:k]


def _mixes(a):
    """One process makes some of the mixes. -> {name: answers}"""
    p, specs, clean = a
    r = tests.Results(p, "tune_mix")
    r.save = lambda: None
    r.average(specs, clean)
    return {n: r.r["models"][n] for n in specs}


def mix(p, clean):
    """Averages of the best versions of each part. Every convolution version comes with three different sets of random filters. All parts of a mix
    get the sign prepared in the same way (points, median, margin), the way of the best convolution versions. "sure by" = whose score says how
    sure an answer is: the average itself, or the parts' own scores for the named word, added up."""
    res, best = tests.Results(p, "tune_mix"), {}
    for part, k in (("convolution", 3), ("dtw", 2), ("fused", 1)):
        one = tests.Results(p, "tune_" + part)
        names = best_versions(one, part, k)
        print(f"\nBest versions of {part}")
        one.table(names)
        best[part] = [one.r["models"][n]["spec"] for n in names]
    cut = lambda x, inside: {k: v for k, v in x.items() if (k in models.SAMPLING) == inside}
    ways = []
    for x in best["convolution"][:2]:
        ways += [cut(x, True)] if cut(x, True) not in ways else []
    print("\nPreparations: " + "; ".join(f"{chr(97 + i)} = {w}" for i, w in enumerate(ways)), flush=True)
    parts = {}
    for (w, way), (part, xs) in itertools.product(enumerate(ways), best.items()):
        for (i, x), seed in itertools.product(enumerate(xs), range(SEEDS if part == "convolution" else 1)):
            parts[part, i, seed, w] = cut(x, False) | way | ({"seed": seed} if part == "convolution" else {})
    name_of = lambda part, i, seed, w: f"{part} {i + 1}" + (f", filters {seed + 1}" if part == "convolution" else "") + f", preparation {chr(97 + w)}"
    file = p.out / "tune_mix_all.json"
    saved = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    now = dict(code=[tests.code(x) for x in ways], preparations=ways, takes=res.r["takes"])
    done = all(saved.get(k) == v for k, v in now.items())
    res.run({name_of(*k): x for k, x in parts.items()}, clean, keep=not done)       # the scores are only needed for mixing
    print("\nThe parts with these preparations, and how much the random filters matter:")
    res.table([name_of(*k) for k in parts])
    specs, kind_of = {}, {}
    for w, convs, (with_, others) in itertools.product(range(len(ways)), CONVOLUTIONS, WITH.items()):
        for share in DTW_SHARE if others else (0.,):
            use = [("convolution", i, s, w) for i in convs for s in range(SEEDS)] + [(k, i, 0, w) for k, i in others]
            shares = [round((1 - share) / len(convs) / SEEDS, 5)] * (len(convs) * SEEDS) + [round(share / len(others), 5) for _ in others]
            own = [SIZE[k[0]] / (len(convs) * SEEDS if k[0] == "convolution" else len(others)) for k in use]      # each kind counts the same
            sure = {"the average": None, "convolution": [x if k[0] == "convolution" else 0. for k, x in zip(use, own)]}
            if others:
                sure |= {"DTW": [x if k[0] != "convolution" else 0. for k, x in zip(use, own)], "both": own}
            for how, judge in sure.items():
                n = "convolution " + "+".join(str(i + 1) for i in convs) + (f", {share:.0%} {with_}" if others else "") + f", preparation {chr(97 + w)}, sure by {how}"
                specs[n] = dict(kind="average", models=[parts[k] for k in use], shares=shares, judge=judge) | ways[w]
                kind_of[n] = "convolution" + (f" + {with_}" if others else "")
    # Only the answers of the best mixes are kept, the errors of all of them in tune_mix_all.json: every answer of every mix would be 60 MB.
    if not done or saved["mixes"] != list(specs):
        single, names = dict(res.r["models"]), list(specs)
        with ProcessPoolExecutor(min(JOBS, 6)) as pool:
            for got in pool.map(_mixes, [(p, {n: specs[n] for n in names[i::12]}, clean) for i in range(12)]):
                res.r["models"] |= got
        show = dict(first=res.ranking()[:12], kinds=[res.ranking([n for n in names if kind_of[n] == k])[0] for k in dict.fromkeys(kind_of.values())])
        errors = {n: [round(100 * res.error(n, [t]), 2) for t in tests.ALL] for n in names}
        file.write_text(json.dumps(now | show | dict(mixes=names, tests=tests.ALL, errors=errors)), encoding="utf-8")
        res.r["models"] = {n: m for n, m in res.r["models"].items() if n in single and n not in specs or n in show["first"] + show["kinds"]}
        res.save()
    show = json.loads(file.read_text(encoding="utf-8"))
    print(f"\n{len(specs)} mixes. The first 12 by the rule:")
    res.table(show["first"])
    print("\nBest of every kind of mix")
    res.table(show["kinds"])
    res.by_person(show["first"][:1])
    res.mistakes(show["first"][0])


def main():
    ap = arguments("Settings of the best models")
    ap.add_argument("part", choices=(*GRID, "mix"))
    a = ap.parse_args()
    p = plan(a)
    clean = [Clean(r, t) for r, t in load(p)]
    mix(p, clean) if a.part == "mix" else tune(tests.Results(p, "tune_" + a.part), a.part, clean)


if __name__ == "__main__":
    main()
