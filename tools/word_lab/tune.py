"""Step 2: one thing changed at a time. Takes 1-4 only, saved in results/tune.json.

    python tools\\word_lab\\tune.py                 all three parts
    python tools\\word_lab\\tune.py settings        22 changes to the settings of the fused DTW
    python tools\\word_lab\\tune.py sampling        25 to 150 points per sign, and points placed by movement instead of evenly in time
    python tools\\word_lab\\tune.py median          finger readings with a median window of 0 to 350 ms (today 170)

The median window also decides where the still hand is cut off. With 0 ms, sensor noise can look like movement, so signs come out longer.
A setting that counts points (DTW window, smoothing, filter spacing) is a share of the sign, so it grows along with the points.
"Fused DTW, fingers only" ignores rotation and movement. It is no candidate: it makes more mistakes, so it shows small differences
in the finger readings that the full model hides. Many versions are compared, so some will look better by luck: the pick changes
only by the rule at the top of tests.py."""
from data import Clean, arguments, load, plan
import models
import tests

CHANGES = {
    "flat hand corrects 0%": dict(table=0.), "flat hand corrects 25%": dict(table=.25), "flat hand corrects 75%": dict(table=.75),
    "correction per word: none": dict(price=None), "correction price .02": dict(price=.02), "correction price .1": dict(price=.1), "correction price .2": dict(price=.2),
    "wearings pulled together less (pull 1)": dict(pull=1.), "wearings pulled together more (pull .05)": dict(pull=.05),
    "flat hand links wearings: no": dict(link=0.), "flat hand links wearings: 5x": dict(link=30.), "flat hand links wearings: 20x": dict(link=120.),
    "finger values limited to 0..1": dict(limits=(0., 1.)), "finger values limited to -.5..2": dict(limits=(-.5, 2.)),
    "fingers count half": dict(fingers=.5), "fingers count double": dict(fingers=2.),
    "rotation counts half": dict(rotation=.5), "rotation counts double": dict(rotation=2.),
    "no movement": dict(movement=0.), "movement counts double": dict(movement=1.),
    "DTW window 8%": dict(window=.08), "DTW window 24%": dict(window=.24),
}
SETTINGS = {models.PICK: models.SPECS[models.PICK]} | {f"Fused DTW, {k}": dict(kind="fused", **v) for k, v in CHANGES.items()}
SPECS = {n: models.SPECS[n] for n in ("Fused DTW", "DTW and convolution, averaged", "DTW, finger values limited to 0-1", "DTW in the recorder now")}
SPECS["Fused DTW, fingers only"] = dict(kind="fused", rotation=0., movement=0.)
MEDIANS, NUMBERS = (0, 50, 100, 170, 250, 350), (25, 50, 75, 100, 150)
PLACES = {"evenly in time": 0., "half by movement": .5, "90% by movement": .9}


def versions(part):
    """-> {model: ({name: spec}, name of today's version)}"""
    out = {}
    for n, spec in SPECS.items():
        today, _, _, _ = models.sampling(spec)
        if part == "median":
            v = {f"{n}, median {m} ms": spec | {"median": float(m)} for m in MEDIANS}
            out[n] = v, f"{n}, median 170 ms"
            continue
        v = {f"{n}, {k} points": spec | {"points": k} for k in NUMBERS}
        if spec["kind"] != "recorder":                            # the recorder's own code can only place points evenly
            v |= {f"{n}, {k} points {p}": spec | {"points": k, "by_movement": x} for k in (25, 50) for p, x in PLACES.items() if x}
        out[n] = v, f"{n}, {today} points"
    return out


def main():
    ap = arguments("Settings, samplings and median windows")
    ap.add_argument("part", nargs="?", choices=("settings", "sampling", "median"))
    a = ap.parse_args()
    p = plan(a)
    clean = [Clean(r, t) for r, t in load(p)]
    res = tests.Results(p, "tune")
    for part in (a.part,) if a.part else ("settings", "sampling", "median"):
        groups = {"": (SETTINGS, models.PICK)} if part == "settings" else versions(part)
        specs = {k: v for g, _ in groups.values() for k, v in g.items()}
        print(f"\n{part}: {len(specs)} versions", flush=True)
        res.run(specs, clean)
        for g, today in groups.values():
            res.table(list(g), against=today)
            print(f"By the rule in tests.py: {res.pick(today, list(g))}")


if __name__ == "__main__":
    main()
