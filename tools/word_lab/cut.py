"""Training takes only: does "no median" help through the finger values or through the cut?

    python tools\\word_lab\\cut.py          about 2 minutes; writes results_50/cut.json

The median window (setting "median" in tune.py) changes two things at once: the finger values the model compares, and where the sign is
cut out of the recording. Here each gets its own window: 170 ms (as now) or none. For information: the choice is made with tune.py, where
the setting "margin" makes the cut longer directly."""
import json
import os
from concurrent.futures import ProcessPoolExecutor

from data import JOBS, THREADS, Clean, Data, arguments, load, plan
import numpy as np
import models
import tests

NAMES = ("Fused DTW", "DTW and convolution, averaged", "DTW, finger values limited to 0-1")
WINDOWS = ((170., 170.), (0., 170.), (170., 0.), (0., 0.))         # finger values, cut


def job(a):
    clean, name, values, cut, part = a
    trim = Clean.trim
    Clean.trim = lambda c, vo, vc, v=None: trim(c, vo, vc, c.volts(cut))
    try:
        d = Data(clean, 50, False, values)
    finally:
        Clean.trim = trim
    y, who, r = d.S["y"], d.S["who"], tests.run(lambda: models.make(models.SPECS[name]), d, part)
    bad = {t: (np.array(s) != y[r["take"][t]], np.array(r["take"][t])) for t, s in r["said"].items()}
    if "untaught" in r:
        bad["untaught"] = np.array(r["untaught"]["passed"]), np.array(r["untaught"]["take"])
    out = {t: [int(b.sum()), len(b), float(tests.balanced(y[i], who[i]) @ b)] for t, (b, i) in bad.items()}      # mistakes, signs, balanced error
    return f"{name}, values {values:.0f} ms, cut {cut:.0f} ms", out, float(np.mean(d.S["seconds"]))


def main():
    p = plan(arguments("Median window for the finger values and for the cut, separately").parse_args())
    clean = [Clean(r, t) for r, t in load(p)]
    os.environ.update({k: "1" for k in THREADS})
    got = {}
    with ProcessPoolExecutor(JOBS) as pool:
        for name, mistakes, seconds in pool.map(job, [(clean, n, v, c, q) for n in NAMES for v, c in WINDOWS for q in tests.PARTS]):
            got.setdefault(name, {"seconds": seconds}).update(mistakes)
    for name, r in got.items():
        have = [t for t in tests.ALL if t in r]                        # one person alone (--practice) has no "new person"
        r["normal use"], r["average error"] = (float(np.mean([r[t][2] for t in ts])) for ts in (tests.NORMAL, have))
        print(f"{name:62} {r['seconds']:.2f} s per sign, mistakes: " + ", ".join(f"{t} {r[t][0]}/{r[t][1]}" for t in have) +
              f"; balanced error: normal use {100 * r['normal use']:.2f}%, average {100 * r['average error']:.2f}%")
    (p.out / "cut.json").write_text(json.dumps(got, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
