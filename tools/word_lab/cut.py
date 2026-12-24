"""Takes 1-4 only: does "no median" help through the finger values or through the cut?

    python tools\\word_lab\\cut.py          about 1 minute; writes results/cut.json

The median window (tune.py, part median) changes two things at once: the finger values the model compares, and where the sign is
cut out of the recording. Here each gets its own window: 170 ms (as now) or none. Written after seeing the tune.py results, so
it gives a lead for new recordings, not a reason to change the pick."""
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
    y, r = d.S["y"], tests.run(lambda: models.make(models.SPECS[name]), d, part)
    out = {t: [int((np.array(s) != y[r["take"][t]]).sum()), len(s)] for t, s in r["said"].items()}
    if "untaught" in r:
        out["untaught"] = [sum(r["untaught"]["passed"]), len(r["untaught"]["passed"])]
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
        r["average error"] = float(np.mean([r[t][0] / r[t][1] for t in tests.ALL]))
        print(f"{name:62} {r['seconds']:.2f} s per sign, mistakes: " + ", ".join(f"{t} {r[t][0]}/{r[t][1]}" for t in tests.ALL) + f", average error {100 * r['average error']:.2f}%")
    (p.out / "cut.json").write_text(json.dumps(got, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
