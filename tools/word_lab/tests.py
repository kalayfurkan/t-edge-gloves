"""Six tests on real recordings, takes 1-4 only. A tested take never meets a training take of its own word from its own wearing.

  fresh       Each wearing in turn is tested, the model learns from all other wearings. Normal use.
  old         The same, but the tested wearing's open and fist volts are replaced by the average of the other wearings:
              the glove was put on and not calibrated.
  one take    Taught with a single take per word (first all 1st takes, then all 2nd takes, ...), tested on the others.
  two takes   The same with two takes per word.
  added       Words taught on different days. Half of the words were taught in two wearings, the other half in two others, one of
              which is the tested one. So the wrong words already know today's glove and the right words do not.
  untaught    Four words at a time are never taught, then signed. A limit lets 95% of the taught signs pass; every untaught
              sign that also passes is a mistake.

The average error is the mean of the six error rates. The current pick is replaced only by a model with a lower average error AND
p < 0.01 (see chance())."""
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from data import JOBS, THREADS, Data, fingerprint
import numpy as np
import models

TESTS = ("fresh", "old", "one take", "two takes", "added")
ALL = TESTS + ("untaught",)


def allowed(S, tr, te):
    """Test takes whose word was taught, but not in the same wearing."""
    same = S["y"][te][:, None] == S["y"][tr][None]
    wear = S["wear"][te][:, None] == S["wear"][tr][None]
    return te[same.any(1) & ~(same & wear).any(1)]


def series(S):
    """Words that share wearings were recorded together. -> one list of word indices per series."""
    left, out = set(S["y"].tolist()), []
    while left:
        grp, wears = {min(left)}, set()
        while True:
            w2 = set(S["wear"][np.isin(S["y"], list(grp))].tolist())
            g2 = set(S["y"][np.isin(S["wear"], list(w2))].tolist())
            if g2 == grp and w2 == wears:
                break
            grp, wears = g2, w2
        out.append(sorted(grp))
        left -= grp
    return out


def jobs(S):
    """[(training takes, [(test, tested takes), ...])]: one entry per training."""
    n, y, num = np.arange(len(S)), S["y"], S["number"]
    numbers, out = sorted(set(num.tolist())), []
    for w in np.unique(S["wear"]):
        tr = n[S["wear"] != w]
        te = allowed(S, tr, n[S["wear"] == w])
        if len(te):
            out.append((tr, [("fresh", te), ("old", te)]))
    for k, name in ((1, "one take"), (2, "two takes")):
        for c in itertools.combinations(numbers, k):
            tr = n[np.isin(num, c)]
            out.append((tr, [(name, allowed(S, tr, n[~np.isin(num, c)]))]))
    if len(numbers) >= 4:
        rg = np.random.default_rng(1)
        for words in series(S):
            others = n[~np.isin(y, words)]
            for _ in range(2):
                mix = rg.permutation(words)
                for A in (mix[::2], mix[1::2]):
                    for r in numbers:
                        for ab in itertools.combinations([k for k in numbers if k != r], 2):
                            mine = np.isin(y, A)
                            rest = np.isin(y, words) & ~mine
                            tr = np.sort(np.r_[others, n[mine & np.isin(num, ab)], n[rest & ~np.isin(num, ab)]])
                            out.append((tr, [("added", allowed(S, tr, n[mine & (num == r)]))]))
    return out


def word_groups(nw):
    return np.array_split(np.random.default_rng(3).permutation(nw), max(2, round(nw / 4)))


def untaught(mk, S, nw):
    """-> confidence of taught signs, [confidence, take] of untaught signs."""
    n, known, unknown = np.arange(len(S)), [], []
    for w in np.unique(S["wear"]):
        te = n[S["wear"] == w]
        for g in word_groups(nw):
            tr = n[(S["wear"] != w) & ~np.isin(S["y"], g)]
            best = mk().fit(S.take(tr), nw).score(S.take(te)).max(1)
            new = np.isin(S["y"][te], g)
            known += best[~new & np.isin(S["y"][te], S["y"][tr])].tolist()
            unknown += [(b, int(i)) for b, i in zip(best[new], te[new])]
    return known, unknown


def milliseconds(m, S):
    for i in range(3):
        m.score(S.take([i]))
    t = time.perf_counter()
    for i in range(20):
        m.score(S.take([i % len(S)]))
    return (time.perf_counter() - t) / 20 * 1000


def run(mk, d, part=None):
    """All tests for one model, or one of the three PARTS of them. -> dict that can be saved as json."""
    S, nw, r = d.S, len(d.words), dict(said={}, take={})
    mk().prepare(S)
    mk().prepare(d.old)
    for tr, tests in jobs(S):
        if part not in (None, "added" if tests[0][0] == "added" else "basic"):
            continue
        try:
            m = mk().fit(S.take(tr), nw)
        except np.linalg.LinAlgError:                              # cannot learn from so few takes: the table shows "-"
            continue
        for name, te in tests:
            if len(te):
                r["said"].setdefault(name, []).extend(m.score((d.old if name == "old" else S).take(te)).argmax(1).tolist())
                r["take"].setdefault(name, []).extend(te.tolist())
    if part in (None, "untaught"):
        known, new = untaught(mk, S, nw)
        limit = float(np.percentile(known, 5))
        r["untaught"] = dict(limit=limit, passed=[int(b >= limit) for b, _ in new], take=[i for _, i in new])
    if part in (None, "basic"):
        r["ms"] = round(milliseconds(mk().fit(S, nw), S), 2)
    return r


# Every model is cut into three parts, each running in a process of its own on one core. That is faster than one model on many
# cores, because every single training is small.
PARTS = ("added", "untaught", "basic")
_clean, _data = None, {}


def _start(clean):
    global _clean
    _clean = clean


def _work(name, spec, part):
    t0, key = time.time(), models.sampling(spec)
    if key not in _data:
        _data[key] = Data(_clean, *key)
    return name, part, run(lambda: models.make(spec), _data[key], part), time.time() - t0


# ------------------------------------------------------------------------------------------------ results
class Results:
    """results/<name>.json: every answer of every model, so that nothing has to be run again to look at it differently."""

    def __init__(s, plan, name):
        s.file = plan.out / f"{name}.json"
        s.r = json.loads(s.file.read_text(encoding="utf-8")) if s.file.exists() else {}
        s.code = fingerprint()

    def run(s, specs, clean):
        """Runs what is not there yet: a model already done with the same code, settings and takes is kept."""
        takes = [c.rec.path.stem for c in clean]
        if s.r.get("takes") != takes:
            words = sorted({c.rec.word for c in clean})
            s.r = dict(takes=takes, words=words, word=[words.index(c.rec.word) for c in clean], models={})
        done = s.r["models"]
        todo = {n: x for n, x in specs.items() if n not in done or done[n]["code"] != s.code or done[n]["spec"] != x}
        if not todo:
            return
        before = {k: os.environ.get(k) for k in THREADS}
        os.environ.update({k: "1" for k in THREADS})                # read by the new processes when they start
        try:
            got = {n: {} for n in todo}
            with ProcessPoolExecutor(min(JOBS, 3 * len(todo)), initializer=_start, initargs=(clean,)) as pool:
                for f in as_completed([pool.submit(_work, n, x, q) for q in PARTS for n, x in todo.items()]):
                    name, part, r, seconds = f.result()
                    got[name][part] = r, seconds
                    if len(got[name]) < len(PARTS):
                        continue
                    r = [got[name][q][0] for q in PARTS]
                    done[name] = dict(said=r[0]["said"] | r[2]["said"], take=r[0]["take"] | r[2]["take"], untaught=r[1]["untaught"], ms=r[2]["ms"],
                                      spec=todo[name], code=s.code)
                    s.file.write_text(json.dumps(s.r), encoding="utf-8")
                    print(f"   {name}: {sum(x[1] for x in got[name].values()):.0f} s of one core", flush=True)
        finally:
            for k, v in before.items():
                os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)

    def wrong(s, name, test):
        """-> [0 or 1 per case], word index per case"""
        m, y = s.r["models"][name], np.array(s.r["word"])
        if test == "untaught":
            u = m["untaught"]
            return np.array(u["passed"]), y[u["take"]]
        at = np.array(m["take"][test])
        return (np.array(m["said"][test]) != y[at]).astype(int), y[at]

    def tests(s, *names):
        return [t for t in ALL if all((t in s.r["models"][n]["said"] or (t == "untaught" and "untaught" in s.r["models"][n])) for n in names)]

    def error(s, name, tests=None):
        return float(np.mean([s.wrong(name, t)[0].mean() for t in tests or s.tests(name)]))

    def chance(s, a, b):
        """How often a gap this big in the average error would appear if a and b were equally good: every word's difference is
        added or subtracted at random (20,000 times). Whole words are flipped because takes of one word fail together."""
        tests, gap = s.tests(a, b), np.zeros(len(s.r["words"]))
        for t in tests:
            (wa, y), (wb, _) = s.wrong(a, t), s.wrong(b, t)
            np.add.at(gap, y, (wb - wa) / len(y) / len(tests))
        flips = np.random.default_rng(0).choice([-1, 1], (20000, len(gap))) @ gap
        return float((np.abs(flips) >= abs(gap.sum()) - 1e-12).mean())

    def table(s, names=None, against=None):
        names = names or list(s.r["models"])
        w = max(map(len, names)) + 2
        print(f"\n{'signs right':{w}}" + "".join(f"{t:>14}" for t in TESTS) + f"{'untaught let in':>17}{'average error':>15}{'ms/sign':>9}" + (f"{'chance':>9}" if against else ""))
        for n in names:
            row, have = f"{n:{w}}", s.tests(n)
            for t in TESTS:
                x = s.wrong(n, t)[0] if t in have else None
                row += f"{'-' if x is None else f'{len(x) - x.sum()}/{len(x)}':>14}"
            x = s.wrong(n, "untaught")[0] if "untaught" in have else None
            row += f"{'-' if x is None else f'{x.sum()}/{len(x)}':>17}{f'{100 * s.error(n):.2f}%' if have == list(ALL) else '-':>15}{s.r['models'][n]['ms']:>9.1f}"
            print(row + (f"{s.chance(n, against):>9.3f}" if against and n != against else ""))

    def pick(s, current, names=None):
        """The rule from the top of this file."""
        better = [n for n in names or s.r["models"] if n != current and set(s.tests(n)) == set(s.tests(current)) and s.error(n) < s.error(current) and s.chance(n, current) < .01]
        return min(better, key=s.error) if better else current

    def mistakes(s, name, tests=("fresh", "old")):
        m, words = s.r["models"][name], s.r["words"]
        for t in tests:
            if t in m["said"]:
                bad = [(s.r["takes"][i], words[k]) for i, k in zip(m["take"][t], m["said"][t]) if k != s.r["word"][i]]
                print(f"   {name}, {t}: " + (", ".join(f"{a[:-16]} {a[-15:]} read as {b}" for a, b in bad) or "no mistakes"))
