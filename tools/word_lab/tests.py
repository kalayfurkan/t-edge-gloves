"""Seven tests on real recordings of both people, training takes only. A tested take never meets a training take of its own word from its own
wearing, and no model is told who is signing.

Normal use: both people are known and the glove was calibrated just before.
  fresh       Each wearing in turn is tested, the model learns from all other wearings of both people.
  added       The same, but the model also learned half of the words of the tested wearing. The other half is tested, then the halves swap.
              So the wrong words know today's glove and the right word does not. The final test is built like this.
Harder on purpose
  old         As fresh, but the tested wearing's open and fist volts are replaced by the average of the other wearings:
              the glove was put on and not calibrated.
  one take    Taught with a single take per word and person, drawn at random, tested on the others. Four draws.
  two takes   The same with two takes per word and person, from two wearings.
  new person  Taught by one person, tested on the other. Both ways.
  untaught    Four words at a time are never taught, then signed. A limit lets 95% of the taught signs pass; every untaught sign that also
              passes is a mistake. To save time a fifth of the wearings is left out at once here, not one.

Error rates are balanced: both people count the same, and every word of a person counts the same, however many takes it has.

THE RULE FOR CHOOSING, written on 30 December 2026 before any model was compared on the 50 words
  1. Normal use comes first: the average of "fresh" and "added". Every model within 1 percentage point of the lowest one (half a sign in a
     test of 50) counts as equally good there.
  2. Of these, the model with the lowest average error over all seven tests is chosen.
  3. A model that needs more than 0.5 s per sign on one core is out.
The same rule chooses the settings (tune.py). No result, setting or pick from the 20 or 31 words has a say, and neither have the test takes."""
import hashlib
import itertools
import json
import os
import pickle
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace

from data import JOBS, THREADS, Data, Set, fingerprint
import numpy as np
import models

MADE = ("lin", "cut", "01", "flat", "own", "rest", "motion", "seconds", "recorder", "speed", "speed own", "y", "who", "wear", "number", "id")   # what a take brings along
NORMAL = ("fresh", "added")
TESTS = NORMAL + ("old", "one take", "two takes", "new person")
ALL = TESTS + ("untaught",)
SAME, SLOW = .01, 500.                                             # the rule: equally good in normal use, ms per sign


# ----------------------------------------------------------------------------------------------- who counts how much
def balanced(y, who):
    """One weight per case: both people count the same, and so does every word of a person."""
    u, cell, n = np.unique(np.stack([who, y]), axis=1, return_inverse=True, return_counts=True)
    words_of = np.bincount(u[0])
    return 1 / n[cell.ravel()] / words_of[who] / (words_of > 0).sum()


def limit(confidence, weight, rejected=.05):
    """The confidence that all but this share of the taught signs reach."""
    o = np.argsort(confidence)
    return float(np.asarray(confidence)[o][np.searchsorted(np.cumsum(weight[o]) / weight.sum(), rejected)])


# ----------------------------------------------------------------------------------------------- what is taught, what is tested
def allowed(S, tr, te):
    """Test takes whose word was taught, but not in the same wearing."""
    same = S["y"][te][:, None] == S["y"][tr][None]
    wear = S["wear"][te][:, None] == S["wear"][tr][None]
    return te[same.any(1) & ~(same & wear).any(1)]


def few(S, k, rg):
    """k takes per word and person, from k different wearings, or as many as there are."""
    out = []
    for p, w in itertools.product(np.unique(S["who"]), np.unique(S["y"])):
        used = []
        for i in rg.permutation(np.where((S["who"] == p) & (S["y"] == w))[0]):
            if S["wear"][i] not in S["wear"][used] and len(used) < k:
                used.append(int(i))
        out += used
    return np.sort(out)


def jobs(S, draws=4):
    """[(part, training takes, [(test, tested takes), ...])]: one entry per training."""
    n, y, who, wear, out = np.arange(len(S)), S["y"], S["who"], S["wear"], []
    for w in np.unique(wear):
        tr = n[wear != w]
        out.append(("basic", tr, [("fresh", allowed(S, tr, n[wear == w])), ("old", allowed(S, tr, n[wear == w]))]))
    for k, name in ((1, "one take"), (2, "two takes")):
        rg = np.random.default_rng(k)
        for _ in range(draws):
            tr = few(S, k, rg)
            out.append(("basic", tr, [(name, allowed(S, tr, np.setdiff1d(n, tr)))]))
    if len(np.unique(who)) > 1:
        for p in np.unique(who):
            tr = n[who != p]
            out.append(("basic", tr, [("new person", allowed(S, tr, n[who == p]))]))
    rg = np.random.default_rng(1)
    for w in np.unique(wear):
        words = rg.permutation(np.unique(y[wear == w]))
        if len(words) >= 10:                                       # a smaller wearing cannot teach much about today's glove
            for half in (words[::2], words[1::2]):
                asked = (wear == w) & np.isin(y, half)
                out.append(("added", n[~asked], [("added", allowed(S, n[~asked], n[asked]))]))
    return [(part, tr, [(t, te) for t, te in tests if len(te)]) for part, tr, tests in out]


def word_groups(nw):
    return np.array_split(np.random.default_rng(3).permutation(nw), max(2, round(nw / 4)))


def wearing_groups(S, k=5):
    """The wearings in k groups with about equally many takes of each person."""
    k = min(k, len(np.unique(S["wear"])))
    out, load = [[] for _ in range(k)], np.zeros((k, S["who"].max() + 1))
    for w in sorted(np.unique(S["wear"]), key=lambda w: (-(S["wear"] == w).sum(), w)):
        p = S["who"][S["wear"] == w][0]
        g = min(range(k), key=lambda g: (load[g, p], load[g].sum()))
        out[g].append(w)
        load[g, p] += (S["wear"] == w).sum()
    return out


def untaught(mk, S, nw, keep=None):
    """-> (confidence, take) of taught signs, (confidence, take) of untaught signs. keep: dict that also gets all scores."""
    n, known, new = np.arange(len(S)), [], []
    for wears in wearing_groups(S):
        te = n[np.isin(S["wear"], wears)]
        for g in word_groups(nw):
            tr = n[~np.isin(S["wear"], wears) & ~np.isin(S["y"], g)]
            m = mk().fit(S.take(tr), nw)
            out = np.isin(S["y"][te], g)
            taught = ~out & np.isin(S["y"][te], S["y"][tr])
            if keep is None:
                _, sure = m.answer(S.blind(te))
            else:
                x = m.score(S.blind(te))
                sure = x.max(1)
                for k, q in (("known", taught), ("new", out)):
                    keep.setdefault(k, []).append(x[q].astype(np.float32))
                    keep.setdefault(k + " take", []).append(te[q])
            known += [(float(b), int(i)) for b, i in zip(sure[taught], te[taught])]
            new += [(float(b), int(i)) for b, i in zip(sure[out], te[out])]
    return known, new


def milliseconds(m, S):
    for i in range(3):
        m.answer(S.blind([i]))                                     # without prepare(): everything a new take needs is counted
    t = time.perf_counter()
    for i in range(20):
        m.answer(S.blind([i * len(S) // 20]))
    return (time.perf_counter() - t) / 20 * 1000


def judge(S, known, new, people):
    """known, new: (confidence, take) pairs. -> which untaught signs pass the limit that lets 95% of the taught ones pass."""
    (b, i), (c, k) = (map(np.array, zip(*x)) for x in (known, new))
    w = balanced(S["y"][i], S["who"][i])
    at = limit(b, w)
    passed = {people[p]: float(w[S["who"][i] == p] @ (b[S["who"][i] == p] >= at) / w[S["who"][i] == p].sum()) for p in np.unique(S["who"])}
    return dict(limit=at, passed=(c >= at).astype(int).tolist(), take=k.tolist(), taught_passed=passed)


def run(mk, d, part=None, keep=None):
    """All tests for one model, or one of the PARTS of them. -> dict that can be saved as json. keep: dict that also gets all scores."""
    S, nw, r = d.S, len(d.words), dict(said={}, take={})
    mk().prepare(S)
    mk().prepare(d.old, S)
    for p, tr, tests in jobs(S):
        if part not in (None, p):
            continue
        m = mk().fit(S.take(tr), nw)
        for name, te in tests:
            asked = (d.old if name == "old" else S).blind(te)
            if keep is None:
                said = m.answer(asked)[0]
            else:
                x = m.score(asked)
                said = x.argmax(1)
                keep.setdefault(name, []).append(x.astype(np.float32))
            r["said"].setdefault(name, []).extend(said.tolist())
            r["take"].setdefault(name, []).extend(te.tolist())
    if part in (None, "untaught"):
        r["untaught"] = judge(S, *untaught(mk, S, nw, keep), d.people)
    if part in (None, "basic"):
        r["ms"] = round(milliseconds(mk().fit(S, nw), Set({k: v for k, v in S.a.items() if k in MADE})), 2)
    return r


# Every process runs on one core, because every single training is small. A few models are cut into three parts, so that all cores have
# work; when there are more models than cores, each model stays in one process, which then prepares its features only once.
PARTS = ("untaught", "basic", "added")
TEMP = os.path.join(tempfile.gettempdir(), "word_lab")             # arrays and scores that can be made again at any time
_clean, _data = None, {}


def temp(kind, key):
    os.makedirs(os.path.join(TEMP, kind), exist_ok=True)
    return os.path.join(TEMP, kind, hashlib.sha256(json.dumps(key).encode()).hexdigest()[:24])


def _start(file):
    """The takes are only read by a process that has to prepare arrays."""
    global _clean
    _clean = file


def _takes():
    global _clean
    if isinstance(_clean, str):
        with open(_clean, "rb") as f:
            _clean = pickle.load(f)
    return _clean


def code(spec):
    """Fingerprint of all files that decide this model's answers."""
    import speed
    kinds = json.dumps(spec)
    return fingerprint() + (fingerprint("speed.py") if speed.has_speed(spec) else "") + (fingerprint("old_ideas.py") if "old idea" in kinds else "")


def make(spec):
    import speed
    return speed.make(spec)                                        # = models.make() for models without finger speed


def arrays(clean, spec, names=None):
    """The takes as this model needs them. Kept in the temp folder, because many models share them and preparing them takes seconds.
    clean: the takes, or a function that reads them; then names = their file names."""
    import speed
    how = models.sampling(spec) + ((*speed.preparation(spec),) if speed.has_speed(spec) else ())
    file = temp("arrays", [fingerprint("data.py", "../dtw_core.py", "../model_lab.py", "speed.py"), how, names or [c.rec.path.stem for c in clean]])
    if file not in _data:
        if os.path.exists(file):
            with open(file, "rb") as f:
                _data[file] = pickle.load(f)
        else:
            clean = clean() if callable(clean) else clean
            d = Data(clean, *models.sampling(spec))
            if speed.has_speed(spec):
                speed.add_to(d, clean, *speed.preparation(spec))
            d.clean = None                                         # the raw takes are not needed any more
            with open(f"{file}.{os.getpid()}", "wb") as f:
                pickle.dump(d, f)
            try:
                os.replace(f.name, file)
            except PermissionError:                                # another process is reading or writing the same arrays
                os.remove(f.name)
            _data[file] = d
        while len(_data) > 2:
            _data.pop(next(iter(_data)))
    d = _data[file]
    return SimpleNamespace(**vars(d) | dict(S=d.S.take(range(len(d.S))), old=d.old.take(range(len(d.old)))), other_calibration=d.other_calibration)   # features a model adds are not kept


def _prepare(spec, names):
    arrays(_takes, spec, names)


def _work(name, spec, parts, names, keep):
    t0, d, out = time.time(), arrays(_takes, spec, names), {}
    for part in parts:
        scores = {} if keep else None
        out[part] = run(lambda: make(spec), d, part, scores)
        if keep:
            np.savez(f"{keep} {part}.npz", **{k: np.concatenate(v) for k, v in scores.items()})
    return name, out, time.time() - t0


# ------------------------------------------------------------------------------------------------ results
class Results:
    """results_50/<name>.json: every answer of every model, so that nothing has to be run again to look at it differently."""

    def __init__(s, plan, name):
        s.file = plan.out / f"{name}.json"
        s.r = json.loads(s.file.read_text(encoding="utf-8")) if s.file.exists() else {}

    def _open(s, specs, clean):
        """-> what is not there yet: a model already done with the same code, settings and takes is kept."""
        takes = [c.rec.path.stem for c in clean]
        if s.r.get("takes") != takes:
            words, people = sorted({c.rec.word for c in clean}), sorted({c.rec.who for c in clean})
            s.r = dict(takes=takes, words=words, word=[words.index(c.rec.word) for c in clean], people=people, who=[people.index(c.rec.who) for c in clean], models={})
        done = s.r["models"]
        return {n: x for n, x in specs.items() if n not in done or done[n]["code"] != code(x) or done[n]["spec"] != x}

    def scores(s, spec):
        """File name (without the part) where the scores of a single model are kept for averages."""
        return temp("scores", [code(spec), spec, s.r["takes"]])

    def run(s, specs, clean, keep=False):
        """Runs every model that is not there yet. keep: also store all scores, so that average() can mix this model with others."""
        todo = s._open(specs, clean)
        if keep:
            todo |= {n: x for n, x in specs.items() if not all(os.path.exists(f"{s.scores(x)} {q}.npz") for q in PARTS)}
        if not todo:
            return
        import speed
        t0, before, done = time.time(), {k: os.environ.get(k) for k in THREADS}, s.r["models"]
        takes = temp("takes", s.r["takes"])
        if not os.path.exists(takes):
            with open(takes, "wb") as f:
                pickle.dump(clean, f)
        os.environ.update({k: "1" for k in THREADS})                # read by the new processes when they start
        try:
            got, spent, cuts = {n: {} for n in todo}, dict.fromkeys(todo, 0.), [PARTS] if len(todo) > 2 * JOBS else [(q,) for q in PARTS]
            with ProcessPoolExecutor(min(JOBS, 3 * len(todo)), initializer=_start, initargs=(takes,)) as pool:
                kinds = {json.dumps([models.sampling(x), speed.has_speed(x) and speed.preparation(x)]): x for x in todo.values()}
                for f in [pool.submit(_prepare, x, s.r["takes"]) for x in kinds.values()]:          # each kind of arrays once, before anyone needs it
                    f.result()
                for f in as_completed([pool.submit(_work, n, x, q, s.r["takes"], s.scores(x) if keep else None) for n, x in todo.items() for q in cuts]):
                    name, r, seconds = f.result()
                    got[name] |= r
                    spent[name] += seconds
                    if len(got[name]) < len(PARTS):
                        continue
                    u, a, b = (got[name][q] for q in ("untaught", "added", "basic"))
                    done[name] = dict(said=a["said"] | b["said"], take=a["take"] | b["take"], untaught=u["untaught"], ms=b["ms"], spec=todo[name], code=code(todo[name]))
                    s.save()
                    print(f"   {time.time() - t0:5.0f} s  {name}: normal use {100 * s.normal(name):.2f}, average {100 * s.error(name):.2f} ({spent[name]:.0f} s of one core)", flush=True)
        finally:
            for k, v in before.items():
                os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)

    def save(s):
        s.file.write_text(json.dumps(s.r), encoding="utf-8")

    def average(s, specs, clean):
        """The same as run() for averages whose parts were run with keep=True: mixes the stored scores, takes milliseconds."""
        todo, S, stored = s._open(specs, clean), dict(y=np.array(s.r["word"]), who=np.array(s.r["who"])), {}

        def part(x):
            key = s.scores(x)
            if key not in stored:
                stored[key] = {k: v for q in PARTS for k, v in np.load(f"{key} {q}.npz").items()}
            return stored[key]
        of = {json.dumps(m["spec"]): m for m in s.r["models"].values()}
        for n, x in todo.items():
            parts, first, m = [part(q) for q in x["models"]], of[json.dumps(x["models"][0])], make(x)
            r = dict(said={}, take=first["take"])
            for t in first["said"]:
                r["said"][t] = m.join([q[t] for q in parts]).argmax(1).tolist()
            sure = []
            for k in ("known", "new"):
                word, c = m.decide([q[k] for q in parts])
                sure.append(list(zip(c.tolist(), parts[0][k + " take"].tolist())))
            s.r["models"][n] = r | dict(untaught=judge(S, *sure, s.r["people"]), ms=round(sum(of[json.dumps(q)]["ms"] for q in x["models"]), 2), spec=x, code=code(x))
        if todo:
            s.save()

    def wrong(s, name, test):
        """-> per case: 0 or 1, word index, person index, weight"""
        m, y, who = s.r["models"][name], np.array(s.r["word"]), np.array(s.r["who"])
        at = np.array(m["untaught"]["take"] if test == "untaught" else m["take"][test])
        bad = np.array(m["untaught"]["passed"]) if test == "untaught" else (np.array(m["said"][test]) != y[at]).astype(int)
        return bad, y[at], who[at], balanced(y[at], who[at])

    def tests(s, *names):
        return [t for t in ALL if all((t in s.r["models"][n]["said"] or (t == "untaught" and "untaught" in s.r["models"][n])) for n in names)]

    def error(s, name, tests=None, person=None):
        """Average error over the tests, balanced. person: only this person's signs."""
        out = []
        for t in tests or s.tests(name):
            bad, _, who, w = s.wrong(name, t)
            w = w if person is None else w * (who == person)
            out.append(w @ bad / w.sum())
        return float(np.mean(out))

    def chance(s, a, b, tests=None):
        """How often a gap this big in the average error would appear if a and b were equally good: every word's difference is
        added or subtracted at random (20,000 times). Whole words are flipped because takes of one word fail together."""
        tests, gap = tests or s.tests(a, b), np.zeros(len(s.r["words"]))
        for t in tests:
            (wa, y, _, w), (wb, *_) = s.wrong(a, t), s.wrong(b, t)
            np.add.at(gap, y, w * (wb - wa) / len(tests))
        flips = np.random.default_rng(0).choice([-1, 1], (20000, len(gap))) @ gap
        return float((np.abs(flips) >= abs(gap.sum()) - 1e-12).mean())

    def normal(s, name):
        return s.error(name, [t for t in NORMAL if t in s.tests(name)])

    def ranking(s, names=None):
        """The rule from the top of this file. -> names, the chosen one first, then the others that are equally good in normal use"""
        names = [n for n in names or s.r["models"] if s.r["models"][n]["ms"] <= SLOW]
        best = min(map(s.normal, names))
        return sorted((n for n in names if s.normal(n) <= best + SAME + 1e-12), key=lambda n: (s.error(n), s.normal(n)))

    def table(s, names=None, against=None):
        names = names or list(s.r["models"])
        w, inside = max(map(len, names)) + 2, s.ranking(names)
        print(f"\n{'balanced error, %':{w}}" + "".join(f"{t:>11}" for t in NORMAL) + f"{'= NORMAL USE':>14} " + "".join(f"{t:>11}" for t in ALL[2:]) + f"{'AVERAGE':>10}{'ms/sign':>9}" +
              (f"{'chance':>8}" if against else ""))
        for n in names:
            have = s.tests(n)
            cell = lambda t: f"{f'{100 * s.error(n, [t]):.1f}' if t in have else '-':>11}"
            print(f"{n:{w}}" + "".join(map(cell, NORMAL)) + f"{100 * s.normal(n):>14.2f}" + ("*" if n in inside else " ") + "".join(map(cell, ALL[2:])) + f"{100 * s.error(n):>10.2f}{s.r['models'][n]['ms']:>9.1f}" +
                  (f"{s.chance(n, against):>8.3f}" if against and n != against else ""))
        print("* = within 1 point of the best in normal use. " + ("chance = how often luck alone would make a gap this big in the average to " + against + ". " if against else "") + f"By the rule: {inside[0]}")

    def by_person(s, names):
        """Balanced error of each person. new person: the person who is tested was never seen."""
        w = max(map(len, names)) + 2
        for p, who in enumerate(s.r["people"]):
            print(f"\n{who + chr(39) + 's signs, error %':{w}}" + "".join(f"{t:>11}" for t in ALL) + f"{'signs right in normal use':>28}")
            for n in names:
                have, bad = s.tests(n), [s.wrong(n, t) for t in NORMAL]
                right = [f"{int((1 - b[0])[b[2] == p].sum())}/{int((b[2] == p).sum())}" for b in bad]
                print(f"{n:{w}}" + "".join(f"{f'{100 * s.error(n, [t], p):.1f}' if t in have else '-':>11}" for t in ALL) + f"{', '.join(right):>28}")

    def mistakes(s, name, tests=NORMAL):
        m, words = s.r["models"][name], s.r["words"]
        for t in tests:
            if t in m["said"]:
                bad = [(s.r["takes"][i], words[k]) for i, k in zip(m["take"][t], m["said"][t]) if k != s.r["word"][i]]
                print(f"   {name}, {t}: " + (", ".join(f"{a[:-16]} {a[-15:-2]} read as {b}" for a, b in bad) or "no mistakes"))
