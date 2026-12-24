"""Last step: the test on take 5, the test set of this project.

    python tools\\word_lab\\exam.py --freeze "NAME" ["NAME" ...]   names from compare.py, tune.py, old_ideas.py or speed.py; writes frozen.json
    python tools\\word_lab\\exam.py                                tests what is frozen, adds it to results/exam.json, shows all results

Take 5 tells how good a model is. It never decides which model or setting is used: that happens on takes 1-4, before freezing
(Fuat's rule, 25 December 2026). So take 5 can be used again for later models. It is never trained on.

The frozen file holds the models, their settings, the training takes and a fingerprint of the code. The exam refuses to run when any
of them changed. A model that was asked before keeps its answers and is not asked again.
First run, 24 December: "Fused DTW" frozen as the pick, the other models of models.SPECS for comparison.

  fresh       trained on takes 1-4 of all words, asked about take 5. This is the result.
  strict      the same, but without every training take that shares a calibration with the asked take. (The 5th takes of the old words
              were made in the same wearing as some takes of the new words.)
  old         as fresh, with take 5's calibration replaced by the average of the other wearings
  untaught    four words at a time are never taught. The limit comes from takes 1-4, so both numbers are honest: taught signs
              that pass and untaught signs that pass."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from data import JOBS, THREADS, Clean, Data, arguments, batch, fingerprint, label, load, plan
import numpy as np
import models
import speed
import tests


def lower_bound(right, n):
    """The true share of signs it gets right is above this with 95% certainty."""
    from scipy.stats import beta
    return beta.ppf(.05, right, n - right + 1) if right else 0.


def code(spec):
    return fingerprint() + (fingerprint("speed.py") if speed.has_speed(spec) else "")


def freeze(p, names, clean):
    frozen = {}
    for name in names:
        found = [models.SPECS[name]] if name in models.SPECS else []
        for f in ("compare", "tune", "old_ideas", "speed"):
            if (p.out / f"{f}.json").exists():
                done = json.loads((p.out / f"{f}.json").read_text(encoding="utf-8"))["models"]
                found += [done[name]["spec"]] if name in done else []
        if not found:
            sys.exit(f"No model called \"{name}\" has been compared on takes 1-4. Known: " + ", ".join(models.SPECS) + " and every version in results/tune.json and speed.json")
        if any(x != found[0] for x in found):
            sys.exit(f"\"{name}\" stands for different settings in different result files: {found}")
        frozen[name] = dict(spec=found[0], code=code(found[0]))
    r = dict(models=frozen, exam=fingerprint("exam.py"), training=[c.rec.path.stem for c in clean], time=time.strftime("%Y-%m-%d %H:%M"))
    (p.out / "frozen.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(f"Frozen: {', '.join(frozen)}\nTrained on {len(clean)} takes. Next: python tools\\word_lab\\exam.py")


class Exam:
    """Training takes and the locked takes as arrays that share word and wearing numbers."""

    def __init__(e, clean, last, spec):
        n, *how = models.sampling(spec)
        e.d = Data(clean, n, *how)
        e.S, e.nw = e.d.S, len(e.d.words)
        wearings = e.d.wearings + sorted({c.wearing for c in last} - set(e.d.wearings))
        e.te = batch(last, e.d.words, wearings, n, None, *how)
        e.old = batch(last, e.d.words, wearings, n, e.d.other_calibration, *how)
        if speed.has_speed(spec):
            size = speed.add(e.S, clean, None, *speed.preparation(spec))
            speed.add(e.te, last, None, *speed.preparation(spec), size)
            speed.add(e.old, last, e.d.other_calibration, *speed.preparation(spec), size)

    def run(e, spec):
        S, te, everything = e.S, e.te, np.arange(len(e.S))
        clash = np.zeros(len(S), bool)                             # an earlier take of the same word in the same wearing: never trained on
        for y, w in zip(te["y"], te["wear"]):
            clash |= (S["y"] == y) & (S["wear"] == w)
        tr = everything[~clash]
        m = speed.make(spec)
        m.prepare(S)
        m.fit(S.take(tr), e.nw)
        out = {"fresh": m.score(te).argmax(1).tolist(), "old": m.score(e.old).argmax(1).tolist(), "left out": int(clash.sum())}
        said = np.zeros(len(te), int)
        for w in np.unique(te["wear"]):
            q = np.where(te["wear"] == w)[0]
            said[q] = speed.make(spec).fit(S.take(everything[S["wear"] != w]), e.nw).score(te.take(q)).argmax(1)
        out["strict"] = said.tolist()
        known, _ = tests.untaught(lambda: speed.make(spec), S, e.nw)
        limit = float(np.percentile(known, 5))
        taught, new = np.zeros(len(te), int), np.zeros(len(te), int)
        groups = tests.word_groups(e.nw)
        for g in groups:
            best = speed.make(spec).fit(S.take(tr[~np.isin(S["y"][tr], g)]), e.nw).score(te).max(1)
            out_of = np.isin(te["y"], g)
            new[out_of] = best[out_of] >= limit
            taught[~out_of] += best[~out_of] >= limit
        out["untaught passed"], out["taught passed"] = new.tolist(), (taught / (len(groups) - 1)).round(3).tolist()
        return out


def ask(a):
    clean, last, spec = a
    e = Exam(clean, last, spec)
    return e.d.words, e.te["y"].tolist(), e.run(spec)


def main():
    ap = arguments("Freeze models, then test them on take 5")
    ap.add_argument("--freeze", metavar="NAME", nargs="+", help="the models that will be tested")
    a = ap.parse_args()
    p = plan(a)
    if a.practice:
        p.test = 4                                                 # the exam of 23 December again: learn rounds 1-3, asked about round 4
    clean = [Clean(r, t) for r, t in load(p)]
    if a.freeze:
        return freeze(p, a.freeze, clean)
    done = p.out / "exam.json"
    r = json.loads(done.read_text(encoding="utf-8")) if done.exists() else {}
    if not (p.out / "frozen.json").exists():
        sys.exit(f"Freeze a model first. Take {p.test} stays closed until then.")
    frozen = json.loads((p.out / "frozen.json").read_text(encoding="utf-8"))
    todo = {n: m["spec"] for n, m in frozen["models"].items() if n not in r.get("models", {})}
    if todo:
        for what, now in (("code", {n: code(m["spec"]) for n, m in frozen["models"].items()}), ("exam", fingerprint("exam.py")), ("training", [c.rec.path.stem for c in clean])):
            if (frozen[what] if what != "code" else {n: m["code"] for n, m in frozen["models"].items()}) != now:
                sys.exit(f"The {what} changed after freezing. Freeze again before opening take {p.test}.")
        last = [Clean(r, t) for r, t in load(p, locked=True)]      # only here is take 5 opened
        takes = [c.rec.path.stem for c in last]
        if r and r["takes"] != takes:
            sys.exit(f"{done} belongs to other recordings.")
        r = r or dict(takes=takes, wearing=[label(c.wearing, last) for c in last], models={}, tested={})
        os.environ.update({k: "1" for k in THREADS})                # one core per model, all models at once
        with ProcessPoolExecutor(min(JOBS, len(todo))) as pool:
            for name, (words, word, answers) in zip(todo, pool.map(ask, [(clean, last, spec) for spec in todo.values()])):
                r["words"], r["word"], r["models"][name] = words, word, answers
                r["tested"][name] = dict(frozen=frozen["time"], spec=todo[name], code=frozen["models"][name]["code"])
        done.write_text(json.dumps(r), encoding="utf-8")
    report(r, p.test)


def report(r, test):
    y, n, words = np.array(r["word"]), len(r["word"]), r["words"]
    print(f"\nTake {test}, {n} signs. Every model was frozen before it was asked.\n")
    w = max(map(len, r["models"])) + 2
    print(f"{'signs right':{w}}{'fresh':>8}{'strict':>8}{'old':>8}{'untaught let in':>17}{'taught let in':>15}{'true share above':>18}   frozen")
    for name, m in r["models"].items():
        k = [int((np.array(m[t]) == y).sum()) for t in ("fresh", "strict", "old")]
        print(f"{name:{w}}" + "".join(f"{f'{x}/{n}':>8}" for x in k) + f"{sum(m['untaught passed']):>14}/{n}{sum(m['taught passed']):>12.0f}/{n}{100 * lower_bound(k[0], n):>17.0f}%   {r['tested'][name]['frozen']}")
    print()
    for name, m in r["models"].items():
        for t in ("fresh", "old"):
            bad = [f"{words[a]} read as {words[b]}" for a, b in zip(y, m[t]) if a != b]
            if bad:
                print(f"   {name}, {t}: " + ", ".join(bad))


if __name__ == "__main__":
    main()
