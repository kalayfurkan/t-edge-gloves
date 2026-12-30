"""Last step: the test on the test takes (one per word, see data.py). They are opened once, for one frozen choice.

    python tools\\word_lab\\exam.py --freeze "NAME"     NAME = the model chosen by the rule in tests.py. Writes results_50/frozen.json.
                                                      Its parts and all models of models.SPECS are frozen with it, for information only
    python tools\\word_lab\\exam.py                     opens the test takes, asks the frozen models, writes results_50/exam.json, shows the results
    python tools\\word_lab\\exam.py --later "NAME"      after the test: one more model for information (a CNN, say). The choice cannot change any more

  MAIN RESULT  The share of the test takes that the chosen model names right, trained on all training takes.
  strict       the same, but each test take is asked to a model that never learned a take of the same wearing (same calibration)
  old          as the main result, with the test take's calibration replaced by the average of the other wearings
  untaught     four words at a time are never taught. The limit comes from the training takes, so both numbers are honest: taught signs that
               pass and untaught signs that pass.
Breakdowns of the main result, fixed before the test: per person, per word, which word was read as which.

frozen.json holds the choice, its settings, the training and test takes and a fingerprint of the code. The exam refuses to run when any
of them changed. The test never decides which model or setting is used: that happens on the training takes."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from data import JOBS, THREADS, Clean, arguments, batch, fingerprint, label, load, plan, scan, test_list
import numpy as np
import models
import speed
import tests

MAIN = "share of the test takes named right by the chosen model, trained on all training takes"
BREAKDOWNS = ["per person", "per word", "which word was read as which"]
EXTRA = ["strict: without the training takes of the same wearing", "all other models, for information only", "old calibration", "untaught words"]


def lower_bound(right, n):
    """The true share of signs it gets right is above this with 95% certainty."""
    from scipy.stats import beta
    return beta.ppf(.05, right, n - right + 1) if right else 0.


def compared(p):
    """All models that were compared on the training takes, in one tests.Results."""
    r = tests.Results(p, "compare")
    for name in ("tune_convolution", "tune_dtw", "tune_fused", "tune_mix", "old_ideas", "speed"):
        more = tests.Results(p, name).r
        if more:
            if more["takes"] != r.r["takes"]:
                sys.exit(f"{name}.json and compare.json belong to different recordings.")
            for n, m in more["models"].items():
                if n in r.r["models"] and r.r["models"][n]["spec"] != m["spec"]:
                    sys.exit(f"\"{n}\" stands for different settings in different result files.")
                r.r["models"][n] = m
    old = [n for n, m in r.r["models"].items() if m["code"] != tests.code(m["spec"])]
    if old:
        sys.exit(f"{len(old)} models were compared with other code, for example \"{old[0]}\". Run their script again.")
    return r


def freeze(p, name, clean):
    if (p.out / "exam.json").exists():
        sys.exit("The test takes were opened already. The choice is closed; --later adds a model for information.")
    r = compared(p)
    if name not in r.r["models"]:
        sys.exit(f"No model called \"{name}\" has been compared on the training takes.")
    first = r.ranking()[0]
    if name != first:
        sys.exit(f"By the rule in tests.py the choice is \"{first}\", not \"{name}\".")
    chosen = {name: r.r["models"][name]["spec"]}
    parts = {n: m["spec"] for n, m in r.r["models"].items() if m["spec"] in chosen[name].get("models", [])}      # what the chosen average is made of
    frozen = {n: dict(spec=x, code=tests.code(x)) for n, x in (chosen | parts | models.SPECS | models.PEOPLE).items()}
    r = dict(chosen=name, settings=chosen[name], main_result=MAIN, breakdowns=BREAKDOWNS, extra_results=EXTRA, time=time.strftime("%Y-%m-%d %H:%M"), exam=fingerprint("exam.py"),
             training=[c.rec.path.stem for c in clean], test=test_list(scan(p)), models=frozen)
    (p.out / "frozen.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(f"Frozen: {name}\n{json.dumps(chosen[name])}\nTrained on {len(clean)} takes, {len(r['test'])} test takes, {len(frozen) - 1} other models for information. Next: python tools\\word_lab\\exam.py")


class Exam:
    """Training takes and test takes as arrays that share word and wearing numbers."""

    def __init__(e, clean, last, spec):
        n, *how = models.sampling(spec)
        e.d = tests.arrays(clean, spec)
        e.S, e.nw = e.d.S, len(e.d.words)
        same = e.d.words, e.d.people, e.d.wearings + sorted({c.wearing for c in last} - set(e.d.wearings)), n
        e.te, e.old = batch(last, *same, None, *how), batch(last, *same, e.d.other_calibration, *how)
        if speed.has_speed(spec):
            speed.add(e.te, last, None, *speed.preparation(spec), e.d.factor)
            speed.add(e.old, last, e.d.other_calibration, *speed.preparation(spec), e.d.factor)

    def run(e, spec):
        S, te, y, all_ = e.S, e.te, e.te["y"], np.arange(len(e.te))
        learn = lambda ix: tests.make(spec).fit(S.take(ix), e.nw)
        tests.make(spec).prepare(S)
        m, asked = learn(np.arange(len(S))), te.blind(all_)
        out = dict(main=m.answer(asked)[0].tolist(), old=m.answer(e.old.blind(all_))[0].tolist())
        score = m.score(asked)
        out["place of the right word"] = [int((x > x[k]).sum()) + 1 for x, k in zip(score, y)]
        said = np.zeros(len(te), int)
        for w in np.unique(te["wear"]):
            q = np.where(te["wear"] == w)[0]
            said[q] = learn(S["wear"] != w).answer(te.blind(q))[0]
        out["strict"] = said.tolist()
        known, _ = tests.untaught(lambda: tests.make(spec), S, e.nw)
        sure, i = (np.array(x) for x in zip(*known))
        at = tests.limit(sure, tests.balanced(S["y"][i], S["who"][i]))
        taught, new = np.zeros(len(te)), np.zeros(len(te), int)
        groups = tests.word_groups(e.nw)
        for g in groups:
            passed = learn(~np.isin(S["y"], g)).answer(asked)[1] >= at
            out_of = np.isin(y, g)
            new[out_of] = passed[out_of]
            taught[~out_of] += passed[~out_of]
        out["untaught passed"], out["taught passed"] = new.tolist(), (taught / (len(groups) - 1)).round(3).tolist()
        return out


def ask(a):
    clean, last, spec = a
    e = Exam(clean, last, spec)
    return e.d.words, e.te["y"].tolist(), e.run(spec)


def main():
    ap = arguments("Freeze the chosen model, then test it on the test takes")
    ap.add_argument("--freeze", metavar="NAME", help="the chosen model")
    ap.add_argument("--later", metavar="NAME", help="after the test: another compared model, for information only")
    a = ap.parse_args()
    p = plan(a)
    if a.practice:
        p.test_before = "9"                                        # learn rounds 1-3, asked about round 4
    clean = [Clean(r, t) for r, t in load(p)]
    if a.freeze:
        return freeze(p, a.freeze, clean)
    done, file = p.out / "exam.json", p.out / "frozen.json"
    if not file.exists():
        sys.exit("Freeze the chosen model first. The test takes stay closed until then.")
    frozen = json.loads(file.read_text(encoding="utf-8"))
    r = json.loads(done.read_text(encoding="utf-8")) if done.exists() else {}
    todo = {n: m["spec"] for n, m in frozen["models"].items() if n not in r.get("models", {})}
    if a.later:
        if not r:
            sys.exit("--later is for models that are tested after the frozen ones.")
        todo = {a.later: compared(p).r["models"][a.later]["spec"]}
    if todo:
        now = dict(training=[c.rec.path.stem for c in clean], test=test_list(scan(p)))
        now |= {} if a.later else dict(exam=fingerprint("exam.py"), models={n: dict(spec=m["spec"], code=tests.code(m["spec"])) for n, m in frozen["models"].items()})
        for what, x in now.items():
            if frozen[what] != x:
                sys.exit(f"Changed after freezing: {what}. The test takes stay closed.")
        last = [Clean(x, t) for x, t in load(p, locked=True)]      # only here are the test takes opened
        r = r or dict(opened=time.strftime("%Y-%m-%d %H:%M"), chosen=frozen["chosen"], main_result=frozen["main_result"], takes=[c.rec.path.stem for c in last], who=[c.rec.who for c in last],
                      wearing=[label(c.wearing, clean + last) for c in last], models={}, tested={})
        os.environ.update({k: "1" for k in THREADS})                # one core per model, all models at once
        with ProcessPoolExecutor(min(JOBS, len(todo))) as pool:
            for name, (words, word, answers) in zip(todo, pool.map(ask, [(clean, last, spec) for spec in todo.values()])):
                r["words"], r["word"], r["models"][name] = words, word, answers
                r["tested"][name] = dict(time=time.strftime("%Y-%m-%d %H:%M"), role="the choice" if name == frozen["chosen"] else "later, for information" if a.later else "for information",
                                         spec=todo[name], code=tests.code(todo[name]))
        done.write_text(json.dumps(r), encoding="utf-8")
    report(r)


def report(r):
    y, n, words, who, best = np.array(r["word"]), len(r["word"]), r["words"], np.array(r["who"]), r["chosen"]
    right = lambda m, t: np.array(m[t]) == y
    k = int(right(r["models"][best], "main").sum())
    print(f"\nTest takes opened {r['opened']}: {n} signs, " + ", ".join(f"{(who == p).sum()} by {p}" for p in sorted(set(who))) +
          f"\n\nMAIN RESULT: {best} names {k} of {n} right ({100 * k / n:.0f}%). The true share is above {100 * lower_bound(k, n):.0f}% with 95% certainty.")
    w = max(map(len, r["models"])) + 4
    print(f"\n{'signs right':{w}}{'main':>8}" + "".join(f"{p:>8}" for p in sorted(set(who))) + f"{'strict':>8}{'old':>8}{'untaught let in':>17}{'taught let in':>15}")
    for name, m in sorted(r["models"].items(), key=lambda x: x[0] != best):
        got = {t: f"{right(m, t).sum()}/{n}" for t in ("main", "strict", "old")}
        by = [f"{right(m, 'main')[who == p].sum()}/{(who == p).sum()}" for p in sorted(set(who))]
        print(f"{('* ' if name == best else '  ') + name:{w}}{got['main']:>8}" + "".join(f"{x:>8}" for x in by) +
              f"{got['strict']:>8}{got['old']:>8}{sum(m['untaught passed']):>14}/{n}{sum(m['taught passed']):>12.0f}/{n}")
    print("* = the choice. All others are for information only.\n")
    m = r["models"][best]
    for t in ("main", "strict", "old"):
        print(f"{t}: " + (", ".join(f"{words[a]} ({p}) read as {words[b]}" for a, b, p in zip(y, m[t], who) if a != b) or "no mistakes"))
    second = [f"{words[a]}: place {x}" for a, x in zip(y, m["place of the right word"]) if x > 1]
    print("place of the right word where it was not first: " + (", ".join(second) or "-"))


if __name__ == "__main__":
    main()
