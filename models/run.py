"""Trains and tests all models in this folder, round after round.

    python models\\run.py 4              4 new rounds with all models
    python models\\run.py                finishes what was interrupted or what a new model has not done yet, then shows the results

Every round takes one test recording per word that was never a test before; all other recordings are training (the rule: system/split.py). Every model
is trained from scratch on the training recordings and then asked about the test recordings. Every answer is saved in results/, the scores are in
results/summary.md.

    python models\\run.py --split FILE   your own lists instead: {"train": ["milk/milk_fuat_20261229_113933", ...], "test": [...]}. The answers go
                                         into a folder next to FILE; the rounds and the list of used test recordings stay as they are
    python models\\run.py 1 --models 5 7 only these models, by the number of their folder (the number of rounds comes first)
    --jobs 4                             how many models run at the same time
    --go-on                              go on although a word has no recording left that was never a test; such a word is then learned but not tested
"""
import argparse
import ast
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

MODELS = pathlib.Path(__file__).resolve().parent
RESULTS = MODELS / "results"
sys.path.insert(0, str(MODELS / "system"))
import numpy as np  # noqa: E402
import clean  # noqa: E402
import results  # noqa: E402
import split as splits  # noqa: E402

# one processor core per model: the same numbers every time, and the PC stays usable
WORKER = os.environ | dict.fromkeys(("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1") | {"NUMBA_SLP_VECTORIZE": "1", "PYTHONUTF8": "1"}
TEMP = "t-edge-models-"                 # start of the name of the temporary folders
LOW = {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS} if sys.platform == "win32" else {}


# --------------------------------------------------------------------------------------------- the models
@dataclass
class Model:
    id: str                 # its folder
    name: str
    cleaned: str            # the clean-up it learns from
    code: str               # fingerprint of its code and its clean-up's code


def all_models(wanted=()):
    """Every folder with a model.py is a model."""
    out = []
    for f in sorted(MODELS.glob("*/model.py"), key=lambda f: results.order(f.parent.name)):
        if wanted and not {f.parent.name, f.parent.name.split("_")[0]} & set(wanted):
            continue
        try:
            has = {x.targets[0].id: x.value.value for x in ast.parse(f.read_text(encoding="utf-8")).body
                   if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Name) and isinstance(x.value, ast.Constant)}
            folder = clean.CLEANED / has["CLEANED"]
            if not (folder / "clean.py").exists():
                raise ValueError(f"there is no clean-up called {has['CLEANED']}")
            out.append(Model(f.parent.name, has["NAME"], has["CLEANED"], clean.fingerprint(clean.code(f.parent), clean.code(folder))))
        except (SyntaxError, KeyError, ValueError) as e:
            print(f"{f.parent.name} is skipped, its model.py is not in order: {type(e).__name__} {e}")
    if not out:
        sys.exit("No such model.")
    return out


# --------------------------------------------------------------------------------------------- one split
def pack(file, entries, by_id, cleaned, labels):
    """The cleaned recordings of one list as arrays, one row per recording. The test list goes without labels."""
    rows = [by_id[e["id"]].cleaned[cleaned] for e in entries]
    a = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    if labels:
        a |= {k: np.array([e[k] for e in entries]) for k in ("word", "who", "cal_time")} | {"stamp": np.array([e["recording"][-15:] for e in entries])}
    np.savez(file, **a)


def save_answers(m, split, said, folder):
    """Compares what the model said with the right words and saves everything it said. -> how many were right, the mistakes"""
    short = lambda x: float(f"{x:.6g}")
    words, answers = said["words"], []
    for e, scores, sure in zip(split["test"], said["scores"], said["sure"]):
        best = sorted(range(len(words)), key=lambda k: -scores[k])
        answer = words[best[0]]
        place = 1 + sum(x > scores[words.index(e["word"])] for x in scores) if e["word"] in words else None
        answers.append(dict(recording=e["recording"], word=e["word"], who=e["who"], answer=answer, right=answer == e["word"], place=place, sure=short(sure),
                            scores={words[k]: short(scores[k]) for k in best}))
    right = sum(a["right"] for a in answers)
    results.write_json(folder / f"{m.id}.json", dict(
        model=m.id, name=m.name, round=split["round"], made=time.strftime("%Y-%m-%d %H:%M"), right=right, tests=len(answers), training=len(split["train"]),
        train_seconds=said["train_seconds"], test_seconds=said["test_seconds"], code=m.code, versions=said["versions"], answers=answers))
    return right, [f"{a['word']} read as {a['answer']}" for a in answers if not a["right"]]


def ask(models, split, recordings, folder, jobs):
    """Trains and tests the models on one split, each in its own process. Writes folder/<model>.json. -> the models that failed"""
    by_id = {r.id: r for r in recordings}
    gone = [e["recording"] for e in split["test"] + split["train"] if e["id"] not in by_id]
    if gone:
        print(f"  not possible any more: {len(gone)} of its recordings are gone or cannot be used, for example {gone[0]}")
        return []
    for old in pathlib.Path(tempfile.gettempdir()).glob(TEMP + "*"):  # left behind when the window was closed in the middle of a round
        if time.time() - old.stat().st_mtime > 86400:
            shutil.rmtree(old, ignore_errors=True)
    failed, waiting, running = [], list(models), {}
    with tempfile.TemporaryDirectory(prefix=TEMP, ignore_cleanup_errors=True) as tmp:
        tmp = pathlib.Path(tmp)
        for c in {m.cleaned for m in models}:
            pack(tmp / f"{c}_train.npz", split["train"], by_id, c, labels=True)
            pack(tmp / f"{c}_test.npz", split["test"], by_id, c, labels=False)
        try:
            while waiting or running:
                while waiting and len(running) < jobs:
                    m = waiting.pop(0)
                    with (tmp / f"{m.id}.txt").open("wb") as log:
                        running[m.id] = m, time.time(), subprocess.Popen(
                            [sys.executable, str(MODELS / "system" / "worker.py"), str(MODELS / m.id), str(tmp / f"{m.cleaned}_train.npz"), str(tmp / f"{m.cleaned}_test.npz"),
                             str(tmp / f"{m.id}.json")], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=WORKER, **LOW)
                time.sleep(.05)
                for m, t0, p in [x for x in running.values() if x[2].poll() is not None]:
                    del running[m.id]
                    error = folder / f"{m.id}_error.txt"
                    if p.returncode == 0:
                        right, wrong = save_answers(m, split, json.loads((tmp / f"{m.id}.json").read_text(encoding="utf-8")), folder)
                        error.unlink(missing_ok=True)
                        print(f"  {m.id:24}{right:>3} of {len(split['test'])}   {time.time() - t0:4.0f} s   {', '.join(wrong[:4])}{', ...' if len(wrong) > 4 else ''}", flush=True)
                    else:
                        said = (tmp / f"{m.id}.txt").read_text(encoding="utf-8", errors="replace").strip()
                        error.write_text(said + "\n", encoding="utf-8")
                        failed.append(m)
                        print(f"  {m.id:24}FAILED: {(said.splitlines() or [f'exit code {p.returncode}'])[-1]}   (all of it: {error.relative_to(folder.parent)})", flush=True)
        finally:                                                # Ctrl+C: nothing keeps running
            for _, _, p in running.values():
                p.kill()
                p.wait()
    return failed


def own_split(file, recordings):
    d, by_name = results.read_json(file) if file.is_file() else {}, {r.name.split("/")[-1]: r for r in recordings}
    if not isinstance(d, dict) or not d.get("train") or not d.get("test"):
        sys.exit(f'{file} should be a file with two lists of recordings: {{"train": [...], "test": [...]}}')
    names = {k: [re.split(r"[\\/]", x["recording"] if isinstance(x, dict) else x)[-1].removesuffix(".csv") for x in d[k]] for k in ("train", "test")}
    unknown = [n for x in names.values() for n in x if n not in by_name]
    if unknown:
        sys.exit(f"{len(unknown)} of the recordings in {file} are not in recordings/ or cannot be used, for example {unknown[0]}")
    if set(names["train"]) & set(names["test"]):
        sys.exit(f"{next(iter(set(names['train']) & set(names['test'])))} is in both lists.")
    return dict(round=file.stem, made=time.strftime("%Y-%m-%d %H:%M"), **{k: [splits.entry(by_name[n]) for n in names[k]] for k in ("test", "train")})


# --------------------------------------------------------------------------------------------- all rounds
def only_one():
    """Two runs at once would pick the same test recordings. The lock ends with this program, also after a crash."""
    f = (RESULTS / ".running").open("a+")
    try:
        if sys.platform == "win32":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("The models are already running in another window.")
    return f


def get(told=set()):
    """All usable recordings, cleaned. What cannot be used is said once."""
    recordings, left_out, new = clean.load()
    if new:
        print(f"{new} new recordings cleaned")
    for name, why in left_out.items():
        if name not in told:
            print(f"Left out for all models: {name}: {why}")
    told |= left_out.keys()
    return recordings


def write_log(models, last=False):
    """answers.csv and summary.md after every round; what has to be said about them only once, at the end."""
    done = results.rounds(RESULTS)
    parts = {n: results.read(d) for n, d in done.items()}
    blocked = results.log(RESULTS, parts, {n: results.read_json(d / "split.json") for n, d in done.items()})
    if last:
        print(f"\nRight answers per round\n{results.show(parts)}\n")
        for name in blocked:
            print(f"{name} is open in another program and was not updated. Close it and run: python models\\run.py")
        for m in models:
            rs = [str(n) for n, p in parts.items() if m.id in p and p[m.id]["code"] != m.code]
            if rs:
                print(f"{m.id} was changed after it ran in round {', '.join(rs)}. The old answers stay; delete {m.id}.json in a round's folder to run it there again.")


def main():
    ap = argparse.ArgumentParser(description="Trains and tests all models, round after round.", epilog="More: top of this file and README.md")
    ap.add_argument("rounds", nargs="?", type=int, default=0, help="how many new rounds; without a number: finish what is unfinished, show the results")
    ap.add_argument("--split", type=pathlib.Path, metavar="FILE", help='your own lists: {"train": [...], "test": [...]}; not part of the rounds')
    ap.add_argument("--models", nargs="+", default=(), metavar="N", help="only these models, by the number of their folder")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="models at the same time (default: %(default)s)")
    ap.add_argument("--go-on", action="store_true", help="go on although a word has no unused recording left; it is then learned but not tested")
    a = ap.parse_args()
    models, jobs, t0 = all_models(a.models), max(1, a.jobs), time.time()

    if a.split:
        s = own_split(a.split, get())
        folder = a.split.resolve().parent / f"{a.split.stem}_results"
        folder.mkdir(exist_ok=True)
        results.write_json(folder / "split.json", s)
        print(f"{a.split.stem}: {len(s['test'])} tests, {len(s['train'])} training recordings")
        failed = ask(models, s, get(), folder, jobs)
        results.log(folder, {a.split.stem: results.read(folder)}, {a.split.stem: s})
        print(f"\n{results.show({a.split.stem: results.read(folder)})}\n\nEvery answer: {folder / 'answers.csv'}")
        sys.exit(1 if failed else 0)

    RESULTS.mkdir(exist_ok=True)
    lock, failed = only_one(), []  # noqa: F841
    recordings, old = get(), splits.history(RESULTS)
    if not recordings:
        sys.exit(f"There are no usable recordings in {clean.RECORDINGS}")
    print(f"{len(recordings)} recordings of {len({r.word for r in recordings})} words by {' and '.join(sorted({r.who for r in recordings}))}")
    for n, folder in results.rounds(RESULTS).items():
        missing = [m for m in models if not (folder / f"{m.id}.json").exists()]
        if missing:
            print(f"\nRound {n}, still open:")
            failed += ask(missing, results.read_json(folder / "split.json"), recordings, folder, jobs)
            write_log(models)

    for i in range(a.rounds):
        if i:
            recordings, old = get(), splits.history(RESULTS)     # somebody may have recorded in the meantime
        left = splits.unused(recordings, old)
        empty = [w for w, x in left.items() if not x]
        if empty and not a.go_on or len(empty) == len(left):
            print(f"\nNo more rounds: {', '.join(empty)} {'has' if len(empty) == 1 else 'have'} no recording left that was never a test. Record more, or add --go-on to go on without testing them.")
            break
        n = max([0, *results.rounds(RESULTS), *(int(r["round"]) for r in old)]) + 1
        s, folder = splits.make(n, recordings, old), RESULTS / f"round_{n:02}"
        folder.mkdir(exist_ok=True)
        results.write_json(folder / "split.json", s)             # from now on these recordings count as used
        splits.history(RESULTS)
        print(f"\nRound {n}: {len(s['test'])} tests, {len(s['train'])} training recordings" + (f"; learned but not tested: {', '.join(s['not_tested'])}" if s["not_tested"] else ""), flush=True)
        failed += ask(models, s, recordings, folder, jobs)
        write_log(models)

    write_log(models, last=True)
    left = {w: len(x) for w, x in splits.unused(recordings, splits.history(RESULTS)).items()}
    fewest = min(left.values(), default=0)
    print(f"Scores: models\\results\\summary.md   every answer: models\\results\\answers.csv   ({time.time() - t0:.0f} s)")
    print(f"Possible new rounds with these recordings: {fewest} (fewest unused ones: {', '.join([w for w, n in left.items() if n == fewest][:5])})")
    if failed:
        sys.exit(f"Not everything worked: {', '.join(dict.fromkeys(m.id for m in failed))}. The next run tries it again.")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped. What is finished is saved. To finish the rest: python models\\run.py")
