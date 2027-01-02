"""Which recordings are the test of a round.

The rule (Fuat, 31 December 2026)
  - In every round each word has exactly one test recording. All other recordings are training. All models get the same lists.
  - A recording that was a test in an earlier round is never a test again. It goes back to training.
  - Round 1 is the split that was used before this folder existed: each word's last recording before midnight at the end of 30 December 2026.
    From round 2 on, the test recording of a word is picked at random among those that were never a test.
The random pick depends only on the round, the word and the word's unused recordings. So it cannot be repeated until the result looks good, and new
recordings of one word change nothing for the other words.

A recording is recognised by its readings and by its time stamp: a corrected name does not make it new. results/test_history.csv lists every test
recording there ever was, so that also a deleted round counts."""
import csv
import io
import random
import time

from results import read_json, rounds, write

ROUND_1_BEFORE = "20261231_000000"
COLUMNS = ("round", "word", "who", "recording", "id")


def entry(r):
    return dict(recording=r.name, word=r.word, who=r.who, cal_time=r.cal_time, id=r.id)


def history(folder):
    """Every test recording so far. The history file and the lists of the rounds back each other up."""
    file = folder / "test_history.csv"
    rows = []
    if file.exists():
        with file.open(encoding="utf-8-sig", newline="") as f:
            rows = [{k: r.get(k) for k in COLUMNS} for r in csv.DictReader(f)]
        if not all(r["id"] and r["recording"] and str(r["round"]).isdigit() for r in rows):
            raise SystemExit(f"{file} is damaged (saved with Excel?). Get it back with git, or delete it: then the rounds in this folder count alone.")
    known = {(r["round"], r["id"]) for r in rows}
    new = [dict(e, round=str(n)) for n, d in rounds(folder).items() for e in read_json(d / "split.json")["test"] if (str(n), e["id"]) not in known]
    if new:
        text = io.StringIO()
        w = csv.DictWriter(text, COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows + new)
        try:
            write(file, text.getvalue())
        except OSError:                                         # open in Excel: it is added next time, the round's own list counts until then
            pass
    return rows + new


def unused(recordings, old):
    """{word: its recordings that were never a test, by time}, for words with at least two recordings: one to test, one to learn from."""
    ids, stamps = {r["id"] for r in old}, {r["recording"][-15:] for r in old}
    words = {}
    for r in recordings:
        words.setdefault(r.word, []).append(r)
    return {w: [r for r in x if r.id not in ids and r.stamp not in stamps] for w, x in sorted(words.items()) if len(x) > 1}


def make(number, recordings, old):
    """The split of a new round. recordings: all usable ones by word and time. old: history(). A word without an unused recording is only learned."""
    test = {}
    for word, fresh in unused(recordings, old).items():
        before = [r for r in fresh if r.stamp < ROUND_1_BEFORE] if number == 1 else []
        if fresh:
            test[word] = before[-1] if before else random.Random(f"round {number}, {word}").choice(fresh)
    picked = {r.id for r in test.values()}
    split = dict(round=number, made=time.strftime("%Y-%m-%d %H:%M"), not_tested=sorted({r.word for r in recordings} - set(test)),
                 test=[entry(r) for r in test.values()], train=[entry(r) for r in recordings if r.id not in picked])
    check(split, old)
    return split


def check(split, old):
    """Nothing is trained on a split that breaks the rule."""
    ids, taught = [e["id"] for e in split["test"]], {e["word"] for e in split["train"]}
    for wrong, why in ((len({e["word"] for e in split["test"]}) < len(ids), "a word has more than one test recording"),
                       (set(ids) & {e["id"] for e in split["train"]}, "a test recording is also in the training"),
                       (set(ids) & {r["id"] for r in old}, "a test recording was a test before"),
                       ({e["word"] for e in split["test"]} - taught, "a tested word has no training recording")):
        if wrong:
            raise RuntimeError(f"round {split['round']}: {why}")
