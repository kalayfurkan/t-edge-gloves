"""First step, while the glove is still at hand: is every take there, and is every file healthy? Takes seconds.

    python tools\\word_lab\\check.py

It also opens the test takes, but only to see whether the file is technically fine (readings missing, a dead sensor, hand not flat at the start).
It never compares them with other takes and never asks a model about them. Limits come from the 80 good takes of 22-23 December."""
import csv
import sys

from data import FINGERS, Clean, arguments, incomplete, label, plan, scan
import dtw_core as dc
import numpy as np

USUAL_DOWN = np.array([.068, .041, -.997])                       # gravity seen from the flat hand


def health(c, rows):
    """What is wrong with one take, in words."""
    out, m = [], c.t.meta
    seconds, gaps = c.t.t[-1], np.diff(c.t.t)
    if not 1 <= seconds <= 5:
        out.append(f"{seconds:.1f} s long, usually 1.3 to 2.6 s")
    if m.get("lost_frames"):
        out.append(f"{m['lost_frames']} readings lost on the way")
    if gaps.max() > .04:
        out.append(f"a hole of {gaps.max():.2f} s in the readings")
    broken = sum(int(r["flags"]) & 0b110111 > 0 for r in rows)    # bit 3 = a frame came a little late, harmless
    if broken:
        out.append(f"{broken} readings with a sensor error")
    k = max(3, round(.1 * c.rate))
    down = c.down[:k].mean(0)
    tilt = np.degrees(np.arccos(np.clip(down @ USUAL_DOWN / np.linalg.norm(down) / np.linalg.norm(USUAL_DOWN), -1, 1)))
    if tilt > 20:
        out.append(f"the hand did not start flat ({tilt:.0f} degrees off, usually under 12)")
    if np.linalg.norm(c.acc[:k], axis=1).max() > .15:
        out.append("the hand was already moving when the recording began")
    span, move = (c.open - c.fist) * 1000, np.ptp(c.v, 0) * 1000
    u = (c.open - c.v) / (c.open - c.fist)
    rest = np.median(u[:max(6, round(.1 * c.rate))], 0)
    for f, name in enumerate(FINGERS):
        if span[f] < 25:
            out.append(f"{name}: open hand and fist are only {span[f]:.0f} mV apart in this calibration (usually over 39)")
        if move[f] < 5:
            out.append(f"{name}: moved only {move[f]:.0f} mV, sensor may be dead")
        if not -2.5 < rest[f] < 1:
            out.append(f"{name}: reads {rest[f]:.1f} with the flat hand (usually -1.8 to 0.5), calibration may not fit")
    return out


def main():
    p = plan(arguments("Are the recordings complete and healthy?").parse_args())
    recs, todo = scan(p), []
    todo += [("missing", x) for x in incomplete(p, recs)]
    clean = []
    for r in recs:
        name = f"{r.name} ({int(r.stamp[6:8])} Dec {r.stamp[9:11]}:{r.stamp[11:13]})"
        try:
            c = Clean(r, dc.load_take(r.path, word=r.word))
            with r.path.open(encoding="utf-8") as fh:
                bad = health(c, list(csv.DictReader(fh)))
        except Exception as e:                                    # a broken file must not hide the others
            todo.append(("broken", f"{name}: {e}"))
            continue
        clean.append(c)
        todo += [("look", f"{name}: {x}") for x in bad]
        if c.t.meta.get("word") not in (None, r.word):
            todo.append(("look", f"{name}: the file says the word is {c.t.meta['word']}"))
    maps = {tuple(c.t.meta.get("map") or ()) for c in clean}
    people = {c.rec.who for c in clean}
    for what, values in (("finger order", maps), ("person", people)):
        if len(values) > 1:
            todo.append(("look", f"more than one {what} in the recordings: {', '.join(map(str, sorted(values)))}"))

    print(f"{len(recs)} takes of {len({r.word for r in recs})} words\n\nWearings (takes with one calibration)")
    groups = sorted({c.wearing for c in clean}, key=lambda w: min(c.rec.stamp for c in clean if c.wearing == w))
    for w in groups:
        n = [c.rec.number for c in clean if c.wearing == w]
        print(f"   {label(w, clean):26} {len(n):3} takes: " + ", ".join(f"take {k} of {n.count(k)} word{'s' if n.count(k) > 1 else ''}" for k in sorted(set(n))))
    where = {(c.rec.word, c.rec.number): c.wearing for c in clean}
    test = {r.word: r.number for r in recs if r.test}
    same = {w: [k for (v, k), wear in where.items() if v == w and k != t and wear == where.get((w, t))] for w, t in test.items()}
    same = {w: k for w, k in same.items() if k}
    if same:
        print("\nThe test take shares its calibration with other takes of the same word. The final test learns these too; its strict version does not:")
        print("   " + ", ".join(f"{w} ({', '.join(map(str, k))})" for w, k in same.items()))
    print("\n" + ("Nothing to fix." if not todo else f"{len(todo)} things to look at:"))
    for _, x in todo:
        print("   " + x)
    sys.exit(any(k != "look" for k, _ in todo))


if __name__ == "__main__":
    main()
