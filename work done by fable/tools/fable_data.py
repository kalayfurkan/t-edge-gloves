"""Turns the glove recordings into the data folder Fable's scripts read. Used by fable_run.py and fable_guess.py.

The recordings stay in the t-edge-gloves folder and are ONLY READ from here. build() writes a new folder:
    recordings/<word>/<word>_<person>_<YYYYMMDD_HHMMSS>.csv   t_ms from 0, flex_*_v (raw volts), acc_*, quat_*
    metadata.csv       file, word, person, recorded_at, calibration_id, samples, duration_ms
    calibrations.csv   calibration_id, person, pose (open_hand / fist), round, flex_*_v

person_1 = fuat, person_2 = furkan; anybody new becomes person_3, ... in the order of their first recording.
Calibrations Fable saw keep Fable's ids (cal_01 ... cal_23), also when recordings are deleted; later ones go on from cal_24 in time order.
"""
import json
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
RECORDINGS = pathlib.Path(r"C:\Users\fuatk\Desktop\t-edge-gloves\recordings")      # READ ONLY: nothing in this repo writes here
FABLE = ROOT / "fable"
PERSONS = {"fuat": "person_1", "furkan": "person_2"}
FLEX = [f"flex_{f}_v" for f in ("thumb", "index", "middle", "ring", "pinky")]
COLUMNS = {"t_ms": "t_ms", **{f"v{i}": c for i, c in enumerate(FLEX)}, "ax": "acc_x", "ay": "acc_y", "az": "acc_z",
           "qw": "quat_w", "qx": "quat_x", "qy": "quat_y", "qz": "quat_z"}
META = ["file", "word", "person", "recorded_at", "calibration_id", "samples", "duration_ms"]


def convert(source):
    """One recording (path or open file) as a table with Fable's column names."""
    d = pd.read_csv(source, usecols=list(COLUMNS))[list(COLUMNS)].rename(columns=COLUMNS)
    d["t_ms"] -= d["t_ms"].iloc[0]
    return d


def find_takes():
    """[(csv path, its .json, time stamp)] of all recordings, oldest first."""
    takes = []
    for f in RECORDINGS.glob("*/*.csv"):
        meta = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
        if not meta.get("who") or not meta.get("cal_time") or not meta.get("cal_rounds"):
            raise ValueError(f"{f}: no person or calibration in the .json")
        takes.append((f, meta, f.stem[-15:]))
    if not takes:
        raise FileNotFoundError(f"no recordings in {RECORDINGS}")
    return sorted(takes, key=lambda t: (t[2], t[0].name))


def calibration_ids(takes, known):
    """{calibration time: id}. known: a table of recordings with the ids they already have; other calibrations get the next free ids."""
    old = known.set_index("file").calibration_id
    old.index = old.index.str[-19:-4]                                           # by time stamp
    ids = {m["cal_time"]: old[stamp] for _, m, stamp in takes if stamp in old.index}
    new = sorted({m["cal_time"] for _, m, _ in takes} - set(ids))
    first = max(int(c[4:]) for c in old) + 1
    return {**ids, **{c: f"cal_{i:02d}" for i, c in enumerate(new, first)}}


def build(out, only=None):
    """Writes the data folder `out` (must not exist yet) with all recordings -> its metadata table.
    only: the split.csv of a finished run -> the same recordings and calibration ids as in that run, without anything recorded since."""
    out = pathlib.Path(out)
    takes = find_takes()
    known = pd.read_csv(only or FABLE / "out" / "split.csv")
    if only:
        wanted = set(known.file.str[-19:-4])
        takes = [t for t in takes if t[2] in wanted]
        if len(takes) != len(wanted):
            raise FileNotFoundError(f"{len(wanted) - len(takes)} of the {len(wanted)} recordings of this run are not in {RECORDINGS} any more")
    persons = dict(PERSONS)
    for _, m, _ in takes:
        persons.setdefault(m["who"].lower(), f"person_{len(persons) + 1}")
    cal_id = calibration_ids(takes, known)

    out.mkdir(parents=True)
    rows, cals = [], {}
    for path, m, stamp in takes:
        word, person, cal = path.parent.name, persons[m["who"].lower()], cal_id[m["cal_time"]]
        file = f"recordings/{word}/{word}_{person}_{stamp}.csv"
        d = convert(path)
        (out / file).parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(out / file, index=False)
        rows.append(dict(file=file, word=word, person=person, recorded_at=pd.to_datetime(stamp, format="%Y%m%d_%H%M%S"),
                         calibration_id=cal, samples=len(d), duration_ms=int(d.t_ms.iloc[-1])))
        cals[cal] = (person, m["cal_rounds"])

    meta = pd.DataFrame(rows, columns=META).sort_values("file")
    meta.to_csv(out / "metadata.csv", index=False)
    pd.DataFrame([dict(calibration_id=c, person=p, pose=pose, round=r + 1, **{k: (rounds[key][i] or [None] * (r + 1))[r] for i, k in enumerate(FLEX)})
                  for c, (p, rounds) in sorted(cals.items()) for key, pose in (("open", "open_hand"), ("closed", "fist"))
                  for r in range(len(rounds[key][0]))]).to_csv(out / "calibrations.csv", index=False)
    return meta
