"""The recordings and their saved clean-ups.

Every folder in models/cleaned is one way to clean a recording: clean.py turns one recording into arrays, saved.npz keeps the arrays of all recordings.
load() cleans only what is new or changed and drops what is gone, so a new recording needs nothing. A clean-up gets one recording at a time: its
readings and its own calibration. It never sees the word, the person or another recording.

    python models\\system\\clean.py          by hand (run.py and the recorder do it by themselves)
"""
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import sys
from dataclasses import dataclass, field

import numpy as np

MODELS = pathlib.Path(__file__).resolve().parents[1]
RECORDINGS = MODELS.parent / "recordings"                      # only read
CLEANED = MODELS / "cleaned"


@dataclass
class Recording:
    name: str                       # folder and file without .csv: milk/milk_fuat_20261229_113933
    word: str
    who: str
    stamp: str                      # 20261229_113933
    cal_time: str                   # time of the calibration: the same for all recordings of one wearing
    id: str                         # fingerprint of the readings: stays the same when the recording gets another name
    text: str = field(repr=False)
    calibration: tuple = field(repr=False)
    cleaned: dict = field(default_factory=dict, repr=False)     # clean-up -> {name: array}


def fingerprint(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update((p if isinstance(p, str) else json.dumps(p)).encode() + b"\0")
    return h.hexdigest()[:16]


def read_text(file):
    """Git may change the line endings, so they never count."""
    return file.read_bytes().decode("utf-8-sig").replace("\r\n", "\n")


def code(folder):
    """Changes as soon as the code in a folder changes. Notes do not count."""
    return fingerprint(*(x for f in sorted(folder.rglob("*")) if f.suffix in (".py", ".c", ".h", ".cpp", ".hpp", ".json") for x in (f.name, read_text(f))))


def read(file):
    """One recording. Raises ValueError when it cannot be used."""
    word, about = file.parent.name, file.with_suffix(".json")
    m = re.fullmatch(re.escape(word) + r"_(?:(.+)_)?(\d{8}_\d{6})", file.stem)
    if not m:
        raise ValueError(f"the file name should be {word}_<person>_<date>_<time>.csv")
    if not about.exists():
        raise ValueError("its .json is missing")
    try:
        about = json.loads(read_text(about))
    except ValueError:
        raise ValueError("its .json is damaged") from None
    text = read_text(file)
    if about.get("word", word) != word:
        raise ValueError(f"the folder says {word}, its .json says {about['word']}")
    who = str(about.get("who") or m[1] or "unknown").lower()
    if m[1] and m[1].lower() != who:
        raise ValueError(f"the file name says {m[1]}, its .json says {who}")
    if not about.get("v_open") or not about.get("v_closed"):
        raise ValueError("its .json has no calibration")
    return Recording(f"{word}/{file.stem}", word, who, m[2], about.get("cal_time") or f"unknown, {file.stem}", fingerprint(text.strip()), text, (about["v_open"], about["v_closed"]))


def find():
    """-> usable recordings by word and time, {name: why it is left out}"""
    good, left_out, same = [], {}, {}
    for f in sorted(RECORDINGS.glob("*/*.csv"), key=lambda f: (f.parent.name, f.stem[-15:], f.stem)):
        try:
            good.append(read(f))
            same.setdefault(good[-1].id, []).append(good[-1])
        except (OSError, ValueError, AttributeError) as e:      # OSError: it was deleted or renamed just now
            left_out[f"{f.parent.name}/{f.stem}"] = str(e)
    for copies in same.values():                               # a copy would be in the training while the other one is the test
        one_word = len({r.word for r in copies}) == 1
        for r in copies[one_word:]:
            left_out[r.name] = f"the same recording as {next(x.name for x in copies if x is not r)}"
    return [r for r in good if r.name not in left_out], left_out


def load_code(folder):
    spec = importlib.util.spec_from_file_location("clean_" + folder.name, folder / "clean.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as e:
        sys.exit(f"The clean-up {folder.name} cannot start on this PC: {e}")
    return module.clean


def opened(file):
    """What is saved: [recording], {made_from: {name: array}}. Nothing if the file is missing or damaged: then it is made again."""
    try:
        with np.load(file) as z:
            a = {k: z[k] for k in z.files}
        names, made_from = a.pop("recording").tolist(), a.pop("made_from").tolist()
        return names, {m: {k: x[i] for k, x in a.items()} for i, m in enumerate(made_from)}
    except Exception:
        return [], {}


def save(file, rows):
    """rows: [(recording, made_from, {name: array})]"""
    part = file.with_name(f"{file.name}.{os.getpid()}.tmp")
    try:
        with part.open("wb") as f:
            np.savez(f, recording=np.array([r[0] for r in rows]), made_from=np.array([r[1] for r in rows]), **{k: np.stack([r[2][k] for r in rows]) for k in rows[0][2]})
        part.replace(file)
    except OSError:                                             # another program has the file open: it is made again next time
        part.unlink(missing_ok=True)


def load():
    """-> usable recordings with their clean-ups, {name: why it is left out}, how many recordings had to be cleaned.
    All models learn from the same recordings, so one that a single clean-up cannot read is left out for all of them."""
    found, left_out = find()
    new = set()
    for folder in sorted(f.parent for f in CLEANED.glob("*/clean.py")):
        version, clean, bad, rows = code(folder), None, {}, []
        names, saved = opened(folder / "saved.npz")
        for r in found:
            made_from = fingerprint(version, r.id, r.calibration)
            arrays = saved.get(made_from)
            if arrays is None:
                clean = clean or load_code(folder)
                try:
                    with np.errstate(all="ignore"):
                        arrays = {k: np.asarray(v) for k, v in clean(r.text, *r.calibration).items()}
                    if not all(np.isfinite(a).all() for a in arrays.values()):
                        raise ValueError("it gives values that are not numbers, the calibration may be wrong")
                    if rows and [(k, a.shape) for k, a in arrays.items()] != [(k, a.shape) for k, a in rows[0][2].items()]:
                        raise ValueError("it gives arrays of another size than the other recordings")
                except Exception as e:
                    bad[r.name] = f"clean-up {folder.name}: " + (f"{e} is missing" if isinstance(e, KeyError) else str(e) or type(e).__name__)
                    continue
                new.add(r.id)
            r.cleaned[folder.name] = arrays
            rows.append((r.name, made_from, arrays))
        if found and not rows:
            sys.exit(f"The clean-up {folder.name} fails for every recording: {next(iter(bad.values()))}")
        if rows and ([r[0] for r in rows], [r[1] for r in rows]) != (names, list(saved)):
            save(folder / "saved.npz", rows)
        left_out |= bad
    good = [r for r in found if r.name not in left_out]
    return good, left_out, sum(r.id in new for r in good)


if __name__ == "__main__":
    recordings, left_out, new = load()
    print(f"{len(recordings)} recordings, {new} cleaned" + "".join(f"\n  left out: {n}: {why}" for n, why in left_out.items()))
