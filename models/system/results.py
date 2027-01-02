"""The log in models/results.

  round_02/split.json       test and training recordings of round 2
  round_02/5_trees.json     every answer of one model in round 2, with its score for every word
  test_history.csv          every recording that was ever a test, see split.py
  answers.csv               every answer of every model in all rounds, one per line
  summary.md                right answers per model and round, and which recordings were misread
answers.csv and summary.md are written again from the round folders after every round; the round folders are the originals."""
import csv
import io
import json
import os
import re


def read_json(file):
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except ValueError as e:
        raise SystemExit(f"{file} is damaged: {e}")


def write(file, text):
    """All or nothing: an interrupted run leaves no half file."""
    part = file.with_name(f"{file.name}.{os.getpid()}.tmp")
    part.write_text(text, encoding="utf-8", newline="\n")
    try:
        part.replace(file)
    except OSError:                                             # open in another program
        part.unlink(missing_ok=True)
        raise


def write_json(file, d):
    """One line per entry of a list, so that it can be read by eye."""
    line = lambda x: json.dumps(x, ensure_ascii=False)
    value = lambda v: "[\n" + ",\n".join("  " + line(x) for x in v) + "\n ]" if isinstance(v, list) and v and isinstance(v[0], dict) else line(v)
    write(file, "{\n" + ",\n".join(f" {line(k)}: {value(v)}" for k, v in d.items()) + "\n}\n")


def rounds(folder):
    """{number: folder} of all rounds that were started"""
    found = ((re.fullmatch(r"round_(\d+)", d.parent.name), d.parent) for d in folder.glob("round_*/split.json"))
    return dict(sorted((int(m[1]), d) for m, d in found if m))


def order(model):
    """1_..., 2_..., 10_..."""
    m = re.match(r"\d+", model)
    return int(m[0]) if m else 10**9, model


def read(folder):
    """The answers of all models in one round: {model folder: what the model said}"""
    return dict(sorted(((f.stem, read_json(f)) for f in folder.glob("*.json") if f.name != "split.json"), key=lambda x: order(x[0])))


def table(parts):
    """parts: {label: read(folder)}. -> [(model folder, name, [right answers or None per part], right, asked)]"""
    models = sorted({m for p in parts.values() for m in p}, key=order)
    out = []
    for m in models:
        d = [p.get(m) for p in parts.values()]
        done = [x for x in d if x]
        out.append((m, done[-1]["name"], [x["right"] if x else None for x in d], sum(x["right"] for x in done), sum(x["tests"] for x in done)))
    return out


def show(parts):
    """The table for the terminal."""
    rows = table(parts)
    if not rows:
        return "No results yet."
    wide, cell = max(len(m) for m, *_ in rows) + 2, max(5, *(len(str(k)) + 2 for k in parts))
    out = [f"{'':{wide}}" + "".join(f"{str(k):>{cell}}" for k in parts) + "     average     all"]
    for m, _, cells, right, asked in rows:
        n = sum(c is not None for c in cells)
        out.append(f"{m:{wide}}" + "".join(f"{'-' if c is None else c:>{cell}}" for c in cells) + f"{right / n:>12.1f}{right:>8} of {asked} = {100 * right / asked:.1f}%")
    return "\n".join(out)


def log(folder, parts, about):
    """Writes answers.csv and summary.md. -> what could not be written. parts: {label: read(folder)}, about: {label: split}"""
    csv_text = io.StringIO()
    w = csv.writer(csv_text, lineterminator="\n")
    w.writerow(("round", "model", "recording", "word", "person", "answer", "right", "second", "third", "place_of_right_word", "sure"))
    misread = {}
    for label, models in parts.items():
        for m, d in models.items():
            for a in d["answers"]:
                best = (*a["scores"], "", "")[:3]
                w.writerow((label, m, a["recording"], a["word"], a["who"], a["answer"], int(a["right"]), *best[1:], a["place"], a["sure"]))
                if not a["right"]:
                    misread.setdefault((label, a["recording"], a["word"], a["who"]), {}).setdefault(a["answer"], []).append(m.split("_")[0])
    text = ["# Results", "", "Written by `run.py`, do not edit. A number is how many test recordings the model named right in that round. The number in front of a",
            "model is its folder. Every single answer: `answers.csv`.", "",
            "| Model | " + " | ".join(f"Round {k}" for k in parts) + " | Average | All rounds |", "|---|" + "---|" * (len(parts) + 2)]
    for m, name, cells, right, asked in table(parts):
        n = sum(c is not None for c in cells)
        text.append(f"| {m.split('_')[0]} {name} | " + " | ".join("-" if c is None else str(c) for c in cells) + f" | {right / n:.1f} | {right} of {asked} = {100 * right / asked:.1f}% |")
    for what, key in (("Test recordings", "test"), ("Training recordings", "train")):
        text.append(f"| *{what}* | " + " | ".join(str(len(about[k][key])) for k in parts) + " | | |")
    text += ["", "## Misread recordings", "", "The numbers are the folders of the models that gave this answer.", "", "| Round | Word | Person | Recording | Read as |", "|---|---|---|---|---|"]
    for (label, name, word, who), said in misread.items():
        text.append(f"| {label} | {word} | {who} | {name.split('/')[-1]} | " + ", ".join(f"{a} ({' '.join(m)})" for a, m in said.items()) + " |")
    failed = []
    for name, content in (("answers.csv", csv_text.getvalue()), ("summary.md", "\n".join(text) + "\n")):
        try:
            write(folder / name, content)
        except OSError:                                         # open in Excel, say
            failed.append(name)
    return failed
