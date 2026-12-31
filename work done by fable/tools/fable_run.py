"""Runs Fable's training and tests with the recordings there are now, on a copy of its scripts, so that fable/ itself never changes.

    python tools\\fable_run.py <name> --steps split          # a new run with ALL recordings there are now; stop after the split
    python tools\\fable_run.py <name> --steps dev            # go on with the same run, step by step

Makes runs/<name>/send_to_Fable/ (the data, a snapshot of the recordings) and runs/<name>/work/ (Fable's scripts, results in out/).
If the run exists, its data and scripts are used as they are, so changes made in runs/<name>/work/ stay. If only its data was deleted, the
data is made again from the same recordings (the ones in its work/out/split.csv), so every step can be repeated at any time.
Steps, in Fable's order: split (which recordings are the test), dev (compare features and models, about 20 minutes), choose (keep the recipe
or change it, by the rule in 02_dev_experiments.py; only in runs that have 02c_apply_rule.py), test (opens the test recordings), final (trains
the delivered model on everything). Printed output: runs/<name>/work/out/log_*.txt
"""
import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fable_data  # noqa: E402

STEPS = {"split": [["01_make_split.py"]],               # the scripts of one step do not need each other: they run side by side
         "dev": [["02_dev_experiments.py", "A", "B"], ["02_dev_experiments.py", "C"], ["02b_robustness.py"], ["01b_data_facts.py"]],
         "choose": [["02c_apply_rule.py"], ["02d_mistakes.py"]],
         "test": [["03_final_test.py"]],
         "final": [["04_train_final.py"], ["05_check_recordings.py"]]}


def run_step(step, work, data):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    jobs = []
    for script, *args in STEPS[step]:
        if not (work / script).exists():                # 01b, 02c, 02d and 05 are not in Fable's delivery, only in runs that added them
            continue
        log = work / "out" / f"log_{pathlib.Path(script).stem}{'_' + ''.join(args) if args else ''}.txt"
        jobs.append((log, subprocess.Popen([sys.executable, script, str(data), *args], cwd=work, env=env, stdout=log.open("w", encoding="utf-8"),
                                           stderr=subprocess.STDOUT)))
        print(f"{step}: {script} {' '.join(args)}-> {log.relative_to(fable_data.ROOT)}", flush=True)
    failed = [log for log, p in jobs if p.wait()]
    for log in failed:
        print(log.read_text(encoding="utf-8")[-2000:])
    if failed:
        sys.exit(f"step {step} failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="folder name in runs/")
    ap.add_argument("--steps", nargs="+", choices=list(STEPS), required=True)
    a = ap.parse_args()
    if not re.fullmatch(r"[\w-]+", a.name):
        sys.exit("the name may have letters, digits, _ and -")
    run = fable_data.ROOT / "runs" / a.name
    data, work = run / "send_to_Fable", run / "work"
    if not data.exists():
        fable_data.build(data, only=work / "out" / "split.csv" if work.exists() else None)
    if not work.exists():
        (work / "out").mkdir(parents=True)
        for f in [*fable_data.FABLE.glob("*.py"), fable_data.FABLE / "requirements.txt"]:
            shutil.copy2(f, work)
    m = pd.read_csv(data / "metadata.csv")
    print(f"{a.name}: {len(m)} recordings, {m.word.nunique()} words, {m.calibration_id.nunique()} calibrations, "
          + ", ".join(f"{p} {n}" for p, n in m.person.value_counts().sort_index().items()), flush=True)
    for s in STEPS:
        if s in a.steps:
            run_step(s, work, data)
