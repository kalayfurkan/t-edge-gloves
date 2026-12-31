"""Step 0: the test takes, picked from the file names alone. No recording is opened here.

    python tools\\word_lab\\pick_test.py          saves results_50/test_takes.json, or checks the saved list against the rule

The rule (Fuat, 30 December 2026): each word's last take before midnight at the end of 30 December 2026 is its test take, no matter who signed
it. All other takes are training, also takes recorded later. So every word has exactly one test take, and no take is in both parts. The list is
saved once. data.load() stops when the recordings folder no longer gives the same list, for example because a take was renamed, deleted or added."""
import json
import sys
import time
from collections import Counter

from data import arguments, incomplete, plan, scan, test_list


def main():
    p = plan(arguments("Pick the test takes from the file names").parse_args())
    recs = scan(p)
    bad = incomplete(p, recs)
    if bad:
        sys.exit("The recordings are not complete:\n  " + "\n  ".join(bad))
    now, file = test_list(recs), p.out / "test_takes.json"
    if file.exists():
        saved = json.loads(file.read_text(encoding="utf-8"))
        gone, new = sorted(set(saved["takes"]) - set(now)), sorted(set(now) - set(saved["takes"]))
        if gone or new:
            sys.exit(f"The saved list no longer fits the recordings folder.\n  only in the saved list: {gone}\n  only in the folder: {new}")
        print(f"The saved list of {saved['picked']} still fits the recordings folder.")
    else:
        rule = f"each word's last take with a file name stamp before {p.test_before}, whoever signed it"
        file.write_text(json.dumps(dict(rule=rule, picked=time.strftime("%Y-%m-%d %H:%M"), takes=now), indent=1), encoding="utf-8")
        print(f"Saved {file}")
    test, rest = [r for r in recs if r.test], [r for r in recs if not r.test]
    for who, n in sorted(Counter(r.who for r in test).items()):
        print(f"\n{who}: {n} test takes, {sum(r.who == who for r in rest)} training takes\n   " + ", ".join(f"{r.word} ({r.stamp[6:8]} Dec {r.stamp[9:11]}:{r.stamp[11:13]})" for r in test if r.who == who))


if __name__ == "__main__":
    main()
