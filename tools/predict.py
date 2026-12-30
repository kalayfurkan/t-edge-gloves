"""Which word is this? Takes one recording file and prints the predicted word.

    python tools\\predict.py recordings\\milk\\milk_fuat_20261229_113933.csv           -> milk
    python tools\\predict.py FILE --top 5                                            the five best words, best first

Uses the recorder's model (live_model.py), trained on all recordings of both people. The .json next to the .csv is needed: it holds the calibration.
If the file is itself one of the learned recordings, the answer comes from a model that did not learn it. The word in the file name or folder is
never used. Needs numpy, scipy and numba."""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dtw_core as dc  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Print the predicted word of one recording")
    ap.add_argument("file", type=pathlib.Path, help="a .csv of the recorder, with its .json next to it")
    ap.add_argument("--top", type=int, default=1, metavar="N", help="print the N best words")
    a = ap.parse_args()
    if a.file.suffix.lower() != ".csv" or not a.file.is_file():
        sys.exit(f"Not a recording: {a.file}")
    try:
        take = dc.load_take(a.file, word="?")
    except (ValueError, KeyError) as e:
        sys.exit(f"Cannot read this recording: {e}")
    from live_model import LiveModel
    ranked = LiveModel(pathlib.Path(__file__).resolve().parents[1] / "recordings").guess(take)["ranked"]
    print("\n".join(x["word"] for x in ranked[:max(1, a.top)]))


if __name__ == "__main__":
    main()
