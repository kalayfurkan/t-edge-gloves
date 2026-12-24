"""Step 1 after the check: every model of models.SPECS on takes 1-4, six tests (explained at the top of tests.py).

    python tools\\word_lab\\compare.py                  saves results/compare.json; an interrupted run goes on where it stopped
    python tools\\word_lab\\compare.py --practice       the 80 takes of 22-23 December: must give the numbers of docs/report/"""
from data import Clean, Data, arguments, label, load, plan
import numpy as np
import models
import tests


def closest_words(d, top=12):
    """How far apart two words are, measured with the recorder's DTW: distance between them / usual distance between two takes of one word."""
    S = d.S
    D, y, w = models._recorder(S["recorder"], S["recorder"], 15), S["y"], S["wear"]
    other = w[:, None] != w[None]
    own = np.array([D[(y[:, None] == k) & (y[None] == k) & other].mean() for k in range(len(d.words))])
    print(f"\nLeast repeatable words (1 = usual): " + ", ".join(f"{d.words[k]} {own[k] / np.median(own):.1f}" for k in np.argsort(-own)[:5]))
    pairs = sorted((D[np.ix_(y == a, y == b)].mean() / ((own[a] + own[b]) / 2), a, b) for a in range(len(own)) for b in range(a))
    print(f"Closest word pairs (the rule for a new word is at least 2.5 times apart; {sum(p[0] < 2.5 for p in pairs)} pairs are closer):")
    for r, a, b in pairs[:top]:
        print(f"   {r:4.1f}x  {d.words[b]} / {d.words[a]}")


def main():
    p = plan(arguments("All models on takes 1-4").parse_args())
    clean = [Clean(r, t) for r, t in load(p)]
    res = tests.Results(p, "compare")
    print(f"{len(clean)} takes, {len({c.rec.word for c in clean})} words, wearings: " +
          ", ".join(f"{label(w, clean)} ({sum(c.wearing == w for c in clean)})" for w in sorted({c.wearing for c in clean}, key=lambda w: min(c.rec.stamp for c in clean if c.wearing == w))), flush=True)
    res.run(models.SPECS, clean)
    res.table(list(models.SPECS), against=models.PICK)
    print(f"'chance': how often luck alone would make a gap this big to {models.PICK}.")
    print(f"By the rule in tests.py the pick is: {res.pick(models.PICK, list(models.SPECS))}\n\nMistakes")
    for n in (models.PICK, "DTW and convolution, averaged", "DTW in the recorder now"):
        res.mistakes(n)
    closest_words(Data(clean, 100, True))


if __name__ == "__main__":
    main()
