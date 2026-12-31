"""Step 1 after the check: every model of models.SPECS on the training takes, with one template per word and with one per word and person.
The seven tests and the rule for choosing: top of tests.py.

    python tools\\word_lab\\compare.py                  saves results_50/compare.json; an interrupted run goes on where it stopped
    python tools\\word_lab\\compare.py --practice       the 80 takes of 22-23 December: fresh, old and untaught as in docs/report/20-words.html"""
from data import Clean, Data, arguments, label, load, plan
import numpy as np
import models
import tests


def closest_words(d, top=12):
    """How far apart two words are, measured with the recorder's DTW on takes of the same person: distance between them / usual distance
    between two takes of one word from different wearings. And which words the two people sign differently."""
    S = d.S
    D, y, w, p = models._recorder(S["recorder"], S["recorder"], 15), S["y"], S["wear"], S["who"]
    people, other = np.unique(p), w[:, None] != w[None]

    def mean(a, b, who=None):
        """Distance between takes of word a and word b, each person against themselves, averaged over the people who have such pairs."""
        out = [D[(y[:, None] == a) & (y[None] == b) & other & (p[:, None] == q) & (p[None] == q)] for q in people]
        return np.mean([x.mean() for x in out if len(x)])

    n = len(d.words)
    own = np.array([mean(k, k) for k in range(n)])
    print("\nLeast repeatable words (1 = usual): " + ", ".join(f"{d.words[k]} {own[k] / np.median(own):.1f}" for k in np.argsort(-own)[:8]))
    if len(people) == 2:
        between = np.array([D[(y[:, None] == k) & (y[None] == k) & (p[:, None] != p[None])].mean() for k in range(n)]) / own
        print(f"Fuat's takes against Furkan's of the same word, compared with one person's own takes (usual: {np.median(between):.1f}x). Most different: " +
              ", ".join(f"{d.words[k]} {between[k]:.1f}x" for k in np.argsort(-between)[:10]))
    pairs = sorted((mean(a, b) / ((own[a] + own[b]) / 2), a, b) for a in range(n) for b in range(a))
    print(f"Closest word pairs (the rule for a new word is at least 2.5 times apart; {sum(q[0] < 2.5 for q in pairs)} pairs are closer):")
    for r, a, b in pairs[:top]:
        print(f"   {r:4.1f}x  {d.words[b]} / {d.words[a]}")


def main():
    p = plan(arguments("All models on the training takes").parse_args())
    clean = [Clean(r, t) for r, t in load(p)]
    res = tests.Results(p, "compare")
    first = lambda w: min(c.rec.stamp for c in clean if c.wearing == w)
    print(f"{len(clean)} takes, {len({c.rec.word for c in clean})} words, wearings: " +
          ", ".join(f"{label(w, clean)} ({sum(c.wearing == w for c in clean)})" for w in sorted({c.wearing for c in clean}, key=first)), flush=True)
    specs = models.SPECS | (models.PEOPLE if len({c.rec.who for c in clean}) > 1 else {})
    res.run(specs, clean)
    order = sorted(specs, key=res.error)
    best = res.ranking(list(specs))[0]
    res.table(order, against=best)
    res.by_person(order)
    print("\nMistakes")
    res.mistakes(best)
    closest_words(Data(clean, 100, True))


if __name__ == "__main__":
    main()
