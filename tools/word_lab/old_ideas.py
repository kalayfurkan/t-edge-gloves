"""The ideas that did not help on 20 and 31 words, once more: the models of tools/fusion_lab/ under the tests of the word lab.

    python tools\\word_lab\\old_ideas.py                                       training takes only, 50 points per sign, saved in results_50/old_ideas.json
    python tools\\word_lab\\old_ideas.py "DTW lines up, convolution decides"   only this one. Each takes about 20 minutes of one core

Left out: the small neural network inside the DTW. Its training needs made-up words of rounds that contain every word, and the new
words were not recorded in the same rounds as the old ones."""
import sys

from data import ROOT, Clean, arguments, load, plan
import numpy as np
import models
import tests

IDEAS = ("only the steadiest 50%", "only the steadiest 75%", "steadiest 75% by the moment, rest as average, highest, lowest",
         "two closest words compared only where they differ", "400 small DTWs vote", "finger errors that go together count once",
         "attention instead of DTW", "DTW lines up, convolution decides", "DTW lines up, trees decide", "trees on corrected finger values")


def factories():
    """Imported late: tools/fusion_lab prepares its own 60 takes when it starts."""
    sys.path.append(str(ROOT / "tools" / "fusion_lab"))
    from exam4 import LiteralT, OnClock
    from duel import Duel
    from ontop import OnTop
    from wild import CoreRest, CovLens, Jury, SoftClock
    return dict(zip(IDEAS, (lambda: CoreRest(.5, "ignore"), lambda: CoreRest(.75, "ignore"), lambda: LiteralT(), lambda: Duel(K=2, table=.25, la=.2, lb=.2),
                            lambda: Jury(), lambda: CovLens(.3), lambda: SoftClock(), lambda: OnClock("conv", add_dtw=30.), lambda: OnClock(add_dtw=30.), lambda: OnTop("trees"))))


_make = {}


class Old(models.Model):
    """One model of tools/fusion_lab/ behind the interface of models.py."""

    def __init__(s, idea):
        if not _make:
            _make.update(factories())
        s.idea = idea

    @staticmethod
    def convert(S):
        from core import Set
        n, L = S["lin"].shape[:2]
        F = {k: S[k] for k in ("01", "own", "cut", "lin")} | {"rest": np.repeat(S["rest"][:, None], L, 1)}
        return Set(F, S["motion"], S["y"], S["wear"], S["seconds"])

    def fit(s, tr, nw):
        s.m = _make[s.idea]().fit(s.convert(tr), nw)
        return s

    def score(s, te, state=None):
        return s.m.score(s.convert(te))


SPECS = {k: dict(kind="old idea", idea=k) for k in IDEAS}


def main():
    ap = arguments("The ideas that did not help on 20 words, on the training takes")
    ap.add_argument("ideas", nargs="*", metavar="IDEA", help="names from IDEAS; without any: all")
    a = ap.parse_args()
    p = plan(a)
    clean = [Clean(r, t) for r, t in load(p)]
    res, specs = tests.Results(p, "old_ideas"), {k: SPECS[k] for k in a.ideas or SPECS}
    res.run(specs, clean)
    res.table(list(specs))


if __name__ == "__main__":
    main()
