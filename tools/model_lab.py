"""Model experiments for the 50-word target: DTW, the convolution model and the style translator, side by side.

    python tools\\model_lab.py            # all candidates on every recording (about 1 minute)
    python tools\\model_lab.py --quick    # fewer random versions of the convolution model

Needs numpy and scikit-learn (pip install numpy scikit-learn). The rest of the repo runs without them.
Results so far, the idea behind each part and the test rules: docs/50 word target.md.

Tests
  other person   every take against ONLY the other people's takes (new-user test, the hard one)
  own            every take against the same person's takes from OTHER calibration sessions
Models (all start from the same cleaned take: dtw_core's median, calibration, trimming, 100 frames; rotation is
measured from the rest pose and acceleration is turned into the room frame, so the sensor's seat on the hand
does not matter)
  dtw            nearest take per word, same DTW as dtw_core.py but computed for all pairs at once
  conv           random short filters over the curves + a linear (ridge) classifier, the MiniRocket idea
  translator     one line per finger, new = a * old + b, learned from words both people recorded. The tested word is
                 never used to learn it
"""
import argparse
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dtw_core as dc  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
N = 100                         # frames per take
CFG = dc.Config()


# ------------------------------------------------------------------------------------------- features
def qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(np.asarray(a, float), -1, 0)
    w2, x2, y2, z2 = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def qconj(q):
    return np.asarray(q, float) * np.array([1, -1, -1, -1.0])


def qrot(q, v):
    q = np.asarray(q, float)
    v = np.broadcast_to(np.asarray(v, float), q.shape[:-1] + (3,))
    t = 2 * np.cross(q[..., 1:], v)
    return v + q[..., :1] * t + np.cross(q[..., 1:], t)


def features(take):
    """-> finger bend u [N, 5], rotation since the rest pose [N, 4], room-frame acceleration in g [N, 3]."""
    n = len(take.t)
    rate = (n - 1) / take.t[-1]
    k0 = max(3, min(n // 4, round(0.1 * rate)))                 # the still rest pose at the start
    nmed = max(1, round(CFG.median_ms / 1000 * rate))
    v = np.stack([dc.centred_median([row[f] for row in take.v], nmed) for f in range(5)], 1)
    vo, vc = np.array(take.v_open), np.array(take.v_closed)
    u = np.clip((vo - v) / (vo - vc), -0.5, 2.0)
    q, acc = np.array(take.q), np.array(take.acc) / dc.G
    f = qrot(q[:k0], [1.0, 0, 0]).sum(0)
    psi = math.atan2(f[1], f[0])
    qa = qmul([math.cos(-psi / 2), 0, 0, math.sin(-psi / 2)], q)                    # start heading removed
    rest = qa[:k0] * np.sign(qa[:k0] @ qa[0])[:, None]
    rest = rest.mean(0) / np.linalg.norm(rest.mean(0))
    rot, room = qmul(qa, qconj(rest)), qrot(qa, acc)
    g = qrot(qconj(q), [0, 0, -1.0])
    s, e = dc._trim_range(u.tolist(), g.tolist(), acc.tolist(), rate)
    plain = _resample_plain(np.hstack([u[s:e], room[s:e]]))
    turned = np.array(dc._resample([list(row) for row in rot[s:e]], N, (0, 4)))
    return plain[:, :5], turned, plain[:, 5:]


def _resample_plain(x):         # dtw_core's triangular kernel, without its quaternion handling
    n = len(x)
    step = (n - 1) / (N - 1)
    w = np.maximum(0, 1 - np.abs(np.arange(N)[:, None] * step - np.arange(n)[None]) / max(1.0, step))
    w[0] = 0
    w[0, 0] = 1
    w[-1] = 0
    w[-1, -1] = 1
    return (w / w.sum(1, keepdims=True)) @ x


class Data:
    def __init__(self, takes):
        self.takes = takes
        self.word = np.array([t.word for t in takes])
        self.who = np.array([t.person.lower() for t in takes])
        self.session = np.array([str(t.session) for t in takes])
        f = [features(t) for t in takes]
        self.u, self.rot, self.acc = (np.array(x) for x in zip(*f))
        self.words = np.unique(self.word)


# ------------------------------------------------------------------------------------------------ DTW
def dtw_all(u, rot, acc):
    """Distance matrix between all takes. Same cost, band and score as dtw_core (weights flex, rotation, acc)."""
    I, J = np.triu_indices(len(u), 1)

    def sq(x, scale):
        a, b = x[I], x[J]
        return np.maximum((a * a).sum(-1)[:, :, None] + (b * b).sum(-1)[:, None, :] - 2 * np.einsum("pik,pjk->pij", a, b), 0) * scale
    d = np.einsum("pik,pjk->pij", rot[I], rot[J])
    w = np.array([CFG.w_flex, CFG.w_orient, CFG.w_acc])
    C = (w[0] * sq(u, 1 / u.shape[-1]) + w[1] * (1 - np.minimum(1, d * d)) + w[2] * sq(acc, 1 / 3)) / w.sum()
    prev = np.full((len(I), N + 1), np.inf)
    prev[:, 0] = 0
    for i in range(1, N + 1):
        cur = np.full_like(prev, np.inf)
        for j in range(max(1, i - CFG.radius), min(N, i + CFG.radius) + 1):
            cur[:, j] = C[:, i - 1, j - 1] + np.minimum(np.minimum(prev[:, j - 1], prev[:, j]), cur[:, j - 1])
        prev = cur
    D = np.full((len(u), len(u)), np.nan)
    D[I, J] = D[J, I] = prev[:, N] / N
    return D


def dtw_scores(D, train, test, words, word):
    """Higher = more likely. [test takes, words], -inf for words without a training take."""
    out = np.full((len(test), len(words)), -np.inf)
    for c, w in enumerate(words):
        t = train[word[train] == w]
        if len(t):
            out[:, c] = -np.log(np.maximum(D[np.ix_(test, t)].min(1), 1e-12))
    return out


# ---------------------------------------------------------------------------------- convolution model
class Conv:
    """About 1,200 random 9-frame filters at 4 spacings, two numbers per filter, then a ridge classifier."""

    def __init__(self, seed, per_spacing=300, alpha=300.0):
        rg, self.alpha, self.filters = np.random.default_rng(seed), alpha, []
        for d in (1, 2, 4, 8):
            k = rg.normal(size=(9, 11, per_spacing))
            k -= k.mean(0, keepdims=True) * (rg.random(per_spacing) < 0.5)
            self.filters.append((d, k * (rg.random((1, 11, per_spacing)) < 0.35)))

    @staticmethod
    def inputs(u, rot, acc):
        s = np.sign(rot[:, :, :1])
        s[s == 0] = 1
        return np.concatenate([u * 0.7, 2 * (rot * s)[:, :, 1:], acc * 0.7], 2)

    def _responses(self, x, bias=None):
        out, biases = [], []
        for n, (d, k) in enumerate(self.filters):
            idx = np.arange(N - 8 * d)[:, None] + np.arange(9) * d
            y = np.einsum("nltc,tck->nlk", x[:, idx], k, optimize=True)
            b = np.quantile(y.reshape(-1, y.shape[2]), 0.6, 0) if bias is None else bias[n]
            biases.append(b)
            out += [(y > b).mean(1), y.max(1) * 0.3]            # how often and how strongly the filter fires
        return np.concatenate(out, 1), biases

    def fit(self, x, y):
        from sklearn.linear_model import RidgeClassifier
        f, self.bias = self._responses(x)
        self.mean, self.sd = f.mean(0), f.std(0) + 0.05
        self.model = RidgeClassifier(alpha=self.alpha).fit((f - self.mean) / self.sd, y)
        return self

    def scores(self, x, words):
        s = self.model.decision_function((self._responses(x, self.bias)[0] - self.mean) / self.sd)
        if s.ndim == 1:
            s = np.stack([-s, s], 1)
        out = np.full((len(x), len(words)), -np.inf)
        out[:, np.searchsorted(words, self.model.classes_)] = s
        return out


# ---------------------------------------------------------------------------------- style translator
def learn_translator(d, source, target, words):
    """Per finger (a, b) with target = a * source + b, from takes of `words` by both people, frame i to frame i."""
    a, b = [], []
    for w in words:
        s, t = d.u[(d.word == w) & (d.who == source)], d.u[(d.word == w) & (d.who == target)]
        for x in s:
            for y in t:
                a.append(x)
                b.append(y)
    if not a:
        return np.tile([1.0, 0.0], (5, 1))
    a, b = np.concatenate(a), np.concatenate(b)
    return np.array([np.polyfit(a[:, k], b[:, k], 1) for k in range(5)])


# ----------------------------------------------------------------------------------------------- tests
def zs(s):                      # comparable scores across models
    f = np.where(np.isfinite(s), s, np.nan)
    return np.where(np.isfinite(s), (s - np.nanmean(f, 1, keepdims=True)) / np.nanstd(f, 1, keepdims=True), -np.inf)


def folds(d, test):
    """[(train indices, test indices)]"""
    key = d.who if test == "other person" else np.char.add(np.char.add(d.who, "|"), d.session)
    out = []
    for g in np.unique(key):
        te = np.where(key == g)[0]
        tr = np.where(d.who != g)[0] if test == "other person" else np.where((d.who == d.who[te[0]]) & (key != g))[0]
        te = te[np.isin(d.word[te], d.word[tr])]
        if len(te) and len(np.unique(d.word[tr])) > 1:
            out.append((tr, te))
    return out


def run(d, test, versions):
    plain, conv, tdtw, tconv, truth = [], [[] for _ in range(versions)], [], [[] for _ in range(versions)], []
    D = dtw_all(d.u, d.rot, d.acc)
    x = Conv.inputs(d.u, d.rot, d.acc)
    for tr, te in folds(d, test):
        truth.append(np.searchsorted(d.words, d.word[te]))
        plain.append(dtw_scores(D, tr, te, d.words, d.word))
        nets = [Conv(s).fit(x[tr], d.word[tr]) for s in range(versions)]
        for s, net in enumerate(nets):
            conv[s].append(net.scores(x[te], d.words))
        if test != "other person":
            continue
        a, b = np.full_like(plain[-1], -np.inf), [np.full_like(plain[-1], -np.inf) for _ in nets]
        owner = d.who[tr][0]                                    # translate the new person into the template owner
        for w in np.unique(d.word[te]):                         # the tested word never helps to learn its translator
            m = d.word[te] == w
            line = learn_translator(d, d.who[te[0]], owner, [v for v in d.words if v != w])
            u = d.u.copy()
            u[te] = u[te] * line[:, 0] + line[:, 1]
            a[m] = dtw_scores(dtw_all(u, d.rot, d.acc), tr, te, d.words, d.word)[m]
            xt = Conv.inputs(u[te], d.rot[te], d.acc[te])
            for s, net in enumerate(nets):
                b[s][m] = net.scores(xt, d.words)[m]
        tdtw.append(a)
        for s in range(versions):
            tconv[s].append(b[s])
    y = np.concatenate(truth)
    ok = lambda s: int((s.argmax(1) == y).sum())
    P, C = np.concatenate(plain), [np.concatenate(c) for c in conv]
    avg = sum(zs(c) for c in C) / versions
    print(f"\n{test}: {len(y)} tests")

    def show(name, runs):
        r = [ok(s) for s in runs]
        print(f"   {name:44}{np.mean(r):5.1f}/{len(y)}" + (f"   (versions {min(r)}-{max(r)})" if len(r) > 1 else ""))
    show("DTW", [P])
    show("convolution", C)
    show(f"average of the {versions} convolution versions", [avg])
    if tdtw:
        TD, TC = np.concatenate(tdtw), [np.concatenate(c) for c in tconv]
        show("translator + DTW", [TD])
        show("translator + convolution", TC)
        show("translator + DTW + convolution", [zs(TD) + zs(c) for c in TC])
    same = P.argmax(1) == avg.argmax(1)
    print(f"   DTW and convolution agree {same.sum()} times, right {int((P.argmax(1) == y)[same].sum())} of them")


def main():
    ap = argparse.ArgumentParser(description="Compare DTW, the convolution model and the style translator")
    ap.add_argument("--quick", action="store_true", help="3 convolution versions instead of 12")
    ap.add_argument("--unnamed", default="furkan", help='who recorded takes without a name (the first "you" take)')
    a = ap.parse_args()
    takes = dc.load_recordings(ROOT / "recordings")
    for t in takes:
        t.person = t.person or a.unnamed
    d = Data(takes)
    print(f"{len(takes)} takes, {len(d.words)} words, people: " + ", ".join(f"{p} {int((d.who == p).sum())}" for p in np.unique(d.who)))
    for test in ("other person", "own, other session"):
        run(d, test, 3 if a.quick else 12)


if __name__ == "__main__":
    main()
