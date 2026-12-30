"""Finger speed as model input (Fuat's idea): how fast each finger bends, instead of how far it is bent, or next to it.

    python tools\\word_lab\\speed.py --check     with speed switched off, are the scores equal to models.py? (seconds)
    python tools\\word_lab\\speed.py             every version on the training takes, the tests of tests.py; writes results_50/speed.json

How the speed is made, for every finger:
  1. raw volts, 50 ms median against contact jumps (the usual 170 ms median turns a fast bend into a step)
  2. slope, smoothed with a bell-shaped filter of "width" ms. This is a fixed convolution along time
  3. divided by the calibration (fist - open), so 1 = from open to fist. A constant error in the open volts does not change it
  4. per sign: times the length of the sign, so a slow and a fast version of a sign have the same speed curve. per second: not
  5. one factor for all fingers, from the training takes, that makes speed as large as the finger values are. So weight 1 = counts the same
The cut and the points per sign are the same as for the finger values.

spec = a spec of models.py + speed (weight, finger values have 1), bend (0 = speed instead of finger values), width, per."""
from data import Clean, Data, arguments, load, plan, resample_evenly
import numpy as np
from numba import njit, prange
import models
from models import SCALE, Average, Conv, Fused, Model, PerPerson, Trees, _back, by_word, filters, levels
import tests

BEND, MOTION, SPEED = slice(0, 5), slice(5, 17), slice(17, 22)     # channels of a sign


# ---------------------------------------------------------------------------------------------- speed of one take
def finger_speed(c, n, vo=None, vc=None, width=100., per="sign"):
    """-> [n, 5] in calibrated finger range, [n, 5] in the finger's own range within the take."""
    vo, vc = (c.open, c.fist) if vo is None else (vo, vc)
    usual = c.volts()
    s, e = c.trim(vo, vc, usual)
    sigma = width / 1000 * c.rate / 2.355                          # width = full width of the bell at half its height
    r = int(3 * sigma + 1)
    k = np.arange(-r, r + 1)
    g = np.exp(-.5 * (k / sigma) ** 2)
    slope = -k * g / (k * k * g).sum()
    v = np.pad(c.volts(50.), ((r, r), (0, 0)), "edge")
    dv = np.stack([np.convolve(v[:, f], slope, "valid") for f in range(5)], 1) * ((e - s) if per == "sign" else c.rate)
    return resample_evenly(-dv[s:e] / (vo - vc), n), resample_evenly(-dv[s:e] / (np.ptp(usual, 0) + .03), n)


def add(S, clean, calibration, width, per, factor=None):
    """Puts "speed" and "speed own" into a batch of data.py. -> the two factors, learned here when not given."""
    v = [finger_speed(c, S["lin"].shape[1], *(calibration(c) if calibration else (None, None)), width, per) for c in clean]
    v = [np.array([x[i] for x in v]) for i in (0, 1)]
    if factor is None:
        size = [np.sqrt(((S[b] - S[b].mean(1, keepdims=True)) ** 2).mean()) for b in ("cut", "own")]
        factor = [z / np.sqrt((x ** 2).mean()) for z, x in zip(size, v)]
    for name, x, f, z in zip(("speed", "speed own"), v, factor, (1.6, 1.6)):
        S.a[name] = np.clip(x * f, -z, z)
    return factor


def add_to(d, clean, width, per):
    """Finger speed for both batches of a data.Data."""
    d.factor = add(d.S, clean, None, width, per)
    add(d.old, clean, d.other_calibration, width, per, d.factor)


# ------------------------------------------------------------------------------------- DTW for any number of channels
@njit(fastmath=models.SAFE, cache=True)
def _table(x, t, w, rad):
    Lx, Lt = len(x), len(t)
    D = np.full((Lx + 1, Lt + 1), np.inf)
    D[0, 0] = 0.
    for i in range(Lx):
        for j in range(max(0, i - rad), min(Lt, i + rad + 1)):
            s = 0.
            for c in range(len(w)):
                e = x[i, c] - t[j, c]
                s += w[c] * e * e
            D[i + 1, j + 1] = s + min(D[i, j], D[i, j + 1], D[i + 1, j])
    return D


@njit(parallel=True, cache=True)
def dtw(X, T, w, rad):
    n, m, L = len(X), len(T), X.shape[1]
    out = np.empty((n, m))
    for k in prange(n * m):
        out[k // m, k % m] = _table(X[k // m], T[k % m], w, rad)[L, L] / L
    return out


@njit(parallel=True, cache=True)
def align(X, T, w, rad):
    """Take p rewritten on the clock of template p."""
    n, L, C = X.shape
    out = np.zeros((n, L, C))
    for p in prange(n):
        D = _table(X[p], T[p], w, rad)
        i, j, count = L, L, np.zeros(L)
        while i > 0 and j > 0:
            for c in range(C):
                out[p, j - 1, c] += X[p, i - 1, c]
            count[j - 1] += 1
            i, j = _back(D, i, j)
        for j in range(L):
            for c in range(C):
                out[p, j, c] /= max(count[j], 1.)
    return out


def average(X, y, w, rad, rounds):
    u, own = np.unique(y, return_inverse=True)
    T = np.array([X[own == k][0] for k in range(len(u))])
    for k in range(len(u)):
        q = np.where(own == k)[0]
        if len(q) > 2:
            T[k] = X[q[dtw(X[q], X[q], w, rad).sum(1).argmin()]]
    n = np.bincount(own)[:, None, None]
    for _ in range(rounds):
        A = align(X, T[own], w, rad)
        T = np.zeros_like(T)
        np.add.at(T, own, A)
        T /= n
    return u, T, own


@njit(parallel=True, cache=True)
def _priced(X, R, T, w, pa, pb, lo, hi, rad, rounds=3, c0=.35):
    """models._priced with speed: a finger's gain also stretches its speed, its offset does not change it. R: fingers without limits."""
    n, m, L = len(X), len(T), X.shape[1]
    out = np.empty((n, m))
    for k in prange(n * m):
        p, q = k // m, k % m
        x, t, raw = X[p], T[q], R[p]
        D = _table(x, t, w, rad)
        I, J, P, i, j = np.empty(2 * L, np.int64), np.empty(2 * L, np.int64), 0, L, L
        while i > 0 and j > 0:
            I[P], J[P] = i - 1, j - 1
            P += 1
            i, j = _back(D, i, j)
        total = D[L, L] / L
        for f in range(5):
            wf, ws, h, before = w[f], w[17 + f], 17 + f, 0.
            for z in range(P):
                before += wf * (x[I[z], f] - t[J[z], f]) ** 2 + ws * (x[I[z], h] - t[J[z], h]) ** 2
            before /= L
            a, b = 1., 0.
            for r in range(rounds):
                sxx = sx = s1 = sxt = st = vxx = vxt = 0.
                for z in range(P):
                    xx, tt, vx, vt = raw[I[z], f], t[J[z], f], x[I[z], h], t[J[z], h]
                    v = 1. / (1. + ((a * xx + b - tt) / c0) ** 2) if r else 1.
                    y = 1. / (1. + ((a * vx - vt) / c0) ** 2) if r else 1.
                    if tt <= lo + .02 or tt >= hi - .02:
                        v *= .3
                    sxx += v * xx * xx
                    sx += v * xx
                    s1 += v
                    sxt += v * xx * tt
                    st += v * tt
                    vxx += y * vx * vx
                    vxt += y * vx * vt
                A, B, C = (wf * sxx + ws * vxx) / L + pa, wf * sx / L, wf * s1 / L + pb
                E, F = (wf * sxt + ws * vxt) / L + pa, wf * st / L
                det = A * C - B * B
                a, b = max(.3, (E * C - B * F) / det), (A * F - B * E) / det
            after = 0.
            for z in range(P):
                after += wf * (min(max(a * raw[I[z], f] + b, lo), hi) - t[J[z], f]) ** 2 + ws * (a * x[I[z], h] - t[J[z], h]) ** 2
            after = after / L + pa * (a - 1) ** 2 + pb * b * b
            if after < before:
                total += after - before
        out[p, q] = total
    return out


# ---------------------------------------------------------------------------------------------- the models with speed
def channel_weights(bend, speed, rotation=1., movement=.5, share=1.):
    """Same scale as models.weights(): rotation, movement and the correction price keep their meaning when speed is added."""
    return np.r_[[share * bend / 5] * 5, [rotation] * 9, [movement] * 3, [share * speed / 5] * 5] / (share + rotation + movement)


def joined(S, fingers, bend, speed, scale=SCALE, X=None, gain=1.):
    """For the models without DTW: channels scaled like the DTW cost. Speed instead of values takes the place of the values.
    X, gain: an altered copy (models.worn_again) and how much its fingers were stretched; that stretches their speed as well."""
    v = S["speed own" if fingers == "own" else "speed"] * (np.sqrt(speed) * scale[0]) * (1. if fingers == "own" else gain)
    x = np.concatenate([S[fingers], S["motion"]], 2) if X is None else X
    if not bend:
        return np.concatenate([v, x[:, :, 5:] * scale[5:]], 2)
    return np.concatenate([x * scale, v], 2) if speed else x * scale


class SpeedPlain(Model):
    def __init__(s, fingers="01", window=.16, bend=1., speed=1., share=1., rotation=1., movement=.5):
        s.fingers, s.window, s.w = fingers, window, np.sqrt(channel_weights(bend, speed, rotation, movement, share))

    def signal(s, S):
        return np.concatenate([S[s.fingers], S["motion"], S["speed"]], 2) * s.w

    def score(s, te, state=None):
        X = s.signal(te)
        return by_word(dtw(X, s.signal(s.tr), np.ones(22), round(s.window * X.shape[1])), s.tr["y"], s.nw)


class SpeedConv(Conv):
    def __init__(s, fingers="cut", seed=0, alpha=300., bend=1., speed=1., **settings):
        super().__init__(fingers, seed, alpha, **settings)
        s.bend, s.speed = bend, speed
        s.key += f" {bend} {speed}"

    def responses(s, S, base=None):
        return S.add(s.key, lambda S: filters(joined(S, s.fingers, s.bend, s.speed, s.scale), *s.how))

    def altered(s, S):
        rg = np.random.default_rng(7)

        def copy(S):
            start = rg.bit_generator.state                         # worn_again() draws the fingers' stretch first; the speed needs the same one
            gain = np.exp(rg.normal(0, s.shake, (len(S), 1, 5)))
            rg.bit_generator.state = start
            X = models.worn_again(S, s.fingers, s.shake, rg)
            return filters(joined(S, s.fingers, s.bend, s.speed, s.scale, X, gain), *s.how)
        return S.add(f"{s.key} {s.copies} {s.shake}", lambda S: np.stack([copy(S) for _ in range(s.copies)], 1).astype(np.float32))

    prepare = responses


class SpeedTrees(Trees):
    def __init__(s, bend=1., speed=1.):
        s.bend, s.speed = bend, speed

    def features(s, S, base=None):
        return S.add(f"levels {s.bend} {s.speed}", lambda S: levels(joined(S, "cut", s.bend, s.speed)))

    prepare = features


class SpeedFused(Fused):
    """models.Fused with 5 more channels. The gain of a wearing or of a word's correction also stretches the speed."""

    def __init__(s, bend=1., speed=1., rotation=1., movement=.5, **settings):
        super().__init__(rotation=rotation, movement=movement, **settings)
        s.c = channel_weights(bend, speed, rotation, movement)

    def fit(s, tr, nw):
        s.nw, F, M, V, y, wear = nw, tr["lin"], tr["motion"], tr["speed"], tr["y"], tr["wear"]
        s.points = F.shape[1]
        s.rad = max(1, round(s.window * s.points))
        W, none = np.unique(wear), np.tile([1., 0.], (5, 1))
        ab = {w: none for w in W}
        for _ in range(4):
            own_ab = np.stack([ab[w] for w in wear])
            gain, offset = own_ab[:, None, :, 0], own_ab[:, None, :, 1]
            s.rest = np.median(tr["rest"] * own_ab[:, :, 0] + own_ab[:, :, 1], 0)
            s.u, s.T, own = average(np.concatenate([s.signal(F * gain + offset, M), V * gain], 2), y, s.c, s.rad, 3)
            many = np.bincount(own)[own] > 1
            taught = [w for w in W if (many & (wear == w)).any()]
            if len(taught) < 2:
                break
            U = align(np.concatenate([F, M, V], 2), s.T[own], s.c, s.rad)[:, :, BEND]
            for w in taught:
                q = many & (wear == w)
                ab[w] = s.wearing_scale(U[q], s.T[own[q]][:, :, BEND], tr["rest"][wear == w])
            mean = np.mean([ab[w] for w in taught], 0)
            for w in taught:
                ab[w] = np.stack([ab[w][:, 0] / mean[:, 0], (ab[w][:, 1] - mean[:, 1]) / mean[:, 0]], 1)
        return s

    def score(s, te, state=None):
        F = te["lin"] + s.table * (s.rest - te["rest"])[:, None]
        X = np.concatenate([s.signal(F, te["motion"]), te["speed"]], 2)
        S = np.full((len(X), s.nw), -np.inf)
        S[:, s.u] = -_priced(X, np.ascontiguousarray(np.clip(F, -1.5, 3.)), s.T, s.c, s.price, s.price, *s.limits, s.rad)
        return S


KINDS = {"plain": SpeedPlain, "conv": SpeedConv, "trees": SpeedTrees, "fused": SpeedFused}


def inside(spec):
    """The models a combined model is made of."""
    return spec.get("models", []) + ([spec["model"]] if "model" in spec else [])


def has_speed(spec):
    return "speed" in spec or any(map(has_speed, inside(spec)))


def make(spec):
    """models.make() for models with and without speed."""
    if not has_speed(spec):
        return models.make(spec)
    if spec["kind"] == "average":
        return Average(*map(make, spec["models"]), shares=spec.get("shares"), judge=spec.get("judge"))
    if spec["kind"] == "per person":
        return PerPerson(spec["model"], make)
    return KINDS[spec["kind"]](**{k: v for k, v in spec.items() if k not in ("kind", "width", "per", *models.SAMPLING)})


def preparation(spec):
    """How add_to() must prepare the takes: width in ms, per sign or per second."""
    s = next((preparation(m) for m in inside(spec) if has_speed(m)), None)
    return s or (spec.get("width", 100.), spec.get("per", "sign"))


# ------------------------------------------------------------------------------------------------- the versions
FAMILIES = {n: models.SPECS[n] for n in ("Fused DTW", "DTW and convolution, averaged", "DTW, finger values limited to 0-1", "Convolution", "Trees")}
HOW = {                                                            # name -> bend, speed, width, per
    "speed instead": (0., 1., 100., "sign"), "speed instead, width 50 ms": (0., 1., 50., "sign"), "speed instead, width 200 ms": (0., 1., 200., "sign"),
    "speed next to it": (1., 1., 100., "sign"), "speed next to it, width 50 ms": (1., 1., 50., "sign"), "speed next to it, width 200 ms": (1., 1., 200., "sign"),
    "speed next to it, counts half": (1., .5, 100., "sign"), "speed next to it, counts double": (1., 2., 100., "sign"), "speed next to it, per second": (1., 1., 100., "second"),
}


def with_speed(spec, bend, speed, width, per):
    if spec["kind"] == "average":
        return spec | dict(models=[with_speed(m, bend, speed, width, per) for m in spec["models"]])
    if spec["kind"] == "per person":
        return spec | dict(model=with_speed(spec["model"], bend, speed, width, per))
    return spec | dict(bend=bend, speed=speed, width=width, per=per)


def versions():
    out = {}
    for n, spec in FAMILIES.items():
        out[n] = spec
        out |= {f"{n}, {how}": with_speed(spec, *x) for how, x in HOW.items()}
    for n in ("Convolution", "DTW and convolution, averaged"):      # other random filters, to see how much is only their luck
        for seed in (1, 2):
            again = lambda s: s | dict(seed=seed) if s["kind"] == "conv" else s | dict(models=[again(m) for m in s["models"]]) if s["kind"] == "average" else s
            out |= {f"{k}, filters {seed + 1}": again(out[k]) for k in (n, f"{n}, speed instead", f"{n}, speed next to it")}
    only = dict(kind="fused", rotation=0., movement=0.)            # shows what the fingers alone can tell; no candidate
    return out | {"Fingers only": with_speed(only, 1., 0., 100., "sign"), "Fingers only, speed instead": with_speed(only, *HOW["speed instead"]),
                  "Fingers only, speed next to it": with_speed(only, *HOW["speed next to it"])}


def check(clean):
    """Speed switched off = the models of models.py."""
    d = Data(clean, 50)
    add_to(d, clean, 100., "sign")
    tr = d.S["number"] != 2
    print("factor that makes speed as large as the finger values:", np.round(d.factor, 3), "| largest speed at the limit:", f"{100 * (abs(d.S['speed']) >= 1.6).mean():.2f}% of the values")
    for n, spec in FAMILIES.items():
        a, b = (m.fit(d.S.take(tr), len(d.words)).score(d.old.take(~tr)) for m in (models.make(spec), make(with_speed(spec, 1., 0., 100., "sign"))))
        print(f"   {n:38} largest difference {abs(a - b).max():.1e}")


def main():
    ap = arguments("Finger speed instead of or next to the finger values, training takes")
    ap.add_argument("--check", action="store_true", help="only compare the code with models.py")
    a = ap.parse_args()
    p = plan(a)
    clean = [Clean(r, t) for r, t in load(p)]
    if a.check:
        return check(clean)
    r, v = tests.Results(p, "speed"), versions()
    r.run(v, clean)
    for n in FAMILIES:
        r.table([k for k in v if k == n or k.startswith(n + ", speed") and "filters" not in k], against=n)
    r.table([k for k in v if "filters" in k])
    r.table([k for k in v if k.startswith("Fingers only")], against="Fingers only")


if __name__ == "__main__":
    main()
