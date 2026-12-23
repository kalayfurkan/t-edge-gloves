"""Second, fairer test bench. A model has  fit(train) -> self,  listen(takes) -> state  and  score(takes, state) -> [n, words].
fresh = first sign after putting the glove on. warm = the glove has already heard the other signs of this wearing (words NOT told; tested sign left out)."""
from tol import *
FROLE = [c for c in GOOD if words[c] not in ("this_it", "deaf_1")]      # you / this_it / deaf_1 share one hand shape: only 'you' lends its fingers
MROLE = GOOD; NF, NM = len(FROLE), len(MROLE); NV = NF * NM
class Bench:
    def __init__(b, S, rounds=(1, 2, 3), test=None, P=None, nvoc=20, seed=100):
        b.S, b.rounds, b.test = S, rounds, test or rounds; b.P = P
        b.ix = {(c, r): np.where((S.y == c) & (S.ses == r))[0][0] for c in GOOD for r in rounds}; b.VOC = [np.random.default_rng(seed + v).choice(NV, 50, replace=False) for v in range(nvoc)]
    def imagine(b, S, r):                                        # 288 words of one round
        A = np.array([(b.ix[c, r], b.ix[d, r]) for c in FROLE for d in MROLE]); return Set({k: v[A[:, 0]] for k, v in S.F.items()}, S.M[A[:, 1]], np.arange(NV), np.full(NV, r), (S.dur[A[:, 0]] + S.dur[A[:, 1]]) / 2), A
def cat(L_): return Set({k: np.concatenate([s.F[k] for s in L_]) for k in L_[0].F}, np.concatenate([s.M for s in L_]), np.concatenate([s.y for s in L_]), np.concatenate([s.ses for s in L_]), np.concatenate([s.dur for s in L_]))
def badcal(S, P, r, rg, sev):                                    # one wearing with a badly done open/fist calibration, same error for every take
    q = np.where(S.ses == r)[0]; do, dc_ = rg.normal(0, .025 * sev, 5), rg.normal(0, .025 * sev, 5); o = []
    for i in q: p = dict(P[i]); p["vo"] = p["vo"] + do; p["vc"] = np.minimum(p["vc"] + dc_, p["vo"] - .04); o.append(p)
    return mkset(o, S.y[q], S.ses[q])
class M0:                                                        # wraps a plain function model
    def __init__(s, f): s.f = f
    def fit(s, tr, nw): s.tr, s.nw = tr, nw; return s
    def listen(s, ctx): return None
    def score(s, te, st=None): return s.f(s.tr, te, s.nw)
LOG = {}
def run(name, mk, b, warm=True, parts=("real", "fing", "dict", "all", "bad"), nbad=6, own_dict=False, quiet=False):
    """own_dict: train again for every imaginary dictionary (needed for models that learn from the other words)"""
    t0 = time.time(); S = b.S; R = {k: [] for k in ("real", "fing", "all", "dict", "real_w", "fing_w", "all_w", "dict_w", "bad", "bad_w")}; DET = []
    for r in b.test:
        tr_ix = np.where(S.ses != r)[0] if len(b.test) > 1 else np.where(S.ses < r)[0]; te_ix = np.where((S.ses == r) & np.isin(S.y, S.y[tr_ix]))[0]; tr, te = S.take(tr_ix), S.take(te_ix)
        trr = [q for q in b.rounds if q in set(S.ses[tr_ix])]
        m = mk().fit(tr, NW); yy = te.y; states = [m.listen(te.take(np.delete(np.arange(len(yy)), i))) for i in range(len(yy))] if warm else [None]
        warmable = warm and states[0] is not None
        def sc(model, T, own):                                   # own[i] = which real take lends its fingers -> its state must not have heard it
            if not warmable: return None
            O = np.full((len(T.y), model.nw), -np.inf)
            for i in np.unique(own): q = own == i; O[q] = model.score(T.take(np.where(q)[0]), states[i])
            return O
        ident = np.arange(len(yy))
        if "real" in parts:
            R["real"].append(m.score(te).argmax(1) == yy)
            if warmable: R["real_w"].append(sc(m, te, ident).argmax(1) == yy)
        if "fing" in parts:
            tf, trf = only(te, "fingers"), only(tr, "fingers"); g = np.isin(yy, FROLE); mf = mk(); mf.fingers_only = True; mf.fit(tr, NW); tf = te if getattr(mf, "native_fingers", False) else tf
            if not getattr(mf, "native_fingers", False): mf = mk().fit(trf, NW)
            s = mf.score(tf); s[:, [c for c in range(NW) if c not in FROLE]] = -np.inf; R["fing"].append((s.argmax(1) == yy)[g])
            if warmable: s = sc(mf, tf, ident); s[:, [c for c in range(NW) if c not in FROLE]] = -np.inf; R["fing_w"].append((s.argmax(1) == yy)[g])
        if "bad" in parts:
            rg = np.random.default_rng(50 + r)
            for _ in range(nbad):
                B_ = badcal(S, b.P, r, rg, 2.); B_ = B_.take(np.where(np.isin(B_.y, S.y[tr_ix]))[0]); R["bad"].append(m.score(B_).argmax(1) == B_.y)
                if warmable: st = [m.listen(B_.take(np.delete(ident, i))) for i in ident]; R["bad_w"].append(np.array([m.score(B_.take([i]), st[i]).argmax() == B_.y[i] for i in ident]))
        if "all" in parts or "dict" in parts:
            tI = cat([b.imagine(S, q)[0] for q in trr]); eI, A = b.imagine(S, r); own = np.array([np.where(te_ix == a)[0][0] for a in A[:, 0]])
            if not own_dict or "all" in parts:
                mi = mk().fit(tI, NV); full = mi.score(eI); fw = sc(mi, eI, own); R["all"].append(full.argmax(1) == eI.y)
                if warmable: R["all_w"].append(fw.argmax(1) == eI.y); DET.append((fw, eI.y, r))
                else: DET.append((full, eI.y, r))
            if "dict" in parts:
                for v in b.VOC:
                    lut = np.full(NV, -1); lut[v] = np.arange(50)
                    if own_dict:
                        a, e = tI.take(np.where(np.isin(tI.y, v))[0]), eI.take(np.where(np.isin(eI.y, v))[0]); o2 = own[np.isin(eI.y, v)]; a.y, e.y = lut[a.y], lut[e.y]; md = mk().fit(a, 50); R["dict"].append(md.score(e).argmax(1) == e.y)
                        if warmable: R["dict_w"].append(sc(md, e, o2).argmax(1) == e.y)
                    else:
                        k = np.isin(eI.y, v); R["dict"].append(full[k][:, v].argmax(1) == lut[eI.y[k]])
                        if warmable: R["dict_w"].append(fw[k][:, v].argmax(1) == lut[eI.y[k]])
    r = {k: np.mean(np.concatenate(v)) for k, v in R.items() if v}; r["det"] = DET; LOG[name] = r
    f = lambda k: (f"{r[k]*100:5.1f}" if k in r else "    -") + (f"/{r[k+'_w']*100:5.1f}" if k + "_w" in r else "/    -")
    if not quiet: print(f"{name:52} real {f('real')} | fingers {f('fing')} | bad calibration {f('bad')} | 50 imaginary {f('dict')} | {NV} {f('all')}  [{time.time()-t0:.0f}s]", flush=True)
    return r
B3 = Bench(REAL, P=P3)
def plain(kind="01", **k): return lambda: M0(dtwm(kind, **k))
