"""The recorder's own DTW (tools/dtw_core.py, unchanged) under the three tests of docs/report/, rounds 1-4.
The "recorder DTW" rows of the other scripts are a faster copy at 50 points per sign; this one is the real thing at 100.
  python tools\\fusion_lab\\recorder_dtw.py            the recorder as it is, about 1.5 minutes
  python tools\\fusion_lab\\recorder_dtw.py 50         other number of points per sign; the DTW window stays 15% of the sign"""
import sys, pathlib
from multiprocessing import Pool
from dataclasses import replace
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "fusion_lab")]
import dtw_core as dc

def job(a): qs, trs, cfg = a; return [[dc.distance(q, t, cfg) for t in trs] for q in qs]

if __name__ == "__main__":
    from core import load, session, W, NW
    n_pts = int(sys.argv[1]) if len(sys.argv) > 1 else 100; cfg = dc.Config(frames=n_pts, radius=max(1, round(.15 * n_pts)))
    T = load("snap", "snap3", "snap4"); s = np.array([session(t) for t in T]); y = np.array([W[t.word] for t in T]); n = len(T); RR = (1, 2, 3, 4)
    for t in T: t.feats.clear()
    first = {r: T[np.where(s == r)[0][0]] for r in RR}; jobs, where = [], []
    for how in ("fresh", "old"):                                         # old = open/fist averaged over the other three rounds
        for r in RR:
            tr, te = np.where(s != r)[0], np.where(s == r)[0]; o, c = (np.mean([getattr(first[k], v) for k in RR if k != r], 0).tolist() for v in ("v_open", "v_closed"))
            for part in np.array_split(te, 3):
                jobs.append(([T[i] if how == "fresh" else replace(T[i], v_open=o, v_closed=c, feats={}) for i in part], [T[j] for j in tr], cfg)); where.append((how, part, tr))
    D = {h: np.full((n, n), np.inf) for h in ("fresh", "old")}
    with Pool(6) as pool:
        for (h, p, tr), d in zip(where, pool.map(job, jobs, chunksize=1)): D[h][np.ix_(p, tr)] = d
    B = {h: np.stack([D[h][:, y == w].min(1) for w in range(NW)], 1) for h in D}; print(f"{n_pts} points per sign, window {cfg.radius}")
    for h in B: print(f"  {h} calibration: {(B[h].argmin(1) == y).sum()} of {n} right")
    kn, un = [], []
    for r in RR:                                                         # untaught words: 4 words at a time are left out, as in extra.strangers
        for g in np.array_split(np.random.default_rng(3).permutation(NW), 5): q = np.where(s == r)[0]; Z = B["fresh"][q].copy(); Z[:, g] = np.inf; b = -np.log(Z.min(1)); new = np.isin(y[q], g); kn += list(b[~new]); un += list(b[new])
    print(f"  untaught words accepted: {(np.array(un) >= np.percentile(kn, 5)).sum()} of {len(un)}")
