"""Shared code: reading a recording, cleaning it, and turning it into a feature vector.

Only the sensor columns of a recording are used.  File name, date, person and
calibration id never enter the features.
"""
import os
import numpy as np
import pandas as pd

FLEX = ["flex_thumb_v", "flex_index_v", "flex_middle_v", "flex_ring_v", "flex_pinky_v"]
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
ACC = ["acc_x", "acc_y", "acc_z"]
QUAT = ["quat_w", "quat_x", "quat_y", "quat_z"]
FS = 50.0          # common time grid, Hz (the motion sensor's own update rate)
VSUPPLY = 3.3


# ----------------------------------------------------------------------------- reading
def read_recording(path):
    d = pd.read_csv(path)
    missing = [c for c in ["t_ms"] + FLEX + ACC + QUAT if c not in d.columns]
    if missing:
        raise ValueError("recording is missing columns: %s" % missing)
    return d


# ----------------------------------------------------------------------------- cleaning
def clean_flex(v, win=9, q=0.75, smooth=5):
    """Remove the short downward spikes in the flex voltages.

    About one sample in five is pulled down by 5-60 mV for a single sample (seen in
    every dev recording, all fingers at once).  The spikes only go down, so a running
    upper quantile follows the true level; a short running mean then removes the
    quantisation steps.
    """
    s = pd.DataFrame(v)
    s = s.rolling(win, center=True, min_periods=1).quantile(q)
    s = s.rolling(smooth, center=True, min_periods=1).mean()
    return s.values


def quat_to_rot(q):
    """(n,4) unit quaternions w,x,y,z -> (n,3,3) rotation matrices sensor->world."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - w * z); R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y); R[:, 2, 1] = 2 * (y * z + w * x); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def preprocess(d, flex_mode="ratio", flex_range=None):
    """Clean one recording and put all channels on a uniform 50 Hz grid.

    Returns a dict with
      t        time, s
      flex     (n,5) finger bend, relative to the flat hand at the start of THIS recording
      up       (n,3) the world 'up' direction seen in the sensor's axes (tilt; independent of heading)
      xw, zw   (n,3) sensor x axis (along the fingers) and z axis (back of hand) in a world frame
               that is turned so that the fingers point along +x at the start (removes the
               arbitrary heading of the recording)
      gyr      (n,3) angular velocity in sensor axes, rad/s, from the orientation
      acc      (n,3) linear acceleration, sensor axes
      accw     (n,3) linear acceleration, heading-aligned world axes
      onset    index of the first sample of the movement
    """
    t_raw = d["t_ms"].values.astype(float) / 1000.0
    t = np.arange(0.0, t_raw[-1] + 1e-9, 1.0 / FS)

    # ---- flex: despike at the native rate, then sample on the grid
    fv = clean_flex(d[FLEX].values.astype(float))
    fv = np.column_stack([np.interp(t, t_raw, fv[:, j]) for j in range(5)])

    # ---- IMU: values are held between 50 Hz updates -> take the value in force at each grid time
    idx = np.clip(np.searchsorted(t_raw, t, side="right") - 1, 0, len(t_raw) - 1)
    q = d[QUAT].values.astype(float)[idx]
    # keep the quaternion sign continuous
    flip = np.sign(np.sum(q[1:] * q[:-1], axis=1)); flip[flip == 0] = 1
    q[1:] *= np.cumprod(flip)[:, None]
    acc = d[ACC].values.astype(float)[idx]
    R = quat_to_rot(q)

    # heading at the start: direction of the fingers in the horizontal plane
    n0 = max(2, min(5, len(t)))
    yaw0 = np.arctan2(R[:n0, 1, 0].mean(), R[:n0, 0, 0].mean())
    c, s = np.cos(-yaw0), np.sin(-yaw0)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    Ra = Rz[None] @ R                       # heading-aligned orientation
    up = Ra[:, 2, :]                        # world up in sensor axes
    xw = Ra[:, :, 0]; zw = Ra[:, :, 2]

    # angular velocity (sensor axes) from successive orientations
    dR = np.einsum("nji,njk->nik", R[:-1], R[1:])          # R_t^T R_{t+1}
    gyr = np.column_stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]]) / 2 * FS
    gyr = np.vstack([gyr, gyr[-1:]]) if len(gyr) else np.zeros((len(t), 3))
    # the 50 Hz updates do not line up exactly with the grid (a step can hold 0 or 2 updates),
    # which makes the raw difference jitter -> 100 ms running mean
    gyr = pd.DataFrame(gyr).rolling(5, center=True, min_periods=1).mean().values
    acc = pd.DataFrame(acc).rolling(3, center=True, min_periods=1).mean().values

    accw = np.einsum("nij,nj->ni", Ra, acc)

    # ---- movement onset: first sustained rotation or acceleration
    act = np.maximum(np.linalg.norm(gyr, axis=1) / 0.35, np.linalg.norm(acc, axis=1) / 0.7)
    moving = pd.Series(act > 1).rolling(3, min_periods=1).min().shift(-2).fillna(0).values > 0
    onset = int(np.argmax(moving)) if moving.any() else 0
    onset = max(onset - 2, 0)
    # do not let the "movement" be shorter than 0.4 s
    onset = min(onset, max(len(t) - int(0.4 * FS), 0))

    # ---- flex relative to this recording's own flat-hand start
    nb = max(onset, 4)
    base = np.median(fv[:nb], axis=0)
    if flex_mode == "delta":            # plain voltage drop
        flex = base[None] - fv
    elif flex_mode == "ratio":          # fractional voltage drop
        flex = (base[None] - fv) / base[None]
    elif flex_mode == "logr":           # log of sensor resistance relative to flat hand
        r = VSUPPLY / np.clip(fv, 1e-3, VSUPPLY - 1e-3) - 1.0
        r0 = VSUPPLY / np.clip(base, 1e-3, VSUPPLY - 1e-3) - 1.0
        flex = np.log(r / r0[None])
    elif flex_mode == "calrange":       # voltage drop as a fraction of the calibration's open-hand-to-fist range
        flex = (base[None] - fv) / np.asarray(flex_range)[None]
    else:
        raise ValueError(flex_mode)

    return dict(t=t, flex=flex, up=up, xw=xw, zw=zw, gyr=gyr, acc=acc, accw=accw, onset=onset, base=base, fv=fv)


# ----------------------------------------------------------------------------- features
def _segment_means(x, k):
    """Mean of each of k equal time slices of x (n,c) -> (k,c)."""
    n = len(x)
    edges = np.linspace(0, n, k + 1)
    out = np.empty((k, x.shape[1]))
    for i in range(k):
        a = int(np.floor(edges[i])); b = max(int(np.ceil(edges[i + 1])), a + 1)
        out[i] = x[a:min(b, n)].mean(axis=0)
    return out


def feature_blocks(p, k=8):
    """Named blocks of features for one preprocessed recording.

    The movement (from onset to the end of the file) is cut into k equal time slices,
    so a fast and a slow version of the same sign give similar numbers.
    """
    o = p["onset"]; sl = slice(o, None)
    n = len(p["t"]) - o
    ne = max(int(0.12 * FS), 2)                     # last 120 ms = end pose
    B = {}
    flex, up, xw, zw, gyr, acc, accw = (p[c][sl] for c in ["flex", "up", "xw", "zw", "gyr", "acc", "accw"])

    # end pose: hand shape and orientation at the end of the sign
    B["end_flex"] = flex[-ne:].mean(axis=0)
    B["end_up"] = up[-ne:].mean(axis=0)
    B["end_head"] = np.r_[xw[-ne:].mean(axis=0)[:2], zw[-ne:].mean(axis=0)[:2]]

    # time-normalised trajectories
    B["traj_flex"] = _segment_means(flex, k).ravel()
    B["traj_up"] = _segment_means(up, k).ravel()
    B["traj_head"] = _segment_means(np.column_stack([xw[:, :2], zw[:, :2]]), k).ravel()
    B["traj_gyr"] = _segment_means(gyr, k).ravel()
    B["traj_acc"] = _segment_means(acc, k).ravel()
    B["traj_accw"] = _segment_means(accw, k).ravel()

    # whole-movement summaries
    B["stat_flex"] = np.r_[flex.mean(0), flex.max(0), flex.min(0), flex.std(0)]
    B["stat_up"] = np.r_[up.mean(0), up.max(0), up.min(0), up.std(0)]
    gm = np.linalg.norm(gyr, axis=1); am = np.linalg.norm(acc, axis=1)
    half = slice(n // 2, None)
    def crossings(x):
        x = x - x.mean()
        thr = 0.25 * (x.std() + 1e-9)
        s = np.sign(np.where(np.abs(x) < thr, 0, x)); s = s[s != 0]
        return float((np.diff(s) != 0).sum())
    B["stat_dyn"] = np.r_[
        np.abs(gyr).mean(0), gyr.std(0), np.abs(acc).mean(0), acc.std(0),
        np.abs(accw).mean(0), accw.std(0),
        gm.mean(), gm.max(), am.mean(), am.max(),
        gm[half].mean(), am[half].mean(),                       # how lively the second half is
        np.abs(np.diff(flex, axis=0)).sum(0),                   # total finger travel
        [crossings(gyr[half][:, j]) for j in range(3)],         # repeated movements (shaking, tapping)
        [crossings(flex[half][:, j]) for j in range(5)],
    ]
    B["dur"] = np.r_[n / FS]
    return B


def featurize(path_or_df, blocks, k=8, flex_mode="ratio"):
    d = read_recording(path_or_df) if isinstance(path_or_df, str) else path_or_df
    p = preprocess(d, flex_mode=flex_mode)
    B = feature_blocks(p, k=k)
    return np.concatenate([np.atleast_1d(B[b]).astype(float) for b in blocks])


def block_table(files, data_dir, k=8, flex_mode="ratio", flex_ranges=None):
    """All blocks for a list of recordings -> dict block -> (n, d) array."""
    rows = []
    for i, f in enumerate(files):
        p = preprocess(read_recording(os.path.join(data_dir, f)), flex_mode=flex_mode,
                       flex_range=None if flex_ranges is None else flex_ranges[i])
        rows.append(feature_blocks(p, k=k))
    return {b: np.vstack([np.atleast_1d(r[b]) for r in rows]) for b in rows[0]}


def sequence(path, n=40, flex_mode="ratio"):
    """Fixed-length multichannel sequence of the movement (used by the DTW experiment only)."""
    p = preprocess(read_recording(path), flex_mode=flex_mode)
    o = p["onset"]
    x = np.column_stack([p["flex"], p["up"], p["xw"][:, :2], p["zw"][:, :2]])[o:]
    ti = np.linspace(0, len(x) - 1, n)
    return np.column_stack([np.interp(ti, np.arange(len(x)), x[:, j]) for j in range(x.shape[1])])


# ----------------------------------------------------------------------------- the chosen recipe
# Frozen on the development data, before the test set was read (see out/PLAN_BEFORE_TEST.md).
RECIPE = dict(blocks=["traj_flex", "traj_up", "traj_head", "stat_dyn"], k=8, flex_mode="ratio")


def recipe_features(files, data_dir):
    T = block_table(files, data_dir, k=RECIPE["k"], flex_mode=RECIPE["flex_mode"])
    return np.hstack([T[b] for b in RECIPE["blocks"]])


def make_model():
    """Chosen model: standardise, then linear discriminant analysis with automatic (Ledoit-Wolf) shrinkage."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
