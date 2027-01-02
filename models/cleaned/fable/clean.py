"""Clean-up of model 7 (Fable): one recording -> 133 numbers.

  1. finger volts: short downward spikes removed, then the voltage drop as a fraction of the flat hand's volts at the start
  2. everything at 50 readings per second, the direction at the start turned to zero
  3. the movement, from its first moment to the end, cut into 8 equal parts in time
Saved: x = mean finger bend (40), tilt (24) and direction (32) of every part, and 37 numbers about how lively the movement is.
The calibration is not used. Copied from fable_work/runs/all_recordings/work/common.py (its chosen recipe) and fable_work/tools/fable_data.py, same numbers."""
import io

import numpy as np
import pandas as pd

FLEX = ["flex_thumb_v", "flex_index_v", "flex_middle_v", "flex_ring_v", "flex_pinky_v"]
ACC = ["acc_x", "acc_y", "acc_z"]
QUAT = ["quat_w", "quat_x", "quat_y", "quat_z"]
COLUMNS = {"t_ms": "t_ms", **{f"v{i}": c for i, c in enumerate(FLEX)}, "ax": "acc_x", "ay": "acc_y", "az": "acc_z",
           "qw": "quat_w", "qx": "quat_x", "qy": "quat_y", "qz": "quat_z"}
FS = 50.0          # common time grid, Hz (the motion sensor's own update rate)
BLOCKS, PARTS = ["traj_flex", "traj_up", "traj_head", "stat_dyn"], 8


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


def preprocess(d):
    """All channels of one recording on a uniform 50 Hz grid.

      flex     (n,5) finger bend, relative to the flat hand at the start of THIS recording
      up       (n,3) the world 'up' direction seen in the sensor's axes (tilt; independent of heading)
      xw, zw   (n,3) sensor x axis (along the fingers) and z axis (back of hand) in a world frame
               that is turned so that the fingers point along +x at the start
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

    # ---- flex relative to this recording's own flat-hand start: fractional voltage drop
    nb = max(onset, 4)
    base = np.median(fv[:nb], axis=0)
    flex = (base[None] - fv) / base[None]
    return dict(t=t, flex=flex, up=up, xw=xw, zw=zw, gyr=gyr, acc=acc, accw=accw, onset=onset)


def _segment_means(x, k):
    """Mean of each of k equal time slices of x (n,c) -> (k,c)."""
    n = len(x)
    edges = np.linspace(0, n, k + 1)
    out = np.empty((k, x.shape[1]))
    for i in range(k):
        a = int(np.floor(edges[i])); b = max(int(np.ceil(edges[i + 1])), a + 1)
        out[i] = x[a:min(b, n)].mean(axis=0)
    return out


def feature_blocks(p, k):
    """The movement (from onset to the end of the file) is cut into k equal time slices,
    so a fast and a slow version of the same sign give similar numbers."""
    o = p["onset"]; sl = slice(o, None)
    n = len(p["t"]) - o
    B = {}
    flex, up, xw, zw, gyr, acc, accw = (p[c][sl] for c in ["flex", "up", "xw", "zw", "gyr", "acc", "accw"])

    # time-normalised trajectories
    B["traj_flex"] = _segment_means(flex, k).ravel()
    B["traj_up"] = _segment_means(up, k).ravel()
    B["traj_head"] = _segment_means(np.column_stack([xw[:, :2], zw[:, :2]]), k).ravel()

    # whole-movement summary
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
    return B


def clean(text, v_open, v_closed):
    """text: the recording's .csv. The calibration is not used. -> {name: array}"""
    d = pd.read_csv(io.StringIO(text), usecols=list(COLUMNS))[list(COLUMNS)].rename(columns=COLUMNS)
    d["t_ms"] -= d["t_ms"].iloc[0]
    B = feature_blocks(preprocess(d), PARTS)
    return {"x": np.concatenate([np.atleast_1d(B[b]).astype(float) for b in BLOCKS])}
