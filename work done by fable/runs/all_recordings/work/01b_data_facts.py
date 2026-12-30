"""Step 1b - what the recordings look like.  TRAINING recordings only.

Checks whether what Fable found in the first 183 recordings still holds, because the cleaning in common.py is built on it.
Writes out/data_facts.csv, one row per recording:
  nan, gap_ms             missing sensor values; longest time between two samples (8 ms is normal)
  still_s, move_s         length of the still start and of the movement, as common.py finds them
  start_acc               mean acceleration in the first 0.1 s (m/s2); above 1.0 the hand is already moving
  start_tilt_deg          angle between the back of the hand and straight up at the start; 0 = palm flat on the table
  dip_share               share of the still-start samples that lie 5 mV or more below the cleaned signal, mean of the 5 fingers
  rise_share              the same for samples 5 mV or more above it
  dip_mV                  median size of these dips
  dip_single              share of the dips that last one sample
  dip_together            share of the samples with a dip on any finger where at least 4 of the 5 fingers dip
  flat_<finger>           voltage of the flat hand at the start
  sgam                    calibration status the motion sensor reports at the first sample: system, gyroscope, accelerometer,
                          magnetometer, 0 to 3 each (read from the original file; not part of the model's data)
"""
import sys, os, warnings
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
from common import read_recording, preprocess, clean_flex, FLEX, FINGERS, ACC
import fable_data

warnings.filterwarnings("ignore")
DATA = sys.argv[1] if len(sys.argv) > 1 else "../send_to_Fable"
OUT = os.path.join(HERE, "out")
split = pd.read_csv(os.path.join(OUT, "split.csv"))
dev = split[split.split == "train"].reset_index(drop=True)
original = {f.stem[-15:]: f for f in fable_data.RECORDINGS.glob("*/*.csv")}            # only read

rows = []
for r in dev.itertuples():
    d = read_recording(os.path.join(DATA, r.file)); p = preprocess(d)
    t = d.t_ms.values / 1000; still = t < max(p["onset"], 4) / 50
    dip = (clean_flex(d[FLEX].values.astype(float)) - d[FLEX].values)[still]
    low = dip >= 0.005
    runs = [len(s) for j in range(5) for s in "".join("x" if v else " " for v in low[:, j]).split()]
    any_low = low.any(1)
    rows.append(dict(file=r.file, person=r.person, calibration_id=r.calibration_id, nan=int(d.isna().sum().sum()), gap_ms=int(np.diff(d.t_ms).max()),
                     still_s=p["onset"] / 50, move_s=(len(p["t"]) - p["onset"]) / 50,
                     start_acc=np.linalg.norm(d[ACC].values[:12], axis=1).mean(), start_tilt_deg=np.degrees(np.arccos(np.clip(p["up"][:5, 2].mean(), -1, 1))),
                     dip_share=low.mean(), rise_share=(dip <= -0.005).mean(), dip_mV=1000 * np.median(dip[low]) if low.any() else np.nan,
                     dip_single=np.mean([n == 1 for n in runs]) if runs else np.nan, dip_together=(low.sum(1) >= 4)[any_low].mean() if any_low.any() else np.nan,
                     **{"flat_" + f: v for f, v in zip(FINGERS, p["base"])},
                     sgam=str(pd.read_csv(original[r.file[-19:-4]], usecols=["sgam"], nrows=1).sgam[0]).zfill(4)))
R = pd.DataFrame(rows)
R.round(4).to_csv(os.path.join(OUT, "data_facts.csv"), index=False)

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 50)
q = [0, .05, .5, .95, 1]
num = R.select_dtypes("number").columns
print(len(R), "training recordings; quantiles over the recordings:")
print(R[num].quantile(q).T.round(3).to_string())
print("\nstart while the hand already moves (start_acc > 1.0):", int((R.start_acc > 1).sum()), "| no still start found (still_s = 0):", int((R.still_s == 0).sum()))
print("start more than 20 degrees from flat:", int((R.start_tilt_deg > 20).sum()))
print("\nmedian per person:"); print(R.groupby("person")[["still_s", "move_s", "start_tilt_deg", "dip_share"]].median().round(3).to_string())
s = R.groupby("calibration_id")[["flat_" + f for f in FINGERS]].median()
print("\nflat-hand voltage, lowest and highest session median:"); print(s.agg(["min", "max"]).round(2).to_string())
print("\nsgam at the start: %d recordings with 3 in all four digits (%.0f %%)" % ((R.sgam == "3333").sum(), 100 * (R.sgam == "3333").mean()))
print("digit below 3 in:", {n: int((R.sgam.str[i] != "3").sum()) for i, n in enumerate(["system", "gyroscope", "accelerometer", "magnetometer"])})
print(R[R.start_acc > 1][["file", "still_s", "move_s", "start_acc", "start_tilt_deg"]].round(2).to_string(index=False))
print(R.nlargest(6, "start_tilt_deg")[["file", "still_s", "start_acc", "start_tilt_deg"]].round(2).to_string(index=False))
