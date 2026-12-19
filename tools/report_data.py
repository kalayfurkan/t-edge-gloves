#!/usr/bin/env python3
"""
Builds the data files of the glove evaluation reports (data/report/*.json) from the recordings in data/diagnostics.

    python report_data.py

Each output is {"rows": [...], "meta": [...]}; meta carries this script's own text, so every number in the
report can be traced back to a recording and to the code that computed it.
Metrics are the ones noise_probe.py prints (same helpers, same windows).
"""

import csv
import json
import pathlib
import statistics as st

import glove_io as gio
import noise_probe as npb

REPO = pathlib.Path(__file__).resolve().parent.parent
DIAG = REPO / "data" / "diagnostics"
OUT = REPO / "data" / "report"
STRESS = DIAG / "noise_20261207_155941.csv"   # old glove, new fit, open hand flat on the table, 4 cycles
SHORT = DIAG / "noise_20261206_213703.csv"    # old glove, recording with the pinky short
MANUAL = DIAG / "20261209_143748" / "raw.csv"  # flex_diag button test: 15 open/fist cycles (old glove)
NEW_MANUAL = DIAG / "20261218_154407" / "raw.csv"  # same test on the new glove
NAMES = ["Başparmak", "İşaret", "Orta", "Yüzük", "Serçe"]
KEYS = ["thumb", "index", "middle", "ring", "pinky"]

# Hand measurements with a multimeter (ohm), open hand -> fist, typed in by the team, in the order taken.
OHM = [
    ("Mevcut eldiven", "Başparmak", [(232, 280), (227, 270), (235, 271), (240, 267)]),
    ("Mevcut eldiven", "Orta", [(332, 370), (350, 400), (366, 400), (378, 415)]),
    ("Diğer eldiven", "Orta", [(194, 253), (190, 258), (186, 261), (184, 253)]),
]


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def meta(*inputs):
    return [{"label": "report_data.py", "value": pathlib.Path(__file__).read_text(encoding="utf-8"),
             "type": "code", "lang": "python"}] + [{"label": "Girdi", "value": s} for s in inputs]


def finger_metrics(rows):
    chans = [gio.CHANNEL_NAMES[i] for i in gio.DEFAULT_MAP]
    order = list(dict.fromkeys(x["phase"] for x in rows if x["phase"] not in ("PRE", "POST")))
    segs, tails, fulls = {}, {}, {}
    for ph in order:
        r = [x for x in rows if x["phase"] == ph]
        t_end = int(r[-1]["t_ms"])
        segs[ph] = npb.cols_mv(npb.segment(rows, ph), chans)
        tails[ph] = npb.cols_mv([x for x in r if t_end - int(x["t_ms"]) <= npb.TAIL_S * 1000], chans)
        fulls[ph] = npb.cols_mv(r, chans)
    opens = [p for p in order if p == "REST" or p.startswith("OPEN")]
    fists = [p for p in order if p.startswith("FIST")]
    pairs = [([o for o in opens if order.index(o) < order.index(f)][-1], f) for f in fists]
    rest = npb.cols_mv(npb.segment(rows, "REST"), chans)
    data = [x for x in rows if x["phase"] not in ("PRE", "POST")]
    t = [int(x["t_ms"]) for x in data]
    fs = (len(t) - 1) / ((t[-1] - t[0]) / 1000.0)
    w = max(1, round(fs * 0.1))

    out = []
    for i, (name, key) in enumerate(zip(NAMES, KEYS)):
        rest_std = st.pstdev(rest[i])
        steps = [st.median(segs[f][i]) - st.median(segs[o][i]) for o, f in pairs]
        step = st.fmean(steps)
        open_lv = [st.median(segs[p][i]) for p in opens]
        fist_lv = [st.median(segs[p][i]) for p in fists]
        # rebound: share of the deepest step given back while the fist is still held
        rebounds, deeps = [], []
        for o, f in pairs:
            r = [x for x in rows if x["phase"] == f]
            t0 = int(r[0]["t_ms"])
            bins = {}
            for x in r:
                bins.setdefault((int(x["t_ms"]) - t0) // 100, []).append(int(x[chans[i]]) / 1000.0)
            b = [st.fmean(bins[k]) for k in sorted(bins)]
            ext = min(b) if step < 0 else max(b)
            deep = abs(ext - st.median(segs[o][i]))
            rebounds.append(abs(st.fmean(b[-10:]) - ext) / deep * 100)
            deeps.append(deep)
        o_all = sum((npb.moving_avg(tails[p][i], w) for p in opens if p != "REST"), [])
        f_all = sum((npb.moving_avg(tails[p][i], w) for p in fists), [])
        gap = (min(o_all) - max(f_all)) if step < 0 else (min(f_all) - max(o_all))
        margin = round(gap / abs(step) * 100, 0) + 0.0   # + 0.0 turns -0.0 into 0.0
        # holds where the value jumped past the open level the WRONG way (bending only lowers it): a short
        sgn = -1 if step < 0 else 1
        thr = max(0.5 * abs(step), 50.0, 5 * rest_std)
        lim = (max(open_lv) if sgn < 0 else min(open_lv)) - sgn * thr
        spikes = sum(1 for p in order if p != "REST"
                     and any((v - lim) * -sgn > 0 for v in npb.moving_avg(fulls[p][i], w)))
        if margin >= 50:
            verdict = "Güvenilir"
        elif margin >= 0:
            verdict = "Sınırda"
        else:
            verdict = "Ayırt edemiyor"
        out.append({
            "finger": name, "key": key, "input": chans[i],
            "rest_std_mv": round(rest_std, 1),
            "step_mv": round(step, 0), "step_min_mv": round(min(steps, key=abs), 0),
            "step_max_mv": round(max(steps, key=abs), 0),
            "deep_step_mv": round(-st.fmean(deeps) if step < 0 else st.fmean(deeps), 0),
            "open_spread_mv": round(npb.pp(open_lv), 0), "fist_spread_mv": round(npb.pp(fist_lv), 0),
            "rebound_pct": round(st.fmean(rebounds), 0),
            "margin_pct": margin,
            "spikes": spikes,
            "verdict": verdict,
        })
    return out


def trace(rows, keep=None, bin_ms=100):
    """100 ms means of every finger (mV), t in seconds from the first kept frame."""
    chans = [gio.CHANNEL_NAMES[i] for i in gio.DEFAULT_MAP]
    data = [x for x in rows if (x["phase"] in keep if keep else x["phase"] not in ("PRE", "POST"))]
    t0 = int(data[0]["t_ms"])
    bins = {}
    for x in data:
        bins.setdefault((int(x["t_ms"]) - t0) // bin_ms, []).append(x)
    out = []
    for k in sorted(bins):
        b = bins[k]
        row = {"t": round(k * bin_ms / 1000, 3), "phase": b[0]["phase"]}
        for key, c in zip(KEYS, chans):
            row[key] = round(st.fmean(int(x[c]) for x in b) / 1000, 1)
        out.append(row)
    return out


def manual_files(path):
    """Rows for one flex_diag button test: per-cycle levels, per-finger summary, and the whole test as a timeline."""
    import flex_diag as fdg
    raw = fdg.load_raw(path)
    man = fdg.analyze_manual(raw, list(gio.DEFAULT_MAP))
    verdict_tr = {"RELIABLE": "Güvenilir", "BORDERLINE": "Sınırda", "OVERLAP": "Ayırt edemiyor"}
    cyc, summ = [], []
    for name, key, F in zip(NAMES, KEYS, man["fingers"]):
        for k, (o, f) in enumerate(zip(F["open_levels"], F["fist_levels"]), start=1):
            if o is not None and f is not None:
                cyc.append({"finger": name, "key": key, "cycle": k, "open_mv": o, "fist_mv": f,
                            "step_mv": round(f - o, 1)})
        steps = F["steps"]
        summ.append({"finger": name, "key": key, "step_mv": F["step_mv"], "step_min_mv": max(steps),
                     "step_max_mv": min(steps), "open_spread_mv": F["open_spread_mv"],
                     "fist_spread_mv": F["fist_spread_mv"], "margin_pct": F["margin_pct"],
                     "wrong_way": F["wrong_way_holds"], "cycles": len(steps),
                     "weak_cycles": sum(1 for s in steps if abs(s) < 30),
                     "open_max_mv": max(v for v in F["open_levels"] if v is not None),
                     "verdict": verdict_tr.get(F["verdict"].split(" +")[0], F["verdict"])})
    # the whole test as one timeline: holds placed back to back, 100 ms means
    holds = {}
    for r in raw:
        if r["test"] == "manual":
            holds.setdefault((r["cycle"], 0 if r["phase"] == "open" else 1), []).append(r)
    tl, t_off = [], 0.0
    for (k, pi), h in sorted(holds.items()):
        bins = {}
        for r in h:
            bins.setdefault(int(r["step_t"] * 10), []).append(r)
        for b in sorted(bins):
            row = {"t": round(t_off + b / 10, 1), "phase": "open" if pi == 0 else "fist", "cycle": k}
            for key, c in zip(KEYS, gio.DEFAULT_MAP):
                vals = [r["mv"][c] for r in bins[b] if r["mv"][c] is not None]
                row[key] = round(st.fmean(vals), 1) if vals else None
            tl.append(row)
        t_off += round(max(r["step_t"] for r in h), 1) + 0.1
    return {"trace": tl, "cycles": cyc, "fingers": summ}


def main():
    OUT.mkdir(exist_ok=True)
    rows = load(STRESS)
    short = load(SHORT)
    rel = lambda p: str(p.relative_to(REPO)).replace("\\", "/")
    files = {
        "fingers.json": (finger_metrics(rows), [rel(STRESS)]),
        "trace.json": (trace(rows), [rel(STRESS)]),
        "pinky_short.json": (trace(short, keep={"FIST3", "OPEN3", "FIST4", "OPEN4"}, bin_ms=8), [rel(SHORT)]),
        "ohm.json": ([{"glove": g, "finger": f, "rep": n + 1, "open_ohm": a, "closed_ohm": b,
                       "diff_ohm": b - a, "change_pct": round((b - a) / a * 100, 0)}
                      for g, f, reps in OHM for n, (a, b) in enumerate(reps)],
                     ["Multimetre ölçümleri (elle, açık el → yumruk)"]),
    }
    # flex_diag button tests: same analysis flex_diag prints (analyze_manual)
    for prefix, path in (("manual", MANUAL), ("new_manual", NEW_MANUAL)):
        for kind, r in manual_files(path).items():
            files[f"{prefix}_{kind}.json"] = (r, [rel(path)])
    for name, (r, inputs) in files.items():
        (OUT / name).write_text(json.dumps({"rows": r, "meta": meta(*inputs)}, ensure_ascii=False), encoding="utf-8")
        print(f"{name}: {len(r)} satır")
    for r in files["fingers.json"][0]:
        print(r)


if __name__ == "__main__":
    main()
