#!/usr/bin/env python3
"""
Flex sensor diagnostic — guided tests that show whether each flex sensor works.

Works over USB with the GloveStream firmware. Usage:
    python flex_diag.py --port COM6
    python flex_diag.py --map B0,A1,A0,A2,A3      # finger -> ADC input, thumb..pinky
    python flex_diag.py --analyze ../data/diagnostics/20261218_154407/raw.csv   # re-run analysis only

Self-paced: every step waits until you are in position and press SPACE (or NEXT),
then records for a few seconds and beeps.

Tests (each can be run alone, or all in a row):
  NOISE   hand flat & still          -> electrical noise per input
  SWEEP   bend one finger at a time  -> mapping check, bend direction, crosstalk, jumps
  CYCLES  8x open / fist             -> span and repeatability
  HOLD    hold fist 10 s, open 10 s  -> creep (slow relaxation) and hysteresis
  WIGGLE  hand still, wiggle cables  -> intermittent connections
  OPEN/FIST BY BUTTON  open -> press, 3 s recorded; fist -> press, 3 s recorded; ... Stop to finish
                               -> per-cycle levels, open drift, margin, wrong-way jumps
  5 FISTS (FREE)       press once, hand open 2 s, then open/close the fist 5x at your own pace;
                       the cycles are found automatically and the test ends by itself -> same report

Output: <repo>/data/diagnostics/<timestamp>/raw.csv, report.txt, report.json.
The report compares the open-hand level with the previous run, so running it
again after taking the glove off and on shows session-to-session shift.
"""

import argparse
import csv
import datetime
import json
import pathlib
import statistics as st
import threading
import time
import tkinter as tk
from tkinter import ttk

import glove_io as gio

NAMES = gio.FINGER_NAMES
SHORT = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

# ---------------------------------------------------------------------------
# Test scripts: (test, phase, cycle, get-ready text, recording text, seconds)
# Self-paced: each step shows the get-ready text and waits for SPACE / NEXT.
# Recording starts only after the press, so the hand is already in position.
# ---------------------------------------------------------------------------
def steps_noise():
    return [("noise", "still", 0, "Put your gloved hand FLAT on the table and relax it.",
             "Keep the hand completely STILL...", 5)]


def steps_sweep():
    out = []
    for f in range(5):
        name = SHORT[f].upper()
        what = "fold ONLY your THUMB across the palm" if f == 0 else f"bend ONLY your {name} finger"
        out.append(("sweep", "rest", f, f"Hand flat and relaxed.\nNext finger: {name}.", "Stay still...", 2))
        out.append(("sweep", "bend", f, f"Get ready to move only your {name}.",
                    f"Slowly {what} and straighten it again.\nDo it 3 times. Other fingers stay flat.", 8))
    return out


def steps_cycles(n=6):
    out = []
    for k in range(n):
        out.append(("cycles", "open", k, f"OPEN your hand flat, fingers straight.\n(cycle {k + 1}/{n})",
                    "HOLD it open, still...", 2))
        out.append(("cycles", "fist", k, f"Make a tight FIST, thumb tucked.\n(cycle {k + 1}/{n})",
                    "HOLD the fist, still...", 2))
    return out


def steps_hold():
    return [
        ("hold", "open", 0, "OPEN your hand flat.", "Hold it open, still...", 3),
        ("hold", "fist", 0, "Make a tight FIST.", "HOLD the fist perfectly still for 10 seconds...", 10),
        ("hold", "open2", 0, "OPEN your hand flat.", "HOLD it open perfectly still for 10 seconds...", 10),
    ]


def steps_wiggle():
    return [("wiggle", "still", 0,
             "Gloved hand FLAT and STILL on the table.\nAfter pressing SPACE, use your other hand.",
             "Wiggle the wires, plugs and board with your other hand.\nKeep the gloved hand still.", 10)]


THUMB_OPEN = "Thumb STRAIGHT, pressed against the side of your index finger.\nOther fingers open."


def steps_thumb(n=4):
    """Thumb-only test. Uses the normal test names so the normal analysis applies:
    cycles = thumb folded across the palm (other fingers open), fistcyc = full fist."""
    out = [("noise", "still", 0, "Hand flat and relaxed.\n" + THUMB_OPEN, "Keep the hand completely STILL...", 5),
           ("sweep", "rest", 0, "Hand flat.\n" + THUMB_OPEN, "Stay still...", 2),
           ("sweep", "bend", 0, "Get ready to move only your THUMB.",
            "Slowly fold your THUMB across the palm and back.\nDo it 3 times. Other fingers stay flat.", 8)]
    for k in range(n):
        out.append(("cycles", "open", k, f"{THUMB_OPEN}\n(thumb fold {k + 1}/{n})", "HOLD, still...", 2))
        out.append(("cycles", "fist", k, f"Fold your THUMB across the palm.\nOther fingers stay open. "
                                         f"(thumb fold {k + 1}/{n})", "HOLD, still...", 2))
    for k in range(n):
        out.append(("fistcyc", "open", k, f"{THUMB_OPEN}\n(fist {k + 1}/{n})", "HOLD, still...", 2))
        out.append(("fistcyc", "fist", k, f"Make a FIST, thumb folded over the front of your fingers.\n"
                                          f"(fist {k + 1}/{n})", "HOLD the fist, still...", 2))
    out += [("hold", "open", 0, THUMB_OPEN, "Hold still...", 3),
            ("hold", "fist", 0, "Fold your THUMB across the palm.", "HOLD it perfectly still for 10 seconds...", 10),
            ("hold", "open2", 0, THUMB_OPEN, "HOLD perfectly still for 10 seconds...", 10),
            ("wiggle", "still", 0, "Hand FLAT and STILL on the table.\nAfter pressing SPACE, use your other hand.",
             "Wiggle the THUMB's wire and its plug with your other hand.\nKeep the gloved hand still.", 10)]
    return out


TESTS = {"noise": steps_noise, "sweep": steps_sweep, "cycles": steps_cycles,
         "hold": steps_hold, "wiggle": steps_wiggle, "thumb": steps_thumb}
ALL_ORDER = ["noise", "sweep", "cycles", "hold", "wiggle"]


# ---------------------------------------------------------------------------
# Analysis (pure functions over recorded rows)
# row = dict(test, phase, cycle, step_t, mv=[8 floats or None], seq, flags)
# ---------------------------------------------------------------------------
def _sel(rows, ch, test, phase=None, cycle=None, first=None, last=None):
    rs = [r for r in rows if r["test"] == test and (phase is None or r["phase"] == phase)
          and (cycle is None or r["cycle"] == cycle) and r["mv"][ch] is not None]
    if not rs:
        return []
    if last is not None:
        tmax = max(r["step_t"] for r in rs)
        rs = [r for r in rs if r["step_t"] >= tmax - last]
    if first is not None:
        rs = [r for r in rs if first[0] <= r["step_t"] < first[1]]
    return [r["mv"][ch] for r in rs]


def _pct(vals, q):
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def _signed_extreme(dev):
    lo, hi = _pct(dev, 0.02), _pct(dev, 0.98)
    return hi if abs(hi) >= abs(lo) else lo


def _solo_jumps(rows, fmap, lsb_mv, tests):
    """Frame-to-frame jumps on ONE finger while the other fingers stay quiet.
    A whole-hand movement moves every finger at once and is not counted;
    a loose contact or a sensor snapping in its pocket shows up on one finger alone."""
    rs = [r for r in rows if r["test"] in tests and all(r["mv"][c] is not None for c in fmap)]
    out = [[] for _ in range(5)]
    if len(rs) < 10:
        return None
    D = [[b["mv"][c] - a["mv"][c] for a, b in zip(rs, rs[1:])] for c in fmap]
    typ = [max(st.median([abs(x) for x in D[i]]), lsb_mv[fmap[i]]) for i in range(5)]
    for k in range(len(rs) - 1):
        for i in range(5):
            if abs(D[i][k]) > max(15.0, 8 * typ[i]) and \
                    all(abs(D[j][k]) < max(8.0, 4 * typ[j]) for j in range(5) if j != i):
                out[i].append(D[i][k])
    return out


def analyze(rows, fmap, lsb_mv, prev=None):
    res = {"map": [gio.CHANNEL_NAMES[c] for c in fmap], "lsb_mv": lsb_mv,
           "noise": {}, "fingers": [], "crosstalk": None}
    tests_run = {r["test"] for r in rows}

    # --- NOISE ---------------------------------------------------------------
    # Electrical noise is estimated from frame-to-frame differences, so a slow drift or one
    # hand movement does not count as noise (p-p still includes them, as "stability").
    if "noise" in tests_run:
        for ch in range(8):
            v = _sel(rows, ch, "noise", "still", first=(1.0, 99))
            if len(v) > 10:
                d = sorted(abs(b - a) for a, b in zip(v, v[1:]))
                d = d[: max(1, int(len(d) * 0.98))]                    # drop the few biggest steps
                sd = (sum(d) / len(d)) * (3.14159 ** 0.5) / 2          # mean|diff| = 2*sd/sqrt(pi)
                res["noise"][gio.CHANNEL_NAMES[ch]] = {
                    "mean_mv": round(st.mean(v), 1), "pp_mv": round(max(v) - min(v), 2),
                    "sd_mv": round(sd, 3), "pp_steps": round((max(v) - min(v)) / lsb_mv[ch], 1)}

    solo = _solo_jumps(rows, fmap, lsb_mv, ("noise", "wiggle"))

    # --- per finger ------------------------------------------------------------
    sweep_dev = [[None] * 8 for _ in range(5)]   # signed swing of every input while finger f bends
    for f in range(5):
        c = fmap[f]
        lsb = lsb_mv[c]
        F = {"name": NAMES[f], "input": gio.CHANNEL_NAMES[c], "chip_step_mv": lsb, "issues": []}

        # SWEEP
        if "sweep" in tests_run:
            for ch in range(8):
                base = _sel(rows, ch, "sweep", "rest", f, last=1.5)
                bend = _sel(rows, ch, "sweep", "bend", f)
                if base and bend:
                    b0 = st.median(base)
                    sweep_dev[f][ch] = _signed_extreme([x - b0 for x in bend])
            own = sweep_dev[f][c]
            if own is not None:
                F["sweep_swing_mv"] = round(own, 1)

        # CYCLES
        if "cycles" in tests_run:
            opens, fists, wob = [], [], []
            for k in range(20):
                o = _sel(rows, c, "cycles", "open", k, last=1.2)
                x = _sel(rows, c, "cycles", "fist", k, last=1.2)
                if o and x:
                    opens.append(st.median(o))
                    fists.append(st.median(x))
                    wob += [st.pstdev(_sel(rows, c, "cycles", ph, k, last=1.0)) for ph in ("open", "fist")]
            if len(opens) >= 3:
                spans = [o - x for o, x in zip(opens, fists)]
                span = st.mean(spans)
                ref = span if abs(span) > 1e-6 else 1e-6   # signed: % values are "toward bent" positive
                same_sign = sum(1 for s in spans if (s > 0) == (span > 0) and abs(s) > 2 * lsb)
                F.update({
                    "cycles": len(spans),
                    "open_mv": round(st.median(opens), 1),
                    "fist_mv": round(st.median(fists), 1),
                    "span_mv": round(span, 1),
                    "span_sd_mv": round(st.pstdev(spans), 1),
                    "steps_per_span": round(abs(span) / lsb, 1),
                    "open_sd_pct": round(100 * st.pstdev(opens) / abs(ref), 1),
                    "fist_sd_pct": round(100 * st.pstdev(fists) / abs(ref), 1),
                    "open_drift_pct": round(100 * (opens[0] - opens[-1]) / ref, 1),
                    "direction_consistent": f"{same_sign}/{len(spans)}",
                    "held_wobble_mv": round(st.median(wob), 1),
                    "held_wobble_pct": round(100 * st.median(wob) / abs(ref), 1),
                })
                if abs(span) >= 15:
                    wp = F["held_wobble_pct"]
                    if wp > 10:
                        F["issues"].append(("BAD" if wp > 20 else "WEAK",
                                            f"reading wobbles (sd {F['held_wobble_mv']:.0f} mV = {wp:.0f}% of span) "
                                            "while the hand is HELD open/fist: poor contact or the glove shifting"))
                if same_sign < len(spans):
                    F["issues"].append(("BAD", f"bend direction NOT consistent: only {same_sign}/{len(spans)} "
                                               "cycles moved the same way by more than 2 ADC steps"))
                worst = max(F["open_sd_pct"], F["fist_sd_pct"])
                if abs(span) >= 15:
                    if worst > 15:
                        F["issues"].append(("BAD", f"poor repeatability: open/fist level varies {worst:.0f}% of span"))
                    elif worst > 7:
                        F["issues"].append(("WEAK", f"so-so repeatability: open/fist level varies {worst:.0f}% of span"))
                    if abs(F["open_drift_pct"]) > 15:
                        F["issues"].append(("WEAK", f"open level drifted {F['open_drift_pct']:+.0f}% of span over the cycles"))

        # HOLD
        if "hold" in tests_run:
            span_ref = F.get("span_mv")
            o0 = _sel(rows, c, "hold", "open", 0, last=1.5)
            fs = _sel(rows, c, "hold", "fist", 0, first=(0.5, 1.5))     # hand is already in position
            fe = _sel(rows, c, "hold", "fist", 0, last=1.0)
            os_ = _sel(rows, c, "hold", "open2", 0, first=(0.5, 1.5))
            oe = _sel(rows, c, "hold", "open2", 0, last=1.0)
            if o0 and fs and fe and oe and os_:
                if span_ref is None:
                    span_ref = st.median(o0) - st.median(fs)
                ref = span_ref if abs(span_ref) > 1e-6 else 1e-6
                # bend fraction b(v) = (open - v) / span: 0 = open, 1 = fist
                creep = 100 * (st.median(fe) - st.median(fs)) / ref          # + = fist relaxes toward open
                creep_open = 100 * (st.median(os_) - st.median(oe)) / ref    # + = open keeps settling flatter
                hyst = 100 * (st.median(o0) - st.median(oe)) / ref           # + = not fully back to open
                F.update({"fist_creep_pct": round(creep, 1), "open_creep_pct": round(creep_open, 1),
                          "hysteresis_pct": round(hyst, 1)})
                if abs(span_ref) >= 15:
                    if abs(creep) > 20:
                        F["issues"].append(("BAD", f"fist reading creeps {abs(creep):.0f}% of span during a 10 s hold"))
                    elif abs(creep) > 10:
                        F["issues"].append(("WEAK", f"fist reading creeps {abs(creep):.0f}% of span during a 10 s hold"))
                    if abs(hyst) > 15:
                        F["issues"].append(("WEAK", f"after the fist, open level is off by {hyst:+.0f}% of span (hysteresis)"))

        # SOLO JUMPS (noise + wiggle tests: hand should be still)
        if solo is not None:
            j = solo[f]
            F["solo_jumps"] = len(j)
            F["solo_jump_max_mv"] = round(max((abs(x) for x in j), default=0), 1)
            if j and (len(j) >= 5 or F["solo_jump_max_mv"] > 40):
                F["issues"].append(("BAD", f"{len(j)} sudden jumps on this finger alone (up to "
                                           f"{F['solo_jump_max_mv']:.0f} mV) while the hand was still: "
                                           "loose wire connection"))
            elif len(j) >= 2:
                F["issues"].append(("WEAK", f"{len(j)} small jumps on this finger alone (up to "
                                            f"{F['solo_jump_max_mv']:.0f} mV) while the hand was still"))

        # NOISE verdict (electrical, frame-to-frame)
        n = res["noise"].get(gio.CHANNEL_NAMES[c])
        if n and n["sd_mv"] > 3:
            F["issues"].append(("WEAK", f"electrically noisy: {n['sd_mv']:.1f} mV sd frame-to-frame"))

        # SWING verdict (cycles preferred, sweep fallback)
        swing = F.get("span_mv", F.get("sweep_swing_mv"))
        if swing is not None:
            if abs(swing) < 30:
                F["issues"].insert(0, ("BAD", f"barely responds: only {abs(swing):.0f} mV between open and bent"))
            elif abs(swing) < 80:
                F["issues"].insert(0, ("WEAK", f"small swing: {abs(swing):.0f} mV between open and bent"))
            if abs(swing) / lsb < 25 and abs(swing) >= 30:
                F["issues"].append(("WEAK", f"only {abs(swing) / lsb:.0f} ADC steps over the full bend "
                                            "(ADC resolution is limiting)"))

        # PER-TRY LEVELS: did each open->bent try clearly move the usual way?
        # Direction = the one most tries agree on (not the slow bend: straightening a finger
        # past its rest pose can overshoot more than the bend itself).
        # "Worked" = moved that way by at least 40% of a typical good try (and > 4 ADC steps).
        F["tries"] = {}
        for test in ("cycles", "fistcyc"):
            lv = []
            for k in range(20):
                o = _sel(rows, c, test, "open", k, last=1.2)
                x = _sel(rows, c, test, "fist", k, last=1.2)
                if o and x:
                    lv.append([round(st.median(o), 1), round(st.median(x), 1), False])
            if lv:
                F["tries"][test] = lv
        diffs = [t[0] - t[1] for lv in F["tries"].values() for t in lv]
        if diffs:
            exp = 1 if st.median(diffs) >= 0 else -1
            good = sorted(d * exp for d in diffs)
            need = max(0.4 * _pct(good, 0.75), 4 * lsb)
            F["try_threshold_mv"] = round(need, 1)
            for lv in F["tries"].values():
                for t in lv:
                    t[2] = (t[0] - t[1]) * exp >= need
        fc = F["tries"].get("fistcyc")
        if fc:
            ok = sum(1 for t in fc if t[2])
            if ok < len(fc):
                F["issues"].append(("BAD" if ok <= len(fc) // 2 else "WEAK",
                                    f"in a full FIST the reading moved the right way in only {ok}/{len(fc)} tries"))
        res["fingers"].append(F)

    # Direction vs. the other fingers (no assumption about which way is "right")
    signs = []
    for F in res["fingers"]:
        s = F.get("span_mv", F.get("sweep_swing_mv"))
        if s is not None and abs(s) >= 30:
            signs.append(1 if s > 0 else -1)
    if signs:
        majority = 1 if sum(signs) >= 0 else -1
        for F in res["fingers"]:
            F["direction"] = None
            s = F.get("span_mv", F.get("sweep_swing_mv"))
            if s is None or abs(s) < 3:
                continue
            F["direction"] = "down" if s > 0 else "up"
            if (1 if s > 0 else -1) != majority:
                F["issues"].append(("BAD", f"voltage goes {F['direction'].upper()} when bending, opposite to "
                                           "the other fingers: sensor mounted flipped, damaged, or wired differently"))

    if "sweep" in tests_run:
        # Each finger input's response as % of THAT input's own full swing, so a big-swing
        # sensor (e.g. pinky) does not drown out a small one. Diagonal should be ~100%.
        full = []
        for g, F in enumerate(res["fingers"]):
            s = F.get("span_mv", F.get("sweep_swing_mv"))
            full.append(abs(s) if s is not None and abs(s) >= 5 else None)
        tab = []
        for f in range(5):
            row = []
            for g in range(5):
                d = sweep_dev[f][fmap[g]]
                row.append(None if (d is None or full[g] is None) else round(100 * abs(d) / full[g]))
            tab.append(row)
            F = res["fingers"][f]
            own = row[f]
            if own is None:
                continue
            # Fingers move together naturally, so only flag a clearly weak own response.
            for g in range(5):
                if g != f and row[g] is not None and own < 50 and row[g] > 100 and row[g] > 2 * own:
                    F["issues"].append(("WEAK", f"bending {SHORT[f]} moved the {SHORT[g]} input ({row[g]}% of its range) "
                                                f"far more than its own ({own}%): check mapping/wiring"))
            for ch in range(8):
                d = sweep_dev[f][ch]
                if ch not in fmap and d is not None and abs(d) > 20:
                    F["issues"].append(("BAD", f"bending {SHORT[f]} moved UNUSED input {gio.CHANNEL_NAMES[ch]} "
                                               f"by {d:+.0f} mV: sensor may be wired to that input"))
        res["crosstalk"] = tab
        res["sweep_all_inputs_mv"] = [[None if d is None else round(d, 1) for d in sweep_dev[f]] for f in range(5)]

    # Session-to-session comparison
    if prev:
        cmp_ = []
        for f, F in enumerate(res["fingers"]):
            pf = prev["fingers"][f] if f < len(prev.get("fingers", [])) else {}
            if "open_mv" in F and "open_mv" in pf and pf.get("input") == F["input"]:
                d = F["open_mv"] - pf["open_mv"]
                ref = abs(F.get("span_mv") or 1)
                cmp_.append({"finger": F["name"], "prev_open_mv": pf["open_mv"], "open_mv": F["open_mv"],
                             "delta_mv": round(d, 1), "delta_pct_span": round(100 * d / ref)})
                if abs(d) > 0.3 * ref and ref >= 15:
                    F["issues"].append(("WEAK", f"open level moved {d:+.0f} mV ({100 * d / ref:+.0f}% of span) "
                                                "since the previous run: connection or sensor changed"))
        res["vs_previous"] = {"run": prev.get("run"), "fingers": cmp_}

    for F in res["fingers"]:
        sev = [s for s, _ in F["issues"]]
        measured = any(k in F for k in ("span_mv", "sweep_swing_mv", "solo_jumps", "fist_creep_pct"))
        F["verdict"] = "BAD" if "BAD" in sev else ("WEAK" if "WEAK" in sev else ("OK" if measured else "n/a"))
    return res


def format_report(res, meta):
    focus = meta.get("focus")
    fingers = [F for i, F in enumerate(res["fingers"]) if not focus or i in focus]
    L = []
    L.append(f"FLEX DIAGNOSTIC REPORT   {meta.get('run', '')}"
             + (f"   ({', '.join(SHORT[i].upper() for i in focus)} ONLY)" if focus else ""))
    L.append(f"ADCs: {meta.get('chips', '?')}   frames={meta.get('frames')}  dropped={meta.get('dropped')}"
             f"  tests={','.join(meta.get('tests', []))}")
    L.append("Map:  " + "  ".join(f"{SHORT[f]}={res['map'][f]}" for f in range(5)))
    L.append("=" * 100)
    L.append(f"{'Finger':10} {'Verdict':7} {'Input':5} {'Swing':>8} {'Dir':>5} {'Steps':>6} {'OpenSD':>7} "
             f"{'FistSD':>7} {'Wobble':>7} {'Creep':>6} {'Hyst':>6} {'Jumps':>6}")

    def fmt(v, unit=""):
        return "-" if v is None else f"{v:.0f}{unit}"
    for F in fingers:
        swing = F.get("span_mv", F.get("sweep_swing_mv"))
        L.append(f"{F['name']:10} {F['verdict']:7} {F['input']:5} {fmt(abs(swing) if swing is not None else None, 'mV'):>8} "
                 f"{(F.get('direction') or '-'):>5} {fmt(F.get('steps_per_span')):>6} "
                 f"{fmt(F.get('open_sd_pct'), '%'):>7} {fmt(F.get('fist_sd_pct'), '%'):>7} "
                 f"{fmt(F.get('held_wobble_pct'), '%'):>7} "
                 f"{fmt(F.get('fist_creep_pct'), '%'):>6} {fmt(F.get('hysteresis_pct'), '%'):>6} "
                 f"{fmt(F.get('solo_jumps')):>6}")
    L.append("  Swing = open minus bent (cycles median; sweep if no cycles). Steps = swing in ADC steps.")
    L.append("  OpenSD/FistSD = cycle-to-cycle spread of the open/fist level, % of swing.")
    L.append("  Wobble = how much the reading moves while a position is HELD, % of swing.")
    L.append("  Creep = bend lost during the fist hold, from 3 s in to the end (+ = relaxes toward open).")
    L.append("  Hyst = how far from open it stays after the fist (+ = still 'bent').")
    L.append("  Jumps = sudden jumps on that finger alone while the hand was still (noise + wiggle tests).")
    L.append("")
    L.append("ISSUES")
    any_issue = False
    for F in fingers:
        for sev, txt in F["issues"]:
            any_issue = True
            L.append(f"  [{sev:4}] {F['name']}: {txt}")
    if not any_issue:
        L.append("  none")

    if focus:
        names = {"cycles": "Thumb fold across palm" if focus == [0] else "Open / bend",
                 "fistcyc": "Full fist"}
        for F in fingers:
            for test, lv in F.get("tries", {}).items():
                ok = sum(1 for t in lv if t[2])
                L.append("")
                L.append(f"{F['name']} - {names.get(test, test)}: worked {ok}/{len(lv)} tries   (mV; "
                         f"'worked' = moved at least {F.get('try_threshold_mv', 0):.0f} mV the usual way)")
                L.append("  try    " + "".join(f"{k + 1:>7}" for k in range(len(lv))))
                L.append("  open   " + "".join(f"{t[0]:7.0f}" for t in lv))
                L.append("  bent   " + "".join(f"{t[1]:7.0f}" for t in lv))
                L.append("  diff   " + "".join(f"{t[0] - t[1]:+7.0f}" for t in lv))
                L.append("  worked " + "".join(f"{('yes' if t[2] else 'NO'):>7}" for t in lv))

    if res.get("noise"):
        L.append("")
        L.append("NOISE, hand still (all 8 inputs; unused inputs float). sd = frame-to-frame electrical noise;")
        L.append("p-p also includes any drift or hand movement during the 5 s:")
        for ch, n in res["noise"].items():
            L.append(f"  {ch}: mean {n['mean_mv']:7.1f} mV   sd {n['sd_mv']:5.2f} mV   p-p {n['pp_mv']:6.1f} mV ({n['pp_steps']:.0f} steps)")

    if res.get("crosstalk"):
        L.append("")
        L.append("SWEEP: how much each finger input moved, as % of that input's full open->fist swing (rows = finger bent)")
        L.append("           " + "".join(f"{s:>8}" for s in SHORT))
        for f, row in enumerate(res["crosstalk"]):
            if focus and f not in focus:
                continue
            L.append(f"  {SHORT[f]:8} " + "".join(f"{('-' if v is None else str(v) + '%'):>8}" for v in row))
        L.append("  (Diagonal should be near 100%. Some movement on neighbours is normal: fingers move together.)")
        L.append("  Raw swing on every input while each finger bent (mV):")
        L.append("           " + "".join(f"{c:>8}" for c in gio.CHANNEL_NAMES))
        for f, row in enumerate(res["sweep_all_inputs_mv"]):
            if focus and f not in focus:
                continue
            L.append(f"  {SHORT[f]:8} " + "".join(f"{('-' if v is None else f'{v:+.0f}'):>8}" for v in row))

    vp = res.get("vs_previous")
    if vp and vp["fingers"] and not focus:
        L.append("")
        L.append(f"OPEN LEVEL vs PREVIOUS RUN ({vp['run']}):")
        for c in vp["fingers"]:
            L.append(f"  {c['finger']:10} {c['prev_open_mv']:7.1f} -> {c['open_mv']:7.1f} mV  "
                     f"({c['delta_mv']:+.1f} mV, {c['delta_pct_span']:+d}% of span)")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Manual open / fist test, paced by the user.
# The screen asks for a pose (open / fist), you take it and press the button (or Space),
# it records MANUAL_HOLD_S seconds, then asks for the other pose. Repeats until Stop.
# ---------------------------------------------------------------------------
# The screen asks for a pose, you take it and press, then it records MANUAL_HOLD_S seconds.
MANUAL_HOLD_S = 3.0    # recorded per pose after the press
MANUAL_SKIP_S = 1.5    # dropped at the start of each hold (sensor still settling after the move)
MANUAL_TAIL_S = 0.0    # nothing moves at the end: the hold ends by itself


def _ma(vals, w):
    """Moving average over w samples."""
    if w <= 1 or len(vals) < w:
        return list(vals)
    s = sum(vals[:w])
    out = [s / w]
    for i in range(w, len(vals)):
        s += vals[i] - vals[i - w]
        out.append(s / w)
    return out


def analyze_manual(rows, fmap):
    rs = [r for r in rows if r["test"] == "manual"]
    holds = {}
    for r in rs:
        holds.setdefault((r["phase"], r["cycle"]), []).append(r)
    if not holds:
        return None
    t = sorted(r["host_t"] for r in rs)
    fs = (len(t) - 1) / (t[-1] - t[0]) if t[-1] > t[0] else 125.0
    w = max(1, round(fs * 0.1))                       # 100 ms averages
    ks = sorted({k for _, k in holds})

    def hold_vals(ph, k, ch, settled=True):
        h = holds.get((ph, k), [])
        v = [r["mv"][ch] for r in h if r["mv"][ch] is not None]
        if not settled or not h:
            return v
        end = max(r["step_t"] for r in h)
        s = [r["mv"][ch] for r in h if MANUAL_SKIP_S <= r["step_t"] <= end - MANUAL_TAIL_S and r["mv"][ch] is not None]
        if len(s) >= 5:
            return s
        # short hold (under ~2.5 s): use its middle third
        return [r["mv"][ch] for r in h if end / 3 <= r["step_t"] <= 2 * end / 3 and r["mv"][ch] is not None] or v

    out = {"cycles": sum(1 for k in ks if ("fist", k) in holds),
           "hold_s": {f"{p}{k}": round(max(r["step_t"] for r in h), 2) for (p, k), h in sorted(holds.items())},
           "fingers": []}
    for i in range(5):
        ch = fmap[i]
        o = {k: hold_vals("open", k, ch) for k in ks}
        f = {k: hold_vals("fist", k, ch) for k in ks}
        o_med = {k: st.median(v) for k, v in o.items() if v}
        f_med = {k: st.median(v) for k, v in f.items() if v}
        steps = [f_med[k] - o_med[k] for k in ks if k in o_med and k in f_med]
        F = {"name": NAMES[i], "input": gio.CHANNEL_NAMES[ch],
             "open_levels": [round(o_med[k], 1) if k in o_med else None for k in ks],
             "fist_levels": [round(f_med[k], 1) if k in f_med else None for k in ks],
             "steps": [round(s, 1) for s in steps]}
        if steps and any(steps):
            step = st.fmean(steps)
            ol = [o_med[k] for k in ks if k in o_med]
            fl = [f_med[k] for k in ks if k in f_med]
            o_all = sum((_ma(v, w) for v in o.values() if v), [])
            f_all = sum((_ma(v, w) for v in f.values() if v), [])
            gap = (min(o_all) - max(f_all)) if step < 0 else (min(f_all) - max(o_all))
            margin = round(gap / abs(step) * 100) + 0
            # Bending moves the value one way only; a big excursion past the open level the OTHER way is a short.
            sgn = -1 if step < 0 else 1
            thr = max(0.5 * abs(step), 50.0)
            lim = (max(ol) if sgn < 0 else min(ol)) - sgn * thr
            wrong = sum(1 for (p, k) in holds
                        if any((x - lim) * -sgn > 0 for x in _ma(hold_vals(p, k, ch, settled=False), w)))
            verdict = "RELIABLE" if margin >= 50 else "BORDERLINE" if margin >= 0 else "OVERLAP"
            if wrong:
                verdict += " + WRONG-WAY JUMPS (short?)"
            F.update(step_mv=round(step, 1), step_first_mv=round(steps[0], 1), step_last_mv=round(steps[-1], 1),
                     open_drift_mv=round(ol[-1] - ol[0], 1), open_spread_mv=round(max(ol) - min(ol), 1),
                     fist_spread_mv=round(max(fl) - min(fl), 1), margin_pct=margin, wrong_way_holds=wrong,
                     verdict=verdict)
        else:
            F["verdict"] = "NO DATA (need at least one open + fist)"
        out["fingers"].append(F)
    return out


def format_manual(res, meta):
    L = [f"MANUAL OPEN / FIST TEST (button-paced)   {meta.get('run', '')}",
         f"frames={meta.get('frames')}  dropped={meta.get('dropped')}  cycles={res['cycles'] if res else 0}  "
         f"ADCs: {meta.get('chips', '?')}"]
    if not res:
        L.append("No manual holds recorded.")
        return "\n".join(L)
    L.append(f"Each pose is recorded {MANUAL_HOLD_S:g} s after your press; the first {MANUAL_SKIP_S:g} s "
             f"of each are left out (sensor still settling).")
    L.append("Hold lengths (s): " + "  ".join(f"{k}={v:g}" for k, v in res["hold_s"].items()))
    L.append("")
    L.append("PER CYCLE (mV, median of each hold)")

    def row(vals):
        return " ".join("     --" if v is None else f"{v:7.0f}" for v in vals)
    for F in res["fingers"]:
        L.append(f"  {F['name']:<10} [{F['input']}]  open : {row(F['open_levels'])}")
        L.append(f"  {'':<10}       fist : {row(F['fist_levels'])}")
        L.append(f"  {'':<10}       step : {row(F['steps'])}")
    L.append("")
    L.append("SUMMARY")
    L.append(f"  {'Finger':<10}{'step avg':>9}{'first->last':>15}{'open drift':>12}{'open spread':>13}"
             f"{'fist spread':>13}{'margin':>8}   verdict")
    for F in res["fingers"]:
        if "step_mv" not in F:
            L.append(f"  {F['name']:<10}   {F['verdict']}")
            continue
        L.append(f"  {F['name']:<10}{F['step_mv']:9.0f}{F['step_first_mv']:8.0f} ->{F['step_last_mv']:5.0f}"
                 f"{F['open_drift_mv']:+12.0f}{F['open_spread_mv']:13.0f}{F['fist_spread_mv']:13.0f}"
                 f"{F['margin_pct']:7.0f}%   {F['verdict']}")
    L.append("")
    L.append("  step = fist minus the open hold before it.  first->last = first and last step (does it shrink?).")
    L.append("  open drift = last open - first open: the fabric settling shows up here.")
    L.append("  spread = largest difference between repeats (small = repeatable).")
    L.append("  margin = gap between the worst open and the worst fist (100 ms averages, settled part) / step.")
    L.append("           50%+ RELIABLE, 0-50% BORDERLINE, below 0 open and fist OVERLAP.")
    L.append("  WRONG-WAY JUMPS: the value jumped past the open level in the direction bending never goes.")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Free 5x open / fist test: no timer, no button per pose.
# Space starts it: the hand stays open FREE_BASE_S (baseline), then the user opens and closes the fist
# FREE_TARGET times at their own pace. The cycles are found in the raw data (detect_free), live and again
# for the report. Detection is analysis only: raw.csv keeps every sample as measured.
# ---------------------------------------------------------------------------
FREE_TARGET = 5          # fist cycles asked for
FREE_BASE_S = 2.0        # open-hand baseline at the start
FREE_END_OPEN_S = 1.0    # after the last cycle, the hand stays open this long, then the test ends by itself
FREE_MAX_S = 120.0       # safety stop
FREE_ENTER, FREE_EXIT = 0.5, 0.25   # bend score thresholds (0 = open baseline, 1 = deepest bend), hysteresis
FREE_MIN_S = 0.15        # a fist or an open gap shorter than this is not counted (jitter)
FREE_MIN_RANGE_MV = 30.0 # a finger moving less than this over the whole test does not vote


def _plateau(seg, frac=0.5):
    """Middle part of a segment (drops the moving edges); whole segment if that leaves under 3 samples."""
    n = len(seg)
    a, b = int(n * (1 - frac) / 2), int(n * (1 + frac) / 2)
    return seg[a:b] if b - a >= 3 else seg


def detect_free(rows, fmap):
    """Find fist intervals in a free open/fist recording.

    Each finger is put on a common scale: 0 = its open baseline (median of the first FREE_BASE_S),
    1 = its deepest bend (3rd percentile of the deviation, in the direction it moves). The bend score is
    the mean over fingers that moved at least FREE_MIN_RANGE_MV, smoothed over 100 ms. A fist starts when
    the score rises above FREE_ENTER and ends when it drops below FREE_EXIT.
    """
    rs = [r for r in rows if r["test"] == "free5"]
    if len(rs) < 20:
        return None
    t = [r["host_t"] for r in rs]
    fs = (len(t) - 1) / (t[-1] - t[0]) if t[-1] > t[0] else 125.0
    w = max(1, round(fs * 0.1))
    base = [r for r in rs if r["step_t"] <= FREE_BASE_S] or rs[: max(5, w)]
    fingers = []
    for i in range(5):
        ch = fmap[i]
        b = [r["mv"][ch] for r in base if r["mv"][ch] is not None]
        x = [r["mv"][ch] for r in rs]
        if not b or any(v is None for v in x):
            fingers.append(None)
            continue
        o = st.median(b)
        dev = sorted(v - o for v in x)
        lo, hi = dev[int(0.03 * (len(dev) - 1))], dev[int(0.97 * (len(dev) - 1))]
        sgn = -1 if abs(lo) >= abs(hi) else 1          # bending normally LOWERS the voltage
        rng = abs(lo) if sgn < 0 else abs(hi)
        fingers.append({"open": o, "sgn": sgn, "range": rng, "used": rng >= FREE_MIN_RANGE_MV})
    used = [i for i, F in enumerate(fingers) if F and F["used"]]
    res = {"fs": fs, "n": len(rs), "fingers": fingers, "used": used, "fists": [], "cycles": 0,
           "state": "open", "open_for_s": 0.0}
    if not used:
        return res
    score = []
    for r in rs:
        s = [(r["mv"][fmap[i]] - fingers[i]["open"]) * fingers[i]["sgn"] / fingers[i]["range"] for i in used]
        score.append(sum(s) / len(s))
    # centered 100 ms moving average (same length as the data)
    h = w // 2
    pre = [0.0]
    for v in score:
        pre.append(pre[-1] + v)
    sm = [(pre[min(len(score), k + h + 1)] - pre[max(0, k - h)]) / (min(len(score), k + h + 1) - max(0, k - h))
          for k in range(len(score))]
    res["score"] = sm
    # hysteresis -> raw fist intervals
    fists, inside, a = [], False, 0
    for k, v in enumerate(sm):
        if not inside and v > FREE_ENTER:
            inside, a = True, k
        elif inside and v < FREE_EXIT:
            inside = False
            fists.append([a, k])
    if inside:
        fists.append([a, None])                      # still closed at the end of the data
    # merge fists split by a short open blip, drop too-short fists
    merged = []
    for f in fists:
        if merged and merged[-1][1] is not None and t[f[0]] - t[merged[-1][1]] < FREE_MIN_S:
            merged[-1][1] = f[1]
        else:
            merged.append(f)
    merged = [f for f in merged if f[1] is None or t[f[1]] - t[f[0]] >= FREE_MIN_S]
    res["fists"] = merged
    res["cycles"] = sum(1 for f in merged if f[1] is not None)
    if merged and merged[-1][1] is None:
        res["state"] = "fist"
    else:
        last = merged[-1][1] if merged else 0
        res["open_for_s"] = t[-1] - t[last]
    res["t"] = t
    return res


def analyze_free(rows, fmap):
    det = detect_free(rows, fmap)
    if det is None:
        return None
    rs = [r for r in rows if r["test"] == "free5"]
    t, fs = det.get("t", [r["host_t"] for r in rs]), det["fs"]
    w = max(1, round(fs * 0.1))
    fists = [f for f in det["fists"] if f[1] is not None]
    n = len(fists)
    out = {"cycles": n, "target": FREE_TARGET, "duration_s": round(t[-1] - t[0], 2), "rate_hz": round(fs, 1),
           "voters": [NAMES[i] for i in det["used"]], "fingers": []}
    if n == 0:
        out["note"] = ("no open/fist cycle found" if det["used"] else
                       f"no finger moved more than {FREE_MIN_RANGE_MV:g} mV")
        return out
    # open segments: before the first fist, between fists, after the last one
    bounds = [0] + [x for f in fists for x in f] + [len(rs)]
    open_seg = [(bounds[2 * k], bounds[2 * k + 1]) for k in range(n + 1)]
    out["fist_s"] = [round(t[b - 1] - t[a], 2) for a, b in fists]
    out["open_s"] = [round(t[min(b, len(t)) - 1] - t[a], 2) if b > a else 0.0 for a, b in open_seg]
    out["cycle_s"] = [round(t[fists[k + 1][0]] - t[fists[k][0]], 2) for k in range(n - 1)]
    for i in range(5):
        ch = fmap[i]
        F = {"name": NAMES[i], "input": gio.CHANNEL_NAMES[ch], "voted": i in det["used"]}
        x = [r["mv"][ch] for r in rs]
        if any(v is None for v in x):
            F["verdict"] = "NO DATA (read failures)"
            out["fingers"].append(F)
            continue
        o_pl = [_plateau(x[a:b]) for a, b in open_seg if b - a >= 3]
        f_pl = [_plateau(x[a:b]) for a, b in fists]
        ol = [st.median(p) for p in o_pl]
        fl = [st.median(p) for p in f_pl]
        o_before = [st.median(_plateau(x[a:b])) if b - a >= 3 else None for a, b in open_seg[:n]]
        steps = [fl[k] - o_before[k] for k in range(n) if o_before[k] is not None]
        F.update(open_levels=[round(v, 1) for v in ol], fist_levels=[round(v, 1) for v in fl],
                 steps=[round(s, 1) for s in steps])
        if not steps:
            F["verdict"] = "NO DATA"
            out["fingers"].append(F)
            continue
        step = st.fmean(steps)
        o_all = sum((_ma(p, w) for p in o_pl), [])
        f_all = sum((_ma(p, w) for p in f_pl), [])
        gap = (min(o_all) - max(f_all)) if step < 0 else (min(f_all) - max(o_all))
        margin = round(gap / abs(step) * 100) + 0 if step else -999
        sgn = -1 if step < 0 else 1
        thr = max(0.5 * abs(step), 50.0)
        lim = (max(ol) if sgn < 0 else min(ol)) - sgn * thr
        wrong = sum(1 for v in _ma(x, w) if (v - lim) * -sgn > 0)
        weak = sum(1 for s in steps if abs(s) < 30)
        verdict = "RELIABLE" if margin >= 50 else "BORDERLINE" if margin >= 0 else "OVERLAP"
        if weak:
            verdict += f" + {weak} WEAK"
        if wrong:
            verdict += " + WRONG-WAY JUMPS (short?)"
        F.update(step_mv=round(step, 1), step_first_mv=round(steps[0], 1), step_last_mv=round(steps[-1], 1),
                 open_drift_mv=round(ol[-1] - ol[0], 1), open_spread_mv=round(max(ol) - min(ol), 1),
                 fist_spread_mv=round(max(fl) - min(fl), 1), margin_pct=margin, weak_cycles=weak,
                 wrong_way_frames=wrong, verdict=verdict)
        out["fingers"].append(F)
    return out


def format_free(res, meta):
    L = [f"FREE OPEN / FIST TEST ({FREE_TARGET}x, self-paced, cycles found automatically)   {meta.get('run', '')}",
         f"frames={meta.get('frames')}  dropped={meta.get('dropped')}  ADCs: {meta.get('chips', '?')}"]
    if not res:
        L.append("Nothing recorded.")
        return "\n".join(L)
    L.append(f"cycles found: {res['cycles']} (asked {res['target']})   duration {res['duration_s']:g} s   "
             f"{res['rate_hz']:g} Hz   fingers used to find them: {', '.join(res['voters']) or '-'}")
    if res.get("note"):
        L.append("  " + res["note"])
        return "\n".join(L)
    if res["cycles"] != res["target"]:
        L.append(f"  NOTE: {res['cycles']} cycles found, not {res['target']}. Check the timing lines below.")
    L.append("fist hold (s):  " + "  ".join(f"{v:g}" for v in res["fist_s"]))
    L.append("open hold (s):  " + "  ".join(f"{v:g}" for v in res["open_s"]) + "   (first = before cycle 1, last = after)")
    if res["cycle_s"]:
        L.append("cycle (s):      " + "  ".join(f"{v:g}" for v in res["cycle_s"]))
    L.append("")
    L.append("PER CYCLE (mV, median of the middle half of each hold; edges = movement, left out)")

    def row(vals):
        return " ".join("     --" if v is None else f"{v:7.0f}" for v in vals)
    for F in res["fingers"]:
        if "open_levels" not in F:
            L.append(f"  {F['name']:<10} [{F['input']}]  {F['verdict']}")
            continue
        L.append(f"  {F['name']:<10} [{F['input']}]  open : {row(F['open_levels'])}")
        L.append(f"  {'':<10}       fist : {row(F['fist_levels'])}")
        L.append(f"  {'':<10}       step : {row(F['steps'])}")
    L.append("")
    L.append("SUMMARY")
    L.append(f"  {'Finger':<10}{'step avg':>9}{'first->last':>15}{'open drift':>12}{'open spread':>13}"
             f"{'fist spread':>13}{'margin':>8}   verdict")
    for F in res["fingers"]:
        if "step_mv" not in F:
            L.append(f"  {F['name']:<10}   {F['verdict']}")
            continue
        L.append(f"  {F['name']:<10}{F['step_mv']:9.0f}{F['step_first_mv']:8.0f} ->{F['step_last_mv']:5.0f}"
                 f"{F['open_drift_mv']:+12.0f}{F['open_spread_mv']:13.0f}{F['fist_spread_mv']:13.0f}"
                 f"{F['margin_pct']:7.0f}%   {F['verdict']}" + ("" if F["voted"] else "   (did not vote)"))
    L.append("")
    L.append("  Cycles are found from the mean bend of the fingers that moved (each finger scaled 0 = its open")
    L.append(f"  baseline, 1 = its deepest bend): fist above {FREE_ENTER:g}, open again below {FREE_EXIT:g}.")
    L.append("  step = fist minus the open hold before it.  open drift = last open - first open.")
    L.append("  spread = largest difference between repeats.  WEAK = a cycle where the finger moved < 30 mV.")
    L.append("  margin = gap between the worst open and the worst fist (100 ms averages, middle half) / step.")
    L.append("           50%+ RELIABLE, 0-50% BORDERLINE, below 0 open and fist OVERLAP.")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Raw CSV I/O
# ---------------------------------------------------------------------------
CSV_HEAD = ["host_t", "seq", "t_ms", "test", "phase", "cycle", "step_t"] + \
           [f"{c}_mv" for c in gio.CHANNEL_NAMES] + ["flags"]


def save_raw(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_HEAD)
        for r in rows:
            w.writerow([f"{r['host_t']:.4f}", r["seq"], r["t_ms"], r["test"], r["phase"], r["cycle"],
                        f"{r['step_t']:.3f}"] + ["" if v is None else f"{v:.4f}" for v in r["mv"]] + [r["flags"]])


def load_raw(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for d in csv.DictReader(fh):
            rows.append({"host_t": float(d["host_t"]), "seq": int(d["seq"]), "t_ms": int(d["t_ms"]),
                         "test": d["test"], "phase": d["phase"], "cycle": int(d["cycle"]),
                         "step_t": float(d["step_t"]), "flags": int(d["flags"]),
                         "mv": [float(d[f"{c}_mv"]) if d[f"{c}_mv"] else None for c in gio.CHANNEL_NAMES]})
    return rows


def find_previous_report(root: pathlib.Path, exclude: pathlib.Path = None):
    if not root.exists():
        return None
    for d in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
        if exclude and d.resolve() == exclude.resolve():
            continue
        rp = d / "report.json"
        if rp.exists():
            try:
                rep = json.loads(rp.read_text(encoding="utf-8"))
                if rep.get("meta", {}).get("focus"):
                    continue                    # single-finger runs use other poses: don't compare
                if any("open_mv" in F for F in rep.get("fingers", [])):
                    rep["run"] = d.name
                    return rep
            except Exception:
                pass
    return None


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
BG, CARD, FG, MUTED = "#0f172a", "#1e293b", "#e2e8f0", "#94a3b8"


class DiagApp:
    def __init__(self, root, link: gio.GloveLink, fmap, out_root: pathlib.Path):
        self.root, self.link, self.fmap, self.out_root = root, link, fmap, out_root
        self.rows = []
        self.rows_lock = threading.Lock()
        self.label = None            # (test, phase, cycle) while a step is RECORDING
        self.state = "idle"          # idle | waiting (for SPACE/NEXT) | recording
        self.step_t0 = 0.0
        self.steps = []
        self.step_i = -1
        self.run_tests = []
        self.live = [[] for _ in range(8)]   # (host_t, mv) last 6 s
        link.add_listener(self._on_frame)

        root.title(f"Flex Sensor Diagnostic ({link.port})")
        root.geometry("1100x860")
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self._close)
        self._build()
        root.bind("<space>", lambda _e: (self.next_pressed(), "break")[1])
        link.start()
        self._tick()

    # ---- data in (reader thread) ----
    def _on_frame(self, fr: gio.Frame):
        mv = [None if u is None else u / 1000.0 for u in fr.uv]
        lab = self.label
        with self.rows_lock:
            for ch in range(8):
                if mv[ch] is not None:
                    self.live[ch].append((fr.board_t, mv[ch]))
                    if len(self.live[ch]) > 1400:      # ~7 s at 200 Hz
                        del self.live[ch][:200]
            if lab is not None and fr.board_t >= self.step_t0:   # skip samples measured before SPACE
                self.rows.append({"host_t": fr.board_t, "seq": fr.seq, "t_ms": fr.t_ms, "test": lab[0],
                                  "phase": lab[1], "cycle": lab[2], "step_t": fr.board_t - self.step_t0,
                                  "mv": mv, "flags": fr.flags})

    # ---- UI ----
    def _build(self):
        top = tk.Frame(self.root, bg=BG)
        top.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(top, text="Flex Sensor Diagnostic", bg=BG, fg="#38bdf8",
                 font=("Segoe UI", 15, "bold")).pack(side="left")
        tk.Button(top, text="Reset board", command=self.link.reset_board, bg="#334155", fg=FG,
                  relief="flat", padx=8, takefocus=0).pack(side="right")
        self.status = tk.Label(self.root, text="connecting...", bg=BG, fg=MUTED, font=("Consolas", 9), anchor="w")
        self.status.pack(fill="x", padx=12)

        # Test buttons at the top, so they stay visible even when the window is taller than the screen.
        btns = tk.Frame(self.root, bg=BG)
        btns.pack(fill="x", padx=12, pady=6)
        tk.Button(btns, text="RUN ALL (27 steps)", command=lambda: self.start(ALL_ORDER), bg="#16a34a", fg="white",
                  font=("Segoe UI", 10, "bold"), relief="flat", padx=12, pady=5,
                  takefocus=0).pack(side="left", padx=(0, 10))
        for t in ALL_ORDER:
            tk.Button(btns, text=t.capitalize(), command=lambda t=t: self.start([t]), bg="#0284c7", fg="white",
                      relief="flat", padx=10, pady=5, takefocus=0).pack(side="left", padx=3)
        tk.Button(btns, text="Thumb only (23 steps)", command=lambda: self.start(["thumb"], focus=[0]),
                  bg="#b91c1c", fg="white", font=("Segoe UI", 10, "bold"), relief="flat", padx=12, pady=5,
                  takefocus=0).pack(side="left", padx=(10, 0))
        tk.Button(btns, text="Open/Fist by button (no timer)", command=self.start_manual, bg="#7c3aed", fg="white",
                  font=("Segoe UI", 10, "bold"), relief="flat", padx=12, pady=5,
                  takefocus=0).pack(side="left", padx=(10, 0))
        tk.Button(btns, text="5 fists (free)", command=self.start_free, bg="#0d9488", fg="white",
                  font=("Segoe UI", 10, "bold"), relief="flat", padx=12, pady=5,
                  takefocus=0).pack(side="left", padx=(10, 0))
        tk.Button(btns, text="Stop", command=self.stop, bg="#7f1d1d", fg="#fecaca", relief="flat",
                  padx=10, pady=5, takefocus=0).pack(side="right")

        scale_row = tk.Frame(self.root, bg=BG)
        scale_row.pack(fill="x", padx=12)
        tk.Label(scale_row, text="Live graph height:", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9)).pack(side="left")
        self.scale_var = tk.StringVar(value="auto")
        for opt in ("auto", "200", "500", "1000", "2000"):
            tk.Radiobutton(scale_row, text=opt if opt == "auto" else f"{opt} mV", value=opt, variable=self.scale_var,
                           bg=BG, fg=FG, selectcolor=CARD, activebackground=BG, activeforeground=FG,
                           font=("Segoe UI", 9), takefocus=0).pack(side="left", padx=2)
        # Which fingers the graphs show (display only: tests always record all five).
        tk.Label(scale_row, text="Show:", bg=BG, fg=MUTED, font=("Segoe UI", 9)).pack(side="left", padx=(24, 4))
        self.show_vars = [tk.BooleanVar(value=True) for _ in range(5)]
        for f in range(5):
            tk.Checkbutton(scale_row, text=SHORT[f], variable=self.show_vars[f], bg=BG, fg=gio.FINGER_COLORS[f],
                           selectcolor=CARD, activebackground=BG, activeforeground=gio.FINGER_COLORS[f],
                           font=("Segoe UI", 9, "bold"), takefocus=0).pack(side="left", padx=2)
        tk.Button(scale_row, text="All", command=lambda: [v.set(True) for v in self.show_vars], bg="#334155",
                  fg=FG, relief="flat", padx=6, takefocus=0).pack(side="left", padx=(6, 2))

        self.live_cv = tk.Canvas(self.root, bg=CARD, height=190, highlightthickness=0)
        self.live_cv.pack(fill="x", padx=12, pady=(6, 2))
        med_row = tk.Frame(self.root, bg=BG)
        med_row.pack(fill="x", padx=12)
        self.med_lbl = tk.Label(med_row, text="", bg=BG, fg=MUTED, font=("Segoe UI", 9, "bold"), anchor="w")
        self.med_lbl.pack(side="left")
        # Median window for the lower (filtered) graph only; 0 = off. Display only: tests and reports use raw data.
        self.med_ms = tk.IntVar(value=round(self.MEDIAN_S * 1000))
        tk.Scale(med_row, from_=0, to=200, resolution=1, orient="horizontal", variable=self.med_ms, length=260,
                 bg=BG, fg=FG, troughcolor=CARD, activebackground="#38bdf8", highlightthickness=0, bd=0,
                 font=("Segoe UI", 8), takefocus=0).pack(side="right")
        tk.Label(med_row, text="Median window (ms):", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9)).pack(side="right", padx=(16, 4))
        self.live_cv_med = tk.Canvas(self.root, bg=CARD, height=190, highlightthickness=0)
        self.live_cv_med.pack(fill="x", padx=12, pady=(2, 6))

        card = tk.Frame(self.root, bg=CARD, padx=12, pady=10)
        card.pack(fill="x", padx=12, pady=4)
        self.instr = tk.Label(card, text="Pick a test. Each step waits for you: get into position,\n"
                                         "then press SPACE (or NEXT) and hold until the countdown ends.",
                              bg=CARD, fg="#f8fafc", font=("Segoe UI", 18, "bold"), justify="center", height=3)
        self.instr.pack(fill="x")
        self.count = tk.Label(card, text="", bg=CARD, fg="#fbbf24", font=("Segoe UI", 13, "bold"))
        self.count.pack()
        self.next_btn = tk.Button(card, text="NEXT  (Space)", command=self.next_pressed, state="disabled",
                                  bg="#16a34a", fg="white", disabledforeground="#64748b",
                                  font=("Segoe UI", 14, "bold"), relief="flat", padx=30, pady=6, takefocus=0)
        self.next_btn.pack(pady=(4, 6))
        self.prog = ttk.Progressbar(card, mode="determinate", maximum=100)
        self.prog.pack(fill="x", pady=(4, 0))

        self.report = tk.Text(self.root, bg="#020617", fg=FG, font=("Consolas", 9), relief="flat", wrap="none")
        self.report.pack(fill="both", expand=True, padx=12, pady=(4, 12))

    MEDIAN_S = 0.080   # default median window in seconds (slider 0-200 ms; 125 Hz -> 8 ms per sample)

    def _median_n(self):
        """Window length in samples from the slider; 0 or 1 means no filtering."""
        return round(self.med_ms.get() / 1000.0 * max(10, self.link.nominal_hz))

    def _median(self, pts):
        """Centered median over the slider's window per finger (edges use the samples available;
        even N -> mean of the two middles). Window of 0-1 samples returns the raw points."""
        N = self._median_n()
        if N <= 1:
            return pts
        n, h = len(pts), N // 2
        out = []
        for i in range(n):
            win = sorted(v for _, v in pts[max(0, i - h):i - h + N])
            m = len(win)
            out.append((pts[i][0], win[m // 2] if m % 2 else 0.5 * (win[m // 2 - 1] + win[m // 2])))
        return out

    def _draw_live(self):
        n = self._median_n()
        if n <= 1:
            self.med_lbl.config(text="Filtered: OFF (raw data, median window under 1 sample)")
        else:
            self.med_lbl.config(text=f"Filtered: median over {self.med_ms.get()} ms "
                                     f"({n} samples at {self.link.nominal_hz} Hz)")
        self._draw_graph(self.live_cv, None)
        self._draw_graph(self.live_cv_med, self._median)

    def _draw_graph(self, cv, filt):
        """All five fingers on ONE graph with one shared millivolt axis (last 6 s)."""
        cv.delete("all")
        w = max(400, cv.winfo_width())
        h = int(cv.cget("height"))
        now = time.monotonic()
        with self.rows_lock:
            series = [[(t, v) for t, v in self.live[self.fmap[f]] if now - t <= 6.0] for f in range(5)]
        shown = [v.get() for v in self.show_vars]
        series = [s if shown[f] else [] for f, s in enumerate(series)]   # hidden fingers: not drawn, not scaled
        if filt is not None:
            series = [filt(s) for s in series]
        allv = [v for s in series for _, v in s]
        if not allv:
            cv.create_text(w / 2, h / 2, text="waiting for data..." if any(shown) else "no finger selected (Show:)",
                           fill=MUTED, font=("Segoe UI", 11))
            return
        lo_d, hi_d = min(allv), max(allv)
        choice = self.scale_var.get()
        if choice == "auto":
            pad = max(10.0, 0.08 * (hi_d - lo_d))
            lo, hi = lo_d - pad, hi_d + pad
            if hi - lo < 50:
                mid = (hi + lo) / 2
                lo, hi = mid - 25, mid + 25
        else:
            mid, half = (hi_d + lo_d) / 2, float(choice) / 2
            lo, hi = mid - half, mid + half
        x0, x1, y0, y1 = 70, w - 170, 10, h - 28

        def ymap(v):
            return y1 - (v - lo) / (hi - lo) * (y1 - y0)
        # grid + mV labels
        raw_step = (hi - lo) / 6
        mag = 10 ** int(f"{raw_step:e}".split("e")[1])
        step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw_step)
        g = (int(lo / step) + 1) * step
        while g < hi:
            y = ymap(g)
            cv.create_line(x0, y, x1, y, fill="#334155", dash=(2, 4))
            cv.create_text(x0 - 6, y, text=f"{g:.0f}", anchor="e", fill=MUTED, font=("Consolas", 9))
            g += step
        cv.create_text(8, y0, text="mV", anchor="nw", fill=MUTED, font=("Consolas", 9))
        for sec in range(0, 7):
            x = x1 - sec / 6.0 * (x1 - x0)
            cv.create_text(x, y1 + 12, text=f"-{sec}s" if sec else "now", fill=MUTED, font=("Consolas", 8))
        for f, pts in enumerate(series):
            if len(pts) >= 2:
                stride = max(1, len(pts) // 900)            # keep drawing fast at high sample rates
                coords = []
                for t, v in pts[::stride] + [pts[-1]]:
                    coords += [x1 - (now - t) / 6.0 * (x1 - x0), min(y1, max(y0, ymap(v)))]
                cv.create_line(*coords, fill=gio.FINGER_COLORS[f], width=2)
            ly = y0 + 8 + f * 22
            if not shown[f]:
                cv.create_rectangle(x1 + 12, ly - 5, x1 + 22, ly + 5, outline=gio.FINGER_COLORS[f], width=1)
                cv.create_text(x1 + 28, ly, anchor="w", fill=MUTED, font=("Consolas", 9),
                               text=f"{SHORT[f]:6} hidden")
                continue
            last = f"{pts[-1][1]:7.1f}" if pts else "    --"
            rng = (max(v for _, v in pts) - min(v for _, v in pts)) if pts else 0
            cv.create_rectangle(x1 + 12, ly - 5, x1 + 22, ly + 5, fill=gio.FINGER_COLORS[f], width=0)
            cv.create_text(x1 + 28, ly, anchor="w", fill=FG, font=("Consolas", 9),
                           text=f"{SHORT[f]:6} {last} [{rng:3.0f}]")
        cv.create_text(x1 + 12, y1 + 12, anchor="w", fill=MUTED, font=("Consolas", 8),
                       text=f"[..]=moved, 6 s  {self.link.rate_hz():.0f} Hz")

    def start(self, tests, focus=None):
        if self.state != "idle":
            return
        with self.rows_lock:
            self.rows = []
        self.run_tests = tests
        self.focus = focus
        self.steps = []
        for t in tests:
            self.steps += TESTS[t]()
        self.step_i = 0
        self.run_dir = self.out_root / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self._wait_for_user()

    def _wait_for_user(self):
        """Show the get-ready text and wait for SPACE / NEXT. Nothing is recorded meanwhile."""
        self.state = "waiting"
        self.label = None
        _, _, _, prep, _, secs = self.steps[self.step_i]
        self.instr.config(text=prep, fg="#f8fafc")
        self.count.config(text=f"Step {self.step_i + 1}/{len(self.steps)}  -  when you are in position, "
                               f"press SPACE (records {secs:g} s)")
        self.next_btn.config(state="normal", text="NEXT  (Space)")
        self.prog["value"] = 100 * self.step_i / len(self.steps)

    # ---- manual open / fist: every press starts the next hold, no timer, Stop ends it ----
    def start_manual(self):
        if self.state != "idle":
            return
        with self.rows_lock:
            self.rows = []
        self.run_tests = ["manual"]
        self.focus = None
        self.manual_k = 1
        self.manual_phase = "open"
        self.run_dir = self.out_root / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.prog["value"] = 0
        self._manual_ask()

    def _manual_ask(self):
        """Tell the user which pose to take; nothing is recorded until they press the button."""
        self.state = "manual_wait"
        self.label = None
        if self.manual_phase == "open":
            self.instr.config(text="✋  OPEN your hand  (flat on the table)", fg="#86efac")
            self.next_btn.config(state="normal", text="✋  Opened  (Space)", bg="#16a34a")
        else:
            self.instr.config(text="✊  CLOSE your hand  (make a fist)", fg="#fdba74")
            self.next_btn.config(state="normal", text="✊  Closed  (Space)", bg="#ea580c")
        self.count.config(text=f"Repeat {self.manual_k}   ·   press Stop (top right) when finished")
        self.prog["value"] = 0

    def _manual_next(self):
        """Button pressed: the pose is taken, record it for MANUAL_HOLD_S."""
        if self.state != "manual_wait":
            return
        self.state = "manual"
        self.step_t0 = time.monotonic()
        self.label = ("manual", self.manual_phase, self.manual_k)
        self.instr.config(text="HOLD, do not move...", fg="#fde047")
        self.next_btn.config(state="disabled", text="recording...")
        self.root.bell()

    def _manual_hold_done(self):
        self.label = None
        self.root.bell()
        if self.manual_phase == "open":
            self.manual_phase = "fist"
        else:
            self.manual_phase, self.manual_k = "open", self.manual_k + 1
        self._manual_ask()

    # ---- free 5x open / fist: one press, then the user moves freely; cycles are detected ----
    def start_free(self):
        if self.state != "idle":
            return
        with self.rows_lock:
            self.rows = []
        self.run_tests = ["free5"]
        self.focus = None
        self.run_dir = self.out_root / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.state = "free_wait"
        self.label = None
        self.free_found = 0
        self.free_last_check = 0.0
        self.instr.config(text="✋  OPEN your hand, flat on the table.\nPress Space when ready.", fg="#86efac")
        self.count.config(text=f"Then make a fist and open it {FREE_TARGET} times at your own pace. No time limit.")
        self.next_btn.config(state="normal", text="Start  (Space)", bg="#0d9488")
        self.prog["value"] = 0

    def _free_begin(self):
        self.state = "free"
        self.step_t0 = time.monotonic()
        self.label = ("free5", "free", 0)
        self.instr.config(text="Keep your hand OPEN...", fg="#fde047")
        self.next_btn.config(state="normal", text="Finish  (Space)", bg="#7f1d1d")
        self.root.bell()

    def _free_tick(self):
        el = time.monotonic() - self.step_t0
        if el < FREE_BASE_S:
            self.count.config(text=f"measuring open hand  {FREE_BASE_S - el:3.1f} s")
            return
        now = time.monotonic()
        if now - self.free_last_check >= 0.25:
            self.free_last_check = now
            with self.rows_lock:
                rows = list(self.rows)
            det = detect_free(rows, self.fmap)
            if det:
                self.free_found = det["cycles"]
                if (self.free_found >= FREE_TARGET and det["state"] == "open"
                        and det["open_for_s"] >= FREE_END_OPEN_S):
                    self._free_end()
                    return
        n = self.free_found
        if n >= FREE_TARGET:
            self.instr.config(text="✋  Good! Leave your hand OPEN...", fg="#86efac")
        else:
            self.instr.config(text=f"✊ ✋  Now make a fist and open it {FREE_TARGET} times\n(at your own pace)", fg="#fdba74")
        self.count.config(text=f"detected: {n}/{FREE_TARGET}     ·     {el:4.0f} s     ·     "
                               "Space to finish early")
        self.prog["value"] = 100 * min(n, FREE_TARGET) / FREE_TARGET
        if el >= FREE_MAX_S:
            self._free_end()

    def _free_end(self):
        self.state = "idle"
        self.label = None
        self.next_btn.config(state="disabled", text="NEXT  (Space)", bg="#16a34a")
        self.instr.config(text="Done. Evaluating...", fg="#f8fafc")
        self._finish()

    def next_pressed(self):
        if self.state == "free_wait":
            self._free_begin()
            return
        if self.state == "free":
            if time.monotonic() - self.step_t0 >= FREE_BASE_S:
                self._free_end()
            return
        if self.state in ("manual_wait", "manual"):
            self._manual_next()
            return
        if self.state != "waiting":
            return
        test, phase, cycle, _, rec, _ = self.steps[self.step_i]
        self.state = "recording"
        self.step_t0 = time.monotonic()
        self.label = (test, phase, cycle)
        self.instr.config(text=rec, fg="#fde047")
        self.next_btn.config(state="disabled", text="recording...")
        self.root.bell()

    def _step_done(self):
        self.label = None
        self.root.bell()
        self.step_i += 1
        if self.step_i >= len(self.steps):
            self.state = "idle"
            self.next_btn.config(state="disabled", text="NEXT  (Space)")
            self._finish()
        else:
            self._wait_for_user()

    def stop(self):
        if self.state == "idle":
            return
        self.state = "idle"
        self.label = None
        self.next_btn.config(state="disabled", text="NEXT  (Space)", bg="#16a34a")
        self.instr.config(text="Stopped. Analyzing what was recorded...", fg="#f8fafc")
        self._finish()

    def _finish(self):
        with self.rows_lock:
            rows = list(self.rows)
        if not rows:
            self.instr.config(text="Nothing recorded. Is the board streaming?", fg="#fca5a5")
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        save_raw(self.run_dir / "raw.csv", rows)
        focus = getattr(self, "focus", None)
        meta = {"run": self.run_dir.name, "chips": self.link.chip_summary(), "frames": len(rows),
                "dropped": self.link.dropped, "tests": sorted({r["test"] for r in rows}), "focus": focus}
        if meta["tests"] == ["free5"]:
            fr = analyze_free(rows, self.fmap)
            text = format_free(fr, meta)
            res = {"free5": fr}
        elif meta["tests"] == ["manual"]:
            man = analyze_manual(rows, self.fmap)
            text = format_manual(man, meta)
            res = {"manual": man}
        else:
            lsb_mv = [self.link.lsb_v(c) * 1000 for c in range(8)]
            prev = None if focus else find_previous_report(self.out_root, exclude=self.run_dir)
            res = analyze(rows, self.fmap, lsb_mv, prev)
            text = format_report(res, meta)
        res["meta"] = meta
        (self.run_dir / "report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        (self.run_dir / "report.txt").write_text(text, encoding="utf-8")
        self.report.delete("1.0", "end")
        self.report.insert("end", text + f"\n\nSaved to {self.run_dir.resolve()}")
        self.instr.config(text="Done. Report below.", fg="#86efac")
        self.count.config(text="")
        self.prog["value"] = 100
        self.root.bell()

    def _tick(self):
        # Reschedule FIRST, so an error while drawing can never freeze a running test.
        self.root.after(50, self._tick)
        try:
            self._tick_body()
        except Exception as exc:  # keep the test running; show the problem instead
            self.status.config(text=f"display error (test continues): {exc!r}", fg="#fca5a5")

    def _tick_body(self):
        if self.state == "free":
            self._free_tick()
        if self.state == "manual":
            el = time.monotonic() - self.step_t0
            if el >= MANUAL_HOLD_S:
                self._manual_hold_done()
            else:
                self.prog["value"] = 100 * el / MANUAL_HOLD_S
        if self.state == "recording":
            dur = self.steps[self.step_i][5]
            el = time.monotonic() - self.step_t0
            if el >= dur:
                self._step_done()
            else:
                self.count.config(text=f"RECORDING  {dur - el:4.1f} s left     step {self.step_i + 1}/{len(self.steps)}")
                self.prog["value"] = 100 * (self.step_i + el / dur) / len(self.steps)
        L = self.link
        with L.lock:
            conn, err, n, drop, ovr = L.connected, L.error, L.frames, L.dropped, L.overruns
        self.status.config(text=(f"{L.port}  {'LIVE' if conn else 'DISCONNECTED'}  {L.rate_hz():4.1f} Hz  "
                                 f"ADCs: {L.chip_summary()}  frames={n} dropped={drop} overruns={ovr}"
                                 + (f"  ERROR: {err}" if err else "")),
                           fg="#86efac" if conn and n else "#fca5a5")
        self._draw_live()

    def _close(self):
        self.link.stop()
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(description="Flex sensor diagnostic")
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--map", default=",".join(gio.CHANNEL_NAMES[c] for c in gio.DEFAULT_MAP),
                    help="ADC input for thumb,index,middle,ring,pinky (default B0,A1,A0,A2,A3)")
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parent.parent / "data" / "diagnostics"))
    ap.add_argument("--analyze", help="re-analyze an existing raw.csv and print the report")
    args = ap.parse_args()
    fmap = gio.parse_map(args.map)
    out_root = pathlib.Path(args.out)

    if args.analyze:
        p = pathlib.Path(args.analyze)
        rows = load_raw(p)
        if {r["test"] for r in rows} == {"free5"}:
            print(format_free(analyze_free(rows, fmap), {"run": p.parent.name, "frames": len(rows)}))
            return
        if {r["test"] for r in rows} == {"manual"}:
            print(format_manual(analyze_manual(rows, fmap), {"run": p.parent.name, "frames": len(rows)}))
            return
        old = p.parent / "report.json"
        oldrep = json.loads(old.read_text(encoding="utf-8")) if old.exists() else {}
        lsb = oldrep.get("lsb_mv") or [2.0] * 4 + [0.125] * 4
        focus = oldrep.get("meta", {}).get("focus")
        prev = None if focus else find_previous_report(p.parent.parent, exclude=p.parent)
        res = analyze(rows, fmap, lsb, prev)
        print(format_report(res, {"run": p.parent.name, "frames": len(rows), "focus": focus,
                                  "tests": sorted({r['test'] for r in rows})}))
        return

    root = tk.Tk()
    DiagApp(root, gio.GloveLink(args.port, args.baud), fmap, out_root)
    root.mainloop()


if __name__ == "__main__":
    main()
