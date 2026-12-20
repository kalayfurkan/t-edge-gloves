#!/usr/bin/env python3
"""
ASL Glove live visualizer, calibrator & sign recorder (Tkinter). Needs GloveStream v2 firmware.

    python glove_recorder.py --port COM6          # kayıtlar: <repo>/data/recordings
    python glove_recorder.py --map B0,A1,A0,A2,A3     # finger -> ADC input, thumb..pinky

Signal path per finger: raw volts -> 3-sample median -> EMA (~70 ms, follows the sample rate) -> normalize.
Calibration:
  Step 1 OPEN   (1.5 s): middle-50% trimmed mean of the held open hand  -> 0.00.
                         This clears CLOSED; Step 2 is always needed after Step 1.
  Step 2 CLOSED (2.0 s): median of the held fist                        -> 1.00.
                         Fingers whose span is < 20 mV are marked NO-RESP (output stays 0),
                         fingers that move the opposite way to the others are marked REVERSED?.
Calibration loaded from last_calibration.json at startup is used but shown as STALE.

Recording CSV columns (unchanged): t_ms,f0..f4,adc0..adc4,v0..v4,ax,ay,az,qw,qx,qy,qz,sgam,faults
  faults: bits 0-4 rail/disconnect, 5-9 drift outside calibration, 10/11 ADC 0x48/0x49 missing,
          12 BNO055 missing.
"""

import argparse
import collections
import csv
import datetime
import json
import math
import os
import pathlib
import statistics
import threading
import time
import tkinter as tk
from tkinter import ttk

import glove_io as gio

FINGER_NAMES = gio.FINGER_NAMES
FINGER_COLORS = gio.FINGER_COLORS
MIN_SPAN_V = 0.020       # below this a finger is treated as not responding
EMA_TAU_S = 0.07         # ~70 ms smoothing at any sample rate (alpha follows the board's rate)
PLOT_N = 1600            # live plot history (4 s at 400 Hz)
MAX_TAKE_S = 4.0         # DTW keeps <=200 frames at 50 Hz = 4 s; warn above this


def trimmed_mean(vals, lo_frac, hi_frac):
    s = sorted(vals)
    n = len(s)
    lo = min(n - 1, max(0, int(n * lo_frac)))
    hi = max(lo + 1, min(n, int(n * hi_frac)))
    return sum(s[lo:hi]) / (hi - lo)


class GloveEngine:
    def __init__(self, link: gio.GloveLink, fmap, out_dir: pathlib.Path, cal_file: pathlib.Path):
        self.link, self.fmap, self.out_dir, self.cal_file = link, fmap, out_dir, cal_file
        self.lock = threading.Lock()

        self.v_open = [None] * 5
        self.v_closed = [None] * 5
        self.cal_state = "none"          # none | stale | open_only | ok
        self.cal_stamp = ""
        self.finger_flag = [""] * 5      # "", "NO-RESP", "REVERSED?"
        self._load_calibration()

        self._med = [collections.deque(maxlen=3) for _ in range(5)]
        self._ema = [None] * 5

        self.cal_mode = None             # None | "open" | "closed"
        self.cal_start_t = 0.0
        self.cal_duration = 0.0
        self.cal_settle_s = 0.0
        self.cal_samples = [[] for _ in range(5)]
        self.cal_auto_next = False

        self.last_frame = None
        self.plot_hist = [collections.deque(maxlen=PLOT_N) for _ in range(5)]

        self.word = "hello"
        self.recording = False
        self.rec_frames = []
        self.rec_fault_union = 0
        self.last_saved_path = None
        self.status_msg = "Hold hand OPEN & click Step 1, then hold a FIST & click Step 2."
        link.add_listener(self._on_frame)

    # --- calibration persistence -------------------------------------------
    def _load_calibration(self):
        try:
            d = json.loads(self.cal_file.read_text(encoding="utf-8"))
            if d.get("map") != [gio.CHANNEL_NAMES[c] for c in self.fmap]:
                return                    # saved for a different wiring/firmware: ignore
            if len(d["v_open"]) == 5 and len(d["v_closed"]) == 5:
                self.v_open = [None if x is None else float(x) for x in d["v_open"]]
                self.v_closed = [None if x is None else float(x) for x in d["v_closed"]]
                self.cal_stamp = d.get("timestamp", "?")
                self.cal_state = "stale"
                self._validate_spans()
        except Exception:
            pass

    def _save_calibration(self):
        try:
            self.cal_file.write_text(json.dumps({
                "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                "map": [gio.CHANNEL_NAMES[c] for c in self.fmap],
                "v_open": [None if x is None else round(x, 5) for x in self.v_open],
                "v_closed": [None if x is None else round(x, 5) for x in self.v_closed],
                "finger_flag": self.finger_flag,
            }, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _validate_spans(self):
        spans = [None if o is None or c is None else o - c for o, c in zip(self.v_open, self.v_closed)]
        signs = [1 if s > 0 else -1 for s in spans if s is not None and abs(s) >= MIN_SPAN_V]
        majority = 1 if sum(signs) >= 0 else -1
        for i, s in enumerate(spans):
            if s is None:
                self.finger_flag[i] = "NO-DATA"
            elif abs(s) < MIN_SPAN_V:
                self.finger_flag[i] = "NO-RESP"
            elif (1 if s > 0 else -1) != majority:
                self.finger_flag[i] = "REVERSED?"
            else:
                self.finger_flag[i] = ""

    # --- calibration capture -----------------------------------------------
    def _begin_capture(self, mode, duration, settle):
        self.recording = False
        self.cal_mode = mode
        self.cal_start_t = time.monotonic()
        self.cal_duration = duration
        self.cal_settle_s = settle
        self.cal_samples = [[] for _ in range(5)]

    def start_cal_open(self, auto_chain_closed=False):
        with self.lock:
            self._begin_capture("open", 1.5, 0.2)
            self.cal_auto_next = auto_chain_closed
            self.status_msg = "STEP 1: hold hand FLAT & OPEN, still..."

    def start_cal_closed(self):
        with self.lock:
            if all(o is None for o in self.v_open):
                self.status_msg = "Do Step 1 (OPEN) first."
                return
            self._begin_capture("closed", 2.0, 0.4)
            self.cal_auto_next = False
            self.status_msg = "STEP 2: hold a TIGHT FIST + thumb tucked, still..."

    def _finish_capture_locked(self):
        mode = self.cal_mode
        self.cal_mode = None
        if all(len(s) < 5 for s in self.cal_samples):
            self.status_msg = f"Capture {mode.upper()} failed: no valid samples. Is the board streaming?"
            return
        if mode == "open":
            # fingers with no valid samples (rail/disconnect) get None and stay at 0.00
            self.v_open = [trimmed_mean(s, 0.25, 0.75) if len(s) >= 5 else None for s in self.cal_samples]
            self.v_closed = [None] * 5          # never guess CLOSED from an old span
            self.cal_state = "open_only"
            self.finger_flag = ["" if o is not None else "NO-DATA" for o in self.v_open]
            if self.cal_auto_next:
                self._begin_capture("closed", 2.5, 0.6)
                self.status_msg = "OPEN set. NOW make a TIGHT FIST + tuck thumb and hold..."
            else:
                self.status_msg = "OPEN set (=0.00). Now make a tight fist and click Step 2."
        else:
            self.v_closed = [statistics.median(s) if len(s) >= 5 and o is not None else None
                             for s, o in zip(self.cal_samples, self.v_open)]
            self.cal_state = "ok"
            self.cal_stamp = datetime.datetime.now().isoformat(timespec="seconds")
            self._validate_spans()
            self._save_calibration()
            bad = [f"{FINGER_NAMES[i]} {self.finger_flag[i]}" for i in range(5) if self.finger_flag[i]]
            spans = "  ".join("--" if o is None or c is None else f"{(o - c) * 1000:+.0f}"
                              for o, c in zip(self.v_open, self.v_closed))
            self.status_msg = (f"Calibrated. Spans mV: {spans}." +
                               (f"  PROBLEMS: {', '.join(bad)}" if bad else ""))

    # --- per-frame processing (reader thread) --------------------------------
    def _normalize(self, i, v):
        o, c = self.v_open[i], self.v_closed[i]
        if o is None or c is None or self.finger_flag[i] in ("NO-RESP", "NO-DATA"):
            return 0.0, 0.0
        u = (o - v) / (o - c)
        n = max(0.0, min(1.0, u))
        return (0.0 if n < 0.015 else n), u

    def _on_frame(self, fr: gio.Frame):
        raw_v, raw_adc = [], []
        for i in range(5):
            ch = self.fmap[i]
            v = fr.volts(ch)
            raw_v.append(v if v is not None else -1.0)
            raw_adc.append(int(round(raw_v[-1] / self.link.lsb_v(ch))) if v is not None else -1)

        now = time.monotonic()
        alpha = 1.0 - math.exp(-1.0 / (max(10, self.link.nominal_hz) * EMA_TAU_S))
        with self.lock:
            filt = []
            for i in range(5):
                self._med[i].append(raw_v[i])
                m = sorted(self._med[i])[len(self._med[i]) // 2]
                self._ema[i] = m if self._ema[i] is None else alpha * m + (1 - alpha) * self._ema[i]
                filt.append(self._ema[i])

            if self.cal_mode:
                el = now - self.cal_start_t
                if el >= self.cal_settle_s:
                    for i in range(5):
                        if gio.RAIL_LO_V <= raw_v[i] <= self.link.rail_hi_v(self.fmap[i]):
                            self.cal_samples[i].append(filt[i])
                if el >= self.cal_duration:
                    self._finish_capture_locked()

            faults = (fr.flags & 0x7) << 10
            flex, uncl = [], []
            for i in range(5):
                if not gio.RAIL_LO_V <= raw_v[i] <= self.link.rail_hi_v(self.fmap[i]):
                    faults |= 1 << i
                n, u = self._normalize(i, filt[i])
                if self.cal_state in ("ok", "stale") and (u < -0.25 or u > 1.25):
                    faults |= 1 << (5 + i)
                flex.append(n)
                uncl.append(u)
                self.plot_hist[i].append(n)

            frame = {"t_ms": fr.t_ms, "flex": flex, "flex_unclamped": uncl, "raw_adc": raw_adc,
                     "filt_v": filt, "raw_v": raw_v, "accel": fr.accel, "quat": fr.quat,
                     "sgam": fr.sgam, "faults": faults}
            self.last_frame = frame
            if self.recording:
                self.rec_frames.append(frame)
                self.rec_fault_union |= faults

    # --- recording -----------------------------------------------------------
    @staticmethod
    def clean_word(word):
        return "".join(c if (c.isalnum() or c in "-_") else "_" for c in word.strip()) or "sign"

    def start_recording(self, word):
        clean = self.clean_word(word)
        with self.lock:
            self.word = clean
            self.rec_frames = []
            self.rec_fault_union = 0
            self.recording = True
            self.status_msg = f"Recording '{clean}'... perform the sign, then press Space / Stop."

    def stop_and_save(self):
        with self.lock:
            if not self.recording:
                return
            self.recording = False
            frames = list(self.rec_frames)
            faults = self.rec_fault_union
            word = self.word
            v_open, v_closed = list(self.v_open), list(self.v_closed)
            cal_state = self.cal_state
            flags = list(self.finger_flag)

        if len(frames) < 2:
            with self.lock:
                self.status_msg = f"Discarded take: only {len(frames)} frame(s)."
            return

        word_dir = self.out_dir / word
        word_dir.mkdir(parents=True, exist_ok=True)
        idx = 1
        for p in word_dir.glob(f"{word}_*.csv"):
            tail = p.stem.split("_")[-1]
            if tail.isdigit():
                idx = max(idx, int(tail) + 1)
        csv_path = word_dir / f"{word}_{idx:03d}.csv"

        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["t_ms", "f0", "f1", "f2", "f3", "f4", "adc0", "adc1", "adc2", "adc3", "adc4",
                        "v0", "v1", "v2", "v3", "v4", "ax", "ay", "az", "qw", "qx", "qy", "qz", "sgam", "faults"])
            for fr in frames:
                w.writerow([fr["t_ms"]] + [f"{x:.4f}" for x in fr["flex"]] + [str(x) for x in fr["raw_adc"]]
                           + [f"{x:.5f}" for x in fr["raw_v"]] + [f"{x:.4f}" for x in fr["accel"]]
                           + [f"{x:.5f}" for x in fr["quat"]] + [fr["sgam"], fr["faults"]])

        dur = (frames[-1]["t_ms"] - frames[0]["t_ms"]) / 1000.0
        csv_path.with_suffix(".json").write_text(json.dumps({
            "word": word, "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "frames": len(frames), "duration_s": round(dur, 3), "calibration": cal_state,
            "map": [gio.CHANNEL_NAMES[c] for c in self.fmap],
            "v_open": v_open, "v_closed": v_closed, "finger_flag": flags, "fault_mask_union": faults,
        }, indent=2), encoding="utf-8")

        warns = []
        if dur > MAX_TAKE_S:
            warns.append(f"{dur:.1f}s > {MAX_TAKE_S:.0f}s")
        if faults & 0x1F:
            warns.append("disconnect/rail fault")
        if faults & 0x3E0:
            warns.append("drift outside calibration")
        if cal_state != "ok":
            warns.append(f"calibration {cal_state}")
        bad = [FINGER_NAMES[i].split()[1] for i in range(5) if flags[i]]
        if bad:
            warns.append("bad fingers: " + ",".join(bad))
        msg = (f"Saved {word}/{csv_path.name} ({len(frames)} frames, {dur:.2f}s)"
               + (f" [WARN: {'; '.join(warns)}]" if warns else ""))
        with self.lock:
            self.last_saved_path = csv_path
            self.status_msg = msg

    def delete_last_take(self):
        with self.lock:
            p, self.last_saved_path = self.last_saved_path, None
        if p and p.exists():
            p.unlink(missing_ok=True)
            p.with_suffix(".json").unlink(missing_ok=True)
            msg = f"Deleted {p.parent.name}/{p.name}"
        else:
            msg = "No recent take to delete."
        with self.lock:
            self.status_msg = msg

    def count_takes(self, word):
        clean = self.clean_word(word)
        d = self.out_dir / clean
        return len(list(d.glob(f"{clean}_*.csv"))) if d.exists() else 0


# ---------------------------------------------------------------------------
# Tkinter GUI
# ---------------------------------------------------------------------------
BG, CARD = "#0f172a", "#1e293b"


class GloveApp:
    def __init__(self, root, engine: GloveEngine):
        self.root, self.engine, self.link = root, engine, engine.link
        root.title(f"ASL Glove Visualizer & Sign Recorder ({self.link.port})")
        root.geometry("1060x740")
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._build_ui()
        root.bind("<space>", self._on_space)
        self.link.start()
        self._tick()

    def _btn(self, parent, text, cmd, bg="#0284c7", fg="white", bold=True):
        return tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg, relief="flat", padx=10, pady=5,
                         font=("Segoe UI", 9, "bold" if bold else "normal"))

    def _build_ui(self):
        top = tk.Frame(self.root, bg=BG)
        top.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(top, text="ASL Glove Live Visualizer & Recorder", bg=BG, fg="#38bdf8",
                 font=("Segoe UI", 14, "bold")).pack(side="left")
        self._btn(top, "Reset Board", self.link.reset_board, "#334155", "#e2e8f0", False).pack(side="right")
        self.conn_lbl = tk.Label(top, text="CONNECTING", bg="#334155", fg="#fbbf24",
                                 font=("Segoe UI", 9, "bold"), padx=10, pady=3)
        self.conn_lbl.pack(side="right", padx=6)
        self.info_lbl = tk.Label(self.root, text="", bg=BG, fg="#94a3b8", font=("Consolas", 9), anchor="w")
        self.info_lbl.pack(fill="x", padx=12)

        cal = tk.Frame(self.root, bg=CARD, padx=12, pady=10)
        cal.pack(fill="x", padx=12, pady=6)
        row = tk.Frame(cal, bg=CARD)
        row.pack(fill="x")
        self._btn(row, "1. Capture OPEN (flat, 1.5s)", lambda: self.engine.start_cal_open(False)).pack(side="left", padx=(0, 8))
        self._btn(row, "2. Capture CLOSED (fist, 2.0s)", self.engine.start_cal_closed).pack(side="left", padx=(0, 8))
        self._btn(row, "Auto 1->2", lambda: self.engine.start_cal_open(True), "#334155", "#e2e8f0", False).pack(side="left")
        self.cal_state_lbl = tk.Label(row, text="", bg=CARD, fg="#fbbf24", font=("Segoe UI", 9, "bold"))
        self.cal_state_lbl.pack(side="right")
        self.cal_prog = ttk.Progressbar(cal, mode="determinate", maximum=100)
        self.cal_prog.pack(fill="x", pady=(8, 0))

        flex = tk.Frame(self.root, bg=CARD, padx=12, pady=10)
        flex.pack(fill="x", padx=12, pady=(0, 6))
        self.rows = []
        for i in range(5):
            r = tk.Frame(flex, bg=CARD)
            r.pack(fill="x", pady=3)
            tk.Label(r, text=f"{FINGER_NAMES[i]} {gio.CHANNEL_NAMES[self.engine.fmap[i]]}", width=14, anchor="w",
                     bg=CARD, fg=FINGER_COLORS[i], font=("Consolas", 10, "bold")).pack(side="left")
            cv = tk.Canvas(r, width=230, height=20, bg=BG, highlightthickness=0)
            cv.pack(side="left", padx=(4, 8))
            rect = cv.create_rectangle(0, 0, 0, 20, fill=FINGER_COLORS[i], width=0)
            norm = tk.Label(r, text="", width=11, anchor="e", bg=CARD, fg="#f8fafc", font=("Consolas", 10, "bold"))
            norm.pack(side="left", padx=(0, 10))
            dbg = tk.Label(r, text="", anchor="w", bg=CARD, fg="#cbd5e1", font=("Consolas", 9))
            dbg.pack(side="left", fill="x", expand=True)
            flag = tk.Label(r, text="WAIT", width=11, bg="#334155", fg="#e2e8f0", font=("Consolas", 9, "bold"))
            flag.pack(side="right")
            self.rows.append((cv, rect, norm, dbg, flag))

        mid = tk.Frame(self.root, bg=BG)
        mid.pack(fill="both", expand=True, padx=12, pady=(0, 6))
        self.plot = tk.Canvas(mid, bg=CARD, highlightthickness=0)
        self.plot.pack(side="left", fill="both", expand=True, padx=(0, 8))
        self.imu_lbl = tk.Label(mid, text="", bg=CARD, fg="#e2e8f0", font=("Consolas", 9), justify="left",
                                anchor="nw", width=28, padx=10, pady=8)
        self.imu_lbl.pack(side="right", fill="y")

        rec = tk.Frame(self.root, bg=CARD, padx=12, pady=10)
        rec.pack(fill="x", padx=12, pady=(0, 10))
        rr = tk.Frame(rec, bg=CARD)
        rr.pack(fill="x")
        tk.Label(rr, text="Sign Word:", bg=CARD, fg="#e2e8f0", font=("Segoe UI", 10, "bold")).pack(side="left")
        self.word_var = tk.StringVar(value=self.engine.word)
        self.word_entry = tk.Entry(rr, textvariable=self.word_var, width=18, font=("Consolas", 11),
                                   bg=BG, fg="#f8fafc", insertbackground="white", relief="flat")
        self.word_entry.pack(side="left", padx=(6, 12), ipady=3)
        self.rec_btn = self._btn(rr, "START RECORDING (Space)", self._toggle_record, "#16a34a")
        self.rec_btn.pack(side="left", padx=(0, 10))
        self._btn(rr, "Delete Last Take", self.engine.delete_last_take, "#7f1d1d", "#fecaca", False).pack(side="left")
        self._btn(rr, "Open Recordings Folder", self._open_folder, "#334155", "#e2e8f0", False).pack(side="right")
        self.rec_info = tk.Label(rec, text="", bg=CARD, fg="#94a3b8", font=("Consolas", 9), anchor="w")
        self.rec_info.pack(fill="x", pady=(6, 2))
        self.status_lbl = tk.Label(rec, text="", bg=BG, fg="#38bdf8", font=("Segoe UI", 9), anchor="w", padx=8, pady=4)
        self.status_lbl.pack(fill="x")

    def _on_space(self, _evt):
        if self.root.focus_get() == self.word_entry:
            return None
        self._toggle_record()
        return "break"

    def _toggle_record(self):
        self.root.focus_set()
        if self.engine.recording:
            self.engine.stop_and_save()
        else:
            self.engine.start_recording(self.word_var.get())

    def _open_folder(self):
        self.engine.out_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(self.engine.out_dir.resolve()))

    def _on_close(self):
        self.link.stop()
        self.root.destroy()

    def _tick(self):
        E, L = self.engine, self.link
        now = time.monotonic()
        with E.lock:
            fr = E.last_frame
            v_open, v_closed = list(E.v_open), list(E.v_closed)
            state, stamp, flags = E.cal_state, E.cal_stamp, list(E.finger_flag)
            cal_mode, cal_el, cal_dur = E.cal_mode, now - E.cal_start_t, E.cal_duration
            rec, rec_n, msg = E.recording, len(E.rec_frames), E.status_msg
            plots = [list(h) for h in E.plot_hist]
        hz = L.rate_hz()
        last = L.last
        live = L.connected and last is not None and now - last.host_t < 1.0

        if live:
            self.conn_lbl.config(text=f"LIVE {hz:.0f} Hz", bg="#14532d", fg="#4ade80")
        elif L.connected:
            self.conn_lbl.config(text="NO DATA", bg="#713f12", fg="#fde047")
        else:
            self.conn_lbl.config(text="DISCONNECTED", bg="#7f1d1d", fg="#fca5a5")
        self.info_lbl.config(text=f"{L.port} | {hz:4.1f} Hz | ADCs {L.chip_summary()} | dropped {L.dropped}"
                                  + (f" | {L.error}" if L.error else ""))

        if cal_mode:
            self.cal_prog["value"] = min(100.0, 100.0 * cal_el / max(0.1, cal_dur))
            self.cal_state_lbl.config(text=f"CAPTURING {cal_mode.upper()}... {max(0, cal_dur - cal_el):.1f}s", fg="#fbbf24")
        else:
            txt, col, pv = {
                "ok": (f"CALIBRATED {stamp[11:16]}", "#4ade80", 100),
                "stale": (f"STALE (saved {stamp}) - re-capture", "#fbbf24", 100),
                "open_only": ("OPEN SET - NEED STEP 2", "#fbbf24", 50),
                "none": ("NOT CALIBRATED", "#fbbf24", 0),
            }[state]
            self.cal_state_lbl.config(text=txt, fg=col)
            self.cal_prog["value"] = pv

        if fr is not None:
            for i in range(5):
                cv, rect, norm, dbg, flag = self.rows[i]
                val = fr["flex"][i]
                cv.coords(rect, 0, 0, int(val * 230), 20)
                norm.config(text=f"{val:4.2f} ({val * 100:3.0f}%)")
                o, c = v_open[i], v_closed[i]
                span = f"{(o - c) * 1000:+5.0f}mV" if (o is not None and c is not None) else "   --  "
                dbg.config(text=(f"{fr['raw_v'][i]:6.3f}V ({fr['raw_adc'][i]:5d})  "
                                 f"open {'--' if o is None else f'{o:.3f}'}  "
                                 f"closed {'--' if c is None else f'{c:.3f}'}  span {span}"))
                F = fr["faults"]
                if F & (1 << i):
                    flag.config(text="DISC/RAIL", bg="#7f1d1d", fg="#fecaca")
                elif flags[i]:
                    flag.config(text=flags[i], bg="#7f1d1d", fg="#fecaca")
                elif F & (1 << (5 + i)):
                    flag.config(text="DRIFT", bg="#713f12", fg="#fef08a")
                elif state == "stale":
                    flag.config(text="STALE CAL", bg="#713f12", fg="#fef08a")
                else:
                    flag.config(text="OK", bg="#14532d", fg="#86efac")
            ax, ay, az = fr["accel"]
            qw, qx, qy, qz = fr["quat"]
            bno = "BNO055 NOT FOUND" if fr["faults"] & (1 << 12) else f"BNO055 OK  SGAM={fr['sgam']}"
            self.imu_lbl.config(text=f"{bno}\n\nAccel m/s^2\n  x={ax:+6.2f}\n  y={ay:+6.2f}\n  z={az:+6.2f}\n\n"
                                     f"Quat\n  w={qw:+.3f} x={qx:+.3f}\n  y={qy:+.3f} z={qz:+.3f}")

        self._draw_plot(plots)
        word = self.word_var.get().strip() or "sign"
        takes = E.count_takes(word)
        if rec:
            dur = rec_n / hz if hz > 1 else 0.0
            self.rec_btn.config(text=f"STOP & SAVE ({rec_n} frames)", bg="#dc2626")
            self.rec_info.config(text=f"RECORDING '{word}': {dur:.2f} s / {MAX_TAKE_S:.0f} s ({rec_n} frames)"
                                      + ("  [TOO LONG!]" if dur > MAX_TAKE_S else "") + f" | saved takes: {takes}",
                                 fg="#fca5a5")
        else:
            self.rec_btn.config(text="START RECORDING (Space)", bg="#16a34a")
            self.rec_info.config(text=f"Word '{word}' | saved takes: {takes} | {E.out_dir.resolve()}", fg="#94a3b8")
        self.status_lbl.config(text=msg)
        self.root.after(40, self._tick)

    def _draw_plot(self, plots):
        c = self.plot
        c.delete("all")
        w, h = max(200, c.winfo_width()), max(100, c.winfo_height())
        for frac, label in ((0.0, "1.0"), (0.5, "0.5"), (1.0, "0.0")):
            y = 10 + frac * (h - 20)
            c.create_line(0, y, w, y, fill="#334155", dash=(2, 4))
            c.create_text(4, y, text=label, fill="#64748b", anchor="w", font=("Consolas", 8))
        step = (w - 28) / (PLOT_N - 1)
        for i, s in enumerate(plots):
            if len(s) < 2:
                continue
            x0 = 24 + (PLOT_N - len(s)) * step
            pts = []
            stride = max(1, len(s) // 600)                 # draw at most ~600 points per line
            for k in list(range(0, len(s), stride)) + [len(s) - 1]:
                pts += [x0 + k * step, (h - 10) - s[k] * (h - 20)]
            c.create_line(*pts, fill=FINGER_COLORS[i], width=2)


def main():
    ap = argparse.ArgumentParser(description="ASL glove visualizer, calibrator & sign recorder")
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parent.parent / "data" / "recordings"))
    ap.add_argument("--map", default=",".join(gio.CHANNEL_NAMES[c] for c in gio.DEFAULT_MAP),
                    help="ADC input for thumb,index,middle,ring,pinky (default B0,A1,A0,A2,A3)")
    args = ap.parse_args()
    link = gio.GloveLink(args.port, args.baud)
    engine = GloveEngine(link, gio.parse_map(args.map), pathlib.Path(args.out),
                         pathlib.Path(__file__).resolve().parent / "last_calibration.json")
    root = tk.Tk()
    GloveApp(root, engine)
    root.mainloop()


if __name__ == "__main__":
    main()
