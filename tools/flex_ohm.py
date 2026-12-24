#!/usr/bin/env python3
"""
Shows the RESISTANCE of the flex sensors live (over USB).

    python flex_ohm.py --port COM6
    python flex_ohm.py --rb 214                 # bottom resistor (measured between INx-1 and GND)
    (per-finger calibration is done in the window: "True Ω" + "Calibrate")

Screen (same layout as flex_diag.py): raw mV plot at the top, resistance (Ω) plot of the same fingers BELOW it,
a per-finger table at the bottom.

Circuit (every finger, R_Pins / pogo pin schematic):

    +3V3 ──[ R_flex (glove thread) ]──┬──[ R_bottom: R9 / R11 / R13 / R15 / R17 ]── GND
            (pogo pin 1)      (INx-1) │
                                      └──[ R_series: R8 / R10 / R12 / R14 / R16 ]──┬── ADC input (INx)
                                                                                   └──[ 1 µF ]── GND

At DC no current flows through the capacitor or the ADC input, so the ADC sees the same voltage as node INx-1:

    V = Vcc · R_bottom / (R_flex + R_bottom)      =>      R_flex = R_bottom · (Vcc − V) / V

R_series does not affect the result (it only adds a delay/smoothing of R_series·C).
If R_bottom is unknown, it can be found from one finger resistance measured with a multimeter:

    R_bottom = R_ref · V_ref / (Vcc − V_ref)

Optional ADC load correction (--zin): the finite impedance of the ADC input forms a small divider with R_series;
if --zin and --rs are given, it is corrected as V_node = V_adc · (Zin + Rs) / Zin. Default: off.

PER-FINGER CALIBRATION (v2)
Measurements showed an extra resistance / voltage drop in the circuit that the multimeter does not see (pogo pin contact,
shared 3V3 path...). So a general model is used for every finger:

    V = Ve · R_bottom / (R_flex + R_extra + R_bottom)      =>      R_flex = A / V − B
    A = Ve · R_bottom  (default Vcc · R_bottom),   B = R_bottom + R_extra  (default R_bottom)

Type the multimeter value into the "True Ω" box in the table and press "Calibrate": it is paired with that finger's average
voltage over the last 1 s. 1 point: B is found (A = Vcc·R_bottom). 2nd point at a different bend: both A and B are found
(R_bottom and Vcc need not be known). The calibration is saved to flex_ohm_config.json.
"""

import argparse
import json
import math
import pathlib
import statistics as st
import threading
import time
import tkinter as tk
from tkinter import ttk

import glove_io as gio

BG, CARD, FG, MUTED = "#0f172a", "#1e293b", "#e2e8f0", "#94a3b8"
FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
FINGER_KEYS = {"thumb": 0, "index": 1, "middle": 2, "ring": 3, "pinky": 4}
WINDOW_S = 6.0
CONFIG = pathlib.Path(__file__).resolve().parent / "flex_ohm_config.json"
E24 = [1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8,
       7.5, 8.2, 9.1]


def nearest_e24(r):
    if not r or r <= 0:
        return None
    dec = 10 ** math.floor(math.log10(r))
    return min((m * dec for m in E24 + [10.0]), key=lambda x: abs(math.log(x / r)))


def fmt_ohm(r):
    if r is None:
        return "--"
    if math.isinf(r):
        return "OPEN"
    if r >= 1e6:
        return f"{r / 1e6:.2f} MΩ"
    if r >= 1e4:
        return f"{r / 1e3:.1f} kΩ"
    return f"{r:.1f} Ω"


class Divider:
    """Voltage -> resistance. Per finger R = A/V − B (see the module description)."""

    def __init__(self, vcc=3.3, rb=214.0, rs=None, zin=None):
        self.vcc, self.rb, self.rs, self.zin = vcc, rb, rs, zin
        self.points = [[] for _ in range(5)]     # per finger [(V_node, R_true), ...], at most 2
        self.ab = [None] * 5                     # per finger (A, B); None = default

    def node_v(self, v_adc):
        if self.zin and self.rs:
            return v_adc * (self.zin + self.rs) / self.zin
        return v_adc

    def params(self, f):
        if self.ab[f] is not None:
            return self.ab[f]
        if self.rb is None:
            return None
        return self.vcc * self.rb, self.rb

    def r_flex(self, f, v_adc):
        """None = no parameters, inf = open circuit (V≈0), 0 = short circuit / out of range."""
        p = self.params(f)
        if p is None or v_adc is None:
            return None
        v = self.node_v(v_adc)
        if v <= 0.005:
            return math.inf
        r = p[0] / v - p[1]
        return max(0.0, r)

    def add_point(self, f, v_adc, r_true):
        v = self.node_v(v_adc)
        if not 0.005 < v < self.vcc:
            raise ValueError(f"invalid voltage ({v:.3f} V)")
        pts = [q for q in self.points[f] if abs(q[1] - r_true) > 15]   # do not store the same pose twice
        pts.append((v, r_true))
        self.points[f] = pts[-2:]
        self._fit(f)

    def clear(self, f):
        self.points[f] = []
        self.ab[f] = None

    def _fit(self, f):
        pts = self.points[f]
        if len(pts) == 2 and abs(1 / pts[0][0] - 1 / pts[1][0]) > 1e-4:
            (v1, r1), (v2, r2) = pts
            a = (r1 - r2) / (1 / v1 - 1 / v2)
            if a > 0:
                self.ab[f] = (a, a / v1 - r1)
                return
            pts = pts[-1:]
            self.points[f] = pts
        if pts and self.rb is not None:
            v, r = pts[-1]
            a = self.vcc * self.rb
            self.ab[f] = (a, a / v - r)

    def describe(self, f):
        p = self.params(f)
        if p is None:
            return "--"
        a, b = p
        n = len(self.points[f])
        if n == 0:
            return "default"
        if n == 1:
            return f"1 point, extra {b - self.rb:+.0f} Ω" if self.rb else "1 point"
        ve = a / self.rb if self.rb else float("nan")
        return f"2 points, Ve·R_bottom={a:.0f}, B={b:.0f} Ω" + (f" (Ve≈{ve:.2f} V)" if self.rb else "")

    def to_json(self):
        return {"vcc": self.vcc, "rb": self.rb, "points": self.points}

    def load_json(self, d):
        self.vcc = float(d.get("vcc", self.vcc))
        if d.get("rb") is not None:
            self.rb = float(d["rb"])
        for f, pts in enumerate(d.get("points", [[]] * 5)[:5]):
            self.points[f] = [tuple(map(float, q)) for q in pts][-2:]
            self.ab[f] = None
            self._fit(f)


class OhmApp:
    def __init__(self, root, link: gio.GloveLink, fmap, div: Divider):
        self.root, self.link, self.fmap, self.div = root, link, fmap, div
        self.lock = threading.Lock()
        self.live = [[] for _ in range(8)]          # (board_t, mV)
        link.add_listener(self._on_frame)

        root.title(f"Flex resistance ({link.port})")
        root.geometry("1120x900")
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self._close)
        self._build()
        link.start()
        self._tick()

    # ---- data (reader thread) ----
    def _on_frame(self, fr: gio.Frame):
        with self.lock:
            for ch in range(8):
                u = fr.uv[ch]
                if u is not None:
                    self.live[ch].append((fr.board_t, u / 1000.0))
                    if len(self.live[ch]) > 2000:
                        del self.live[ch][:300]

    def _series(self, now):
        with self.lock:
            return [[(t, v) for t, v in self.live[self.fmap[f]] if now - t <= WINDOW_S] for f in range(5)]

    # ---- interface ----
    def _build(self):
        top = tk.Frame(self.root, bg=BG)
        top.pack(fill="x", padx=12, pady=(10, 2))
        tk.Label(top, text="Flex resistance (Ω)", bg=BG, fg="#38bdf8", font=("Segoe UI", 15, "bold")).pack(side="left")
        tk.Button(top, text="Reset board", command=self.link.reset_board, bg="#334155", fg=FG,
                  relief="flat", padx=8, takefocus=0).pack(side="right")
        self.status = tk.Label(self.root, text="connecting...", bg=BG, fg=MUTED, font=("Consolas", 9), anchor="w")
        self.status.pack(fill="x", padx=12)

        # Settings: Vcc, R_bottom, reference
        cfg = tk.Frame(self.root, bg=CARD, padx=10, pady=6)
        cfg.pack(fill="x", padx=12, pady=4)
        lbl = dict(bg=CARD, fg=MUTED, font=("Segoe UI", 9))
        ent = dict(width=8, bg="#0b1220", fg=FG, insertbackground=FG, relief="flat", font=("Consolas", 10))
        btn = dict(bg="#0284c7", fg="white", relief="flat", padx=8, takefocus=0)
        tk.Label(cfg, text="Vcc (V)", **lbl).pack(side="left")
        self.vcc_var = tk.StringVar(value=f"{self.div.vcc:g}")
        tk.Entry(cfg, textvariable=self.vcc_var, **ent).pack(side="left", padx=(4, 14))
        tk.Label(cfg, text="R_bottom (Ω)", **lbl).pack(side="left")
        self.rb_var = tk.StringVar(value="" if self.div.rb is None else f"{self.div.rb:.1f}")
        tk.Entry(cfg, textvariable=self.rb_var, **ent).pack(side="left", padx=4)
        tk.Button(cfg, text="Apply", command=self._apply_manual, **btn).pack(side="left", padx=(2, 20))
        tk.Button(cfg, text="Clear all calibration", command=self._clear_all, bg="#7f1d1d", fg="#fecaca",
                  relief="flat", padx=8, takefocus=0).pack(side="right")
        self.rb_info = tk.Label(self.root, text="", bg=BG, fg=MUTED, font=("Consolas", 9), anchor="w")
        self.rb_info.pack(fill="x", padx=12)

        tk.Label(self.root, text="Raw voltage (mV)", bg=BG, fg=MUTED, font=("Segoe UI", 9, "bold"),
                 anchor="w").pack(fill="x", padx=12, pady=(6, 0))
        self.mv_cv = tk.Canvas(self.root, bg=CARD, height=240, highlightthickness=0)
        self.mv_cv.pack(fill="x", padx=12, pady=(2, 4))
        tk.Label(self.root, text="Resistance (Ω)  —  R_flex = R_bottom · (Vcc − V) / V", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x", padx=12, pady=(6, 0))
        self.ohm_cv = tk.Canvas(self.root, bg=CARD, height=240, highlightthickness=0)
        self.ohm_cv.pack(fill="x", padx=12, pady=(2, 4))

        # Table
        tbl = tk.Frame(self.root, bg=CARD, padx=10, pady=8)
        tbl.pack(fill="x", padx=12, pady=6)
        heads = ["Finger", "Input", "V", "R_flex", "6 s min", "6 s max", "Δ", "Status", "True Ω", "", "", "Model"]
        for j, h in enumerate(heads):
            tk.Label(tbl, text=h, bg=CARD, fg=MUTED, font=("Segoe UI", 9, "bold")).grid(row=0, column=j, sticky="w", padx=6)
        self.cells, self.true_vars = [], []
        for f in range(5):
            row = []
            for j in range(8):
                l = tk.Label(tbl, text="", bg=CARD, fg=gio.FINGER_COLORS[f] if j == 0 else FG,
                             font=("Consolas", 11, "bold" if j == 3 else "normal"))
                l.grid(row=f + 1, column=j, sticky="w", padx=6, pady=1)
                row.append(l)
            row[0].config(text=FINGERS[f])
            row[1].config(text=gio.CHANNEL_NAMES[self.fmap[f]])
            tv = tk.StringVar()
            tk.Entry(tbl, textvariable=tv, width=7, bg="#0b1220", fg=FG, insertbackground=FG, relief="flat",
                     font=("Consolas", 10)).grid(row=f + 1, column=8, padx=4)
            tk.Button(tbl, text="Calibrate", command=lambda f=f: self._calibrate(f), bg="#16a34a", fg="white",
                      relief="flat", padx=6, takefocus=0).grid(row=f + 1, column=9, padx=2)
            tk.Button(tbl, text="Clear", command=lambda f=f: self._clear(f), bg="#334155", fg=FG,
                      relief="flat", padx=6, takefocus=0).grid(row=f + 1, column=10, padx=2)
            ml = tk.Label(tbl, text="", bg=CARD, fg=MUTED, font=("Consolas", 9))
            ml.grid(row=f + 1, column=11, sticky="w", padx=6)
            row.append(ml)
            self.cells.append(row)
            self.true_vars.append(tv)
        tk.Label(self.root, text="Calibration: type the finger's multimeter value into 'True Ω', hold the same pose, press 'Calibrate'. "
                                 "For a more accurate result, also measure the same finger bent and press 'Calibrate' again.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 9), anchor="w", justify="left").pack(fill="x", padx=12)

    def _save(self):
        try:
            CONFIG.write_text(json.dumps(dict(self.div.to_json(), time=time.strftime("%Y-%m-%d %H:%M:%S")),
                                         indent=2), encoding="utf-8")
        except OSError:
            pass

    def _show_rb(self, how):
        self.rb_var.set("" if self.div.rb is None else f"{self.div.rb:.1f}")
        self.rb_info.config(text=f"R_bottom = {self.div.rb:.1f} Ω, Vcc = {self.div.vcc:g} V ({how})", fg="#4ade80")

    def _read_vcc(self):
        try:
            self.div.vcc = float(self.vcc_var.get().replace(",", "."))
        except ValueError:
            self.vcc_var.set(f"{self.div.vcc:g}")

    def _apply_manual(self):
        self._read_vcc()
        try:
            rb = float(self.rb_var.get().replace(",", "."))
            if rb <= 0:
                raise ValueError
            self.div.rb = rb
            for f in range(5):
                self.div._fit(f)
            self._save()
            self._show_rb("entered by hand")
        except ValueError:
            self.rb_info.config(text="R_bottom must be a number (Ω)", fg="#f87171")

    def _calibrate(self, f):
        self._read_vcc()
        try:
            r_true = float(self.true_vars[f].get().replace(",", "."))
            if r_true <= 0:
                raise ValueError("the true resistance must be positive")
            now = time.monotonic()
            pts = [v for t, v in self._series(now)[f] if now - t <= 1.0]
            if len(pts) < 10:
                raise ValueError("not enough data from this finger in the last 1 s")
            v = st.mean(pts) / 1000.0
            self.div.add_point(f, v, r_true)
            self._save()
            self.rb_info.config(text=f"{FINGERS[f]}: {r_true:g} Ω ↔ {v:.4f} V saved ({len(pts)} samples). "
                                     f"{self.div.describe(f)}", fg="#4ade80")
            self.true_vars[f].set("")
        except ValueError as exc:
            self.rb_info.config(text=f"{FINGERS[f]} could not be calibrated: {exc}", fg="#f87171")

    def _clear(self, f):
        self.div.clear(f)
        self._save()

    def _clear_all(self):
        for f in range(5):
            self.div.clear(f)
        self._save()

    # ---- drawing ----
    def _draw(self, cv, series, now, unit, minspan, fmt):
        cv.delete("all")
        w = max(400, cv.winfo_width())
        h = int(cv.cget("height"))
        vals = [v for s in series for _, v in s if v is not None and math.isfinite(v)]
        if not vals:
            msg = "waiting for data..." if unit == "mV" else "R_bottom not entered or no data"
            cv.create_text(w / 2, h / 2, text=msg, fill=MUTED, font=("Segoe UI", 11))
            return
        lo_d, hi_d = min(vals), max(vals)
        pad = max(minspan * 0.2, 0.08 * (hi_d - lo_d))
        lo, hi = lo_d - pad, hi_d + pad
        if hi - lo < minspan:
            mid = (hi + lo) / 2
            lo, hi = mid - minspan / 2, mid + minspan / 2
        x0, x1, y0, y1 = 70, w - 200, 10, h - 24

        def ymap(v):
            return y1 - (v - lo) / (hi - lo) * (y1 - y0)
        raw_step = (hi - lo) / 5
        mag = 10 ** int(f"{raw_step:e}".split("e")[1])
        step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw_step)
        g = (int(lo / step) + 1) * step
        while g < hi:
            y = ymap(g)
            cv.create_line(x0, y, x1, y, fill="#334155", dash=(2, 4))
            cv.create_text(x0 - 6, y, text=f"{g:.0f}", anchor="e", fill=MUTED, font=("Consolas", 9))
            g += step
        cv.create_text(8, y0, text=unit, anchor="nw", fill=MUTED, font=("Consolas", 9))
        for sec in range(0, int(WINDOW_S) + 1):
            x = x1 - sec / WINDOW_S * (x1 - x0)
            cv.create_text(x, y1 + 11, text=f"-{sec}s" if sec else "now", fill=MUTED, font=("Consolas", 8))
        for f, pts in enumerate(series):
            pts = [(t, v) for t, v in pts if v is not None and math.isfinite(v)]
            if len(pts) >= 2:
                stride = max(1, len(pts) // 900)
                coords = []
                for t, v in pts[::stride] + [pts[-1]]:
                    coords += [x1 - (now - t) / WINDOW_S * (x1 - x0), min(y1, max(y0, ymap(v)))]
                cv.create_line(*coords, fill=gio.FINGER_COLORS[f], width=2)
            ly = y0 + 8 + f * 22
            cv.create_rectangle(x1 + 12, ly - 5, x1 + 22, ly + 5, fill=gio.FINGER_COLORS[f], width=0)
            last = fmt(pts[-1][1]) if pts else "--"
            cv.create_text(x1 + 28, ly, anchor="w", fill=FG, font=("Consolas", 9), text=f"{FINGERS[f]:9} {last}")

    def _tick(self):
        try:
            self._tick_body()
        finally:
            self.root.after(60, self._tick)

    def _tick_body(self):
        now = time.monotonic()
        mv = self._series(now)
        ohm = [[(t, self.div.r_flex(f, v / 1000.0)) for t, v in s] for f, s in enumerate(mv)]
        L = self.link
        self.status.config(text=f"{L.port} | {'connected' if L.connected else 'not connected'} | {L.rate_hz():.0f} Hz | "
                                f"ADC {L.chip_summary()} | lost {L.dropped}" + (f" | {L.error}" if L.error else ""))

        self._draw(self.mv_cv, mv, now, "mV", 50, lambda v: f"{v:7.1f} mV")
        self._draw(self.ohm_cv, ohm, now, "Ω", 20, fmt_ohm)
        for f in range(5):
            c = self.cells[f]
            if not mv[f]:
                for j in range(2, 8):
                    c[j].config(text="--")
                continue
            v = mv[f][-1][1] / 1000.0
            r = self.div.r_flex(f, v)
            fin = [x for _, x in ohm[f] if x is not None and math.isfinite(x)]
            c[2].config(text=f"{v:.4f} V")
            c[3].config(text=fmt_ohm(r))
            c[4].config(text=fmt_ohm(min(fin)) if fin else "--")
            c[5].config(text=fmt_ohm(max(fin)) if fin else "--")
            c[6].config(text=(f"{max(fin) - min(fin):.1f} Ω" if fin else "--"))
            if r is None:
                c[7].config(text="no R_bottom", fg="#fbbf24")
            elif math.isinf(r):
                c[7].config(text="OPEN CIRCUIT (V≈0)", fg="#f87171")
            elif r == 0.0:
                c[7].config(text="SHORT / OUT OF RANGE", fg="#f87171")
            else:
                c[7].config(text="OK" if self.div.points[f] else "not calibrated", fg="#4ade80" if self.div.points[f] else "#fbbf24")
            c[8].config(text=self.div.describe(f))

    def _close(self):
        self.link.stop()
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(description="Flex sensor resistance (Ω), live")
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--map", default=",".join(gio.CHANNEL_NAMES[c] for c in gio.DEFAULT_MAP),
                    help="ADC input for thumb,index,middle,ring,pinky (default B0,A1,A0,A2,A3)")
    ap.add_argument("--vcc", type=float, default=3.3, help="divider supply voltage (V)")
    ap.add_argument("--rb", type=float, help="bottom resistor R9/R11/... (Ω); default: the saved value, otherwise 214")
    ap.add_argument("--rs", type=float, help="series resistor R8/R10/... (Ω), only together with --zin")
    ap.add_argument("--zin", type=float, help="ADC input impedance (Ω), for load correction (e.g. 6e6)")
    args = ap.parse_args()

    div = Divider(args.vcc, 214.0, args.rs, args.zin)
    how = "default: INx-1–GND measurement"
    if CONFIG.exists():
        try:
            div.load_json(json.loads(CONFIG.read_text(encoding="utf-8")))
            how = f"saved ({CONFIG.name})"
        except (ValueError, KeyError, OSError, TypeError):
            pass
    if args.rb is not None:
        div.rb = args.rb
        for f in range(5):
            div._fit(f)
        how = "argument"

    root = tk.Tk()
    app = OhmApp(root, gio.GloveLink(args.port, args.baud), gio.parse_map(args.map), div)
    app._show_rb(how)
    root.mainloop()


if __name__ == "__main__":
    main()
