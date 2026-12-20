#!/usr/bin/env python3
"""
Yönlendirmeli işaret kaydı (model verisi). Bir "takış" = eldiveni bir kez takıp yapılan kayıt oturumu.

    python sign_session.py --port COM6                 # kayıt: <repo>/data/sessions/<kişi>_<zaman>/
    python sign_session.py --demo                      # eldivensiz deneme (sahte veri, data/sessions_demo/)
    python sign_session.py --summary data/sessions/furkan_20261219_170000   # oturum özeti

Akış (ekran tek komut verir, kullanıcı Space'e basar):
  1. Kalibrasyon, 3 tur: "Elini AÇ" -> Space -> 3 s kayıt ; "YUMRUK yap" -> Space -> 3 s kayıt.
  2. Kelimeler: her turda listedeki her kelime bir kez, karışık sırayla. Space -> 0,5 s bekle -> "HELLO yap!"
     -> toplam 3 s kayıt (sabit kare sayısı). Backspace = son kaydı sil, aynı kelimeyi tekrar al.
  3. Bitirirken 1 tur son kalibrasyon (takış içindeki kaymayı ölçmek için).

Kayda yalnızca HAM değerler gider (filtre, kırpma, normalizasyon yok):
  calib.csv            phase,round + kare sütunları (her kalibrasyon tutuşu)
  trials/NNN_WORD.csv  kare sütunları: seq,t_ms,v0..v4 (başparmak..serçe, volt),ax,ay,az,qw,qx,qy,qz,sgam,flags
  trials.csv           trial,round,word,file,frames,cue_frame,rail,flags_or
  session.json         kişi, el, firmware INFO, eşleme, aralıklar, kalibrasyon medyanları (bilgi amaçlı)
cue_frame = "yap" komutunun ekranda göründüğü kare. flags = firmware bayrakları (bit5 tam skala).
"""

import argparse
import csv
import datetime
import json
import math
import pathlib
import random
import statistics
import threading
import time
import tkinter as tk

import glove_io as gio

REPO = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_WORDS = ["HELLO", "THANK_YOU", "PLEASE", "SORRY", "YES", "NO", "WHERE",
                 "WATER", "EAT", "DRINK", "MILK", "I_LOVE_YOU", "REST"]
FINGERS_TR = ["Başparmak", "İşaret", "Orta", "Yüzük", "Serçe"]
CAL_HOLD_S = 3.0        # kalibrasyon tutuşu
CAL_USE_S = 1.5         # tutuşun son 1,5 s'si kullanılır (ilk kısım oturma)
CAL_ROUNDS = 3
PRE_S = 0.5             # Space'ten sonra "yap" komutuna kadar
TRIAL_S = 3.0           # toplam kayıt (PRE_S dahil)
FRAME_COLS = ["seq", "t_ms", "v0", "v1", "v2", "v3", "v4", "ax", "ay", "az", "qw", "qx", "qy", "qz", "sgam", "flags"]
POSE_TEXT = {
    "open": "Elini AÇ: masada dümdüz, parmaklar birleşik.",
    "fist": "YUMRUK yap: başparmak işaret ve orta parmağın üstünde.",
}


def word_label(w):
    return "DİNLENME (işaret yapma, elini serbest bırak)" if w == "REST" else w.replace("_", " ")


# ---------------------------------------------------------------------------
# Demo: sahte eldiven (eldivensiz deneme için)
# ---------------------------------------------------------------------------
class DemoLink:
    """GloveLink'in kullanılan kısmı; 125 Hz'de sahte kare üretir. Kayıtlar data/sessions_demo/ altına gider."""

    def __init__(self):
        self.port, self.connected, self.error = "DEMO", False, ""
        self.nominal_hz, self.fs_v, self.fs_v_b, self.fw = 125, 2.048, 4.096, "4"
        self.chips = {"A": "ADS1015", "B": "ADS1115"}
        self.info = "INFO,fw=4,adcA=0x48:ADS1015,adcB=0x49:ADS1115,bno=1,bnoAddr=0x29,rateHz=125,fsV=2.048,fsVB=4.096"
        self.last, self.dropped, self._listeners, self.running = None, 0, [], False
        self.bend = 0.0           # 0 = açık, 1 = yumruk (demo arayüzü değiştirir)

    def add_listener(self, fn):
        self._listeners.append(fn)

    def start(self):
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self.running = False

    def rate_hz(self):
        return 125.0 if self.connected else 0.0

    def full_scale_v(self, ch):
        return self.fs_v_b if ch >= 4 else self.fs_v

    def rail_hi_v(self, ch):
        return self.full_scale_v(ch) - gio.RAIL_MARGIN_V

    def _run(self):
        open_v = {4: 1.95, 1: 1.54, 0: 1.52, 2: 1.58, 3: 1.69}
        step_v = {4: 0.11, 1: 0.15, 0: 0.26, 2: 0.17, 3: 0.13}
        seq, t0 = 0, time.monotonic()
        self.connected = True
        while self.running:
            t = seq / 125.0
            b = self.bend
            uv = [-999999] * 8
            for ch in open_v:
                v = open_v[ch] - step_v[ch] * b + 0.002 * math.sin(7 * t + ch) + random.gauss(0, 0.002)
                uv[ch] = int(round(v * 1e6 / (125 if ch >= 4 else 1000))) * (125 if ch >= 4 else 1000)
            fr = gio.Frame(seq=seq, t_ms=int(t * 1000), uv=[None if u == -999999 else u for u in uv],
                           accel=[0.1 * math.sin(t), 0.0, 0.05], quat=[1.0, 0.0, 0.0, 0.0],
                           sgam="3333", flags=0, busy_us=3000)
            self.last = fr
            for fn in self._listeners:
                fn(fr)
            seq += 1
            delay = t0 + seq / 125.0 - time.monotonic()
            if delay > 0:
                time.sleep(delay)


# ---------------------------------------------------------------------------
# Oturum motoru (arayüzden bağımsız; demo ile test edilebilir)
# ---------------------------------------------------------------------------
class SessionEngine:
    def __init__(self, link, fmap, out_root: pathlib.Path):
        self.link, self.fmap, self.out_root = link, fmap, out_root
        self.lock = threading.Lock()
        self.state = "setup"        # setup | cal_wait | cal_rec | trial_wait | trial_rec | done
        self.dir = None
        self.person = ""
        self.words, self.reps = list(DEFAULT_WORDS), 15
        self.queue = []             # [(round, word)]
        self.trial_i = 0            # index into queue
        self.cal_steps, self.cal_i = [], 0
        self.cal_values = {}        # (phase, round) -> [5 medians V]
        self.frames = []            # current capture
        self.capturing = False
        self.target_n = 0
        self.cue_frame = None
        self.last_trial = None      # (index, path) for redo
        self.msg = ""
        self.latest = None          # last frame row (dict)
        link.add_listener(self._on_frame)

    # --- frames ---------------------------------------------------------------
    def _row(self, fr):
        v = []
        for ch in self.fmap:
            x = fr.volts(ch)
            v.append(None if x is None else x)
        return {"seq": fr.seq, "t_ms": fr.t_ms, "v": v, "accel": fr.accel, "quat": fr.quat,
                "sgam": fr.sgam, "flags": fr.flags}

    def _on_frame(self, fr):
        row = self._row(fr)
        done = False
        with self.lock:
            self.latest = row
            if self.capturing:
                self.frames.append(row)
                if len(self.frames) >= self.target_n:
                    self.capturing = False
                    done = True
        if done:
            self._capture_done()

    def rate(self):
        return int(self.link.nominal_hz or 125)

    def rail(self, row):
        for i, ch in enumerate(self.fmap):
            x = row["v"][i]
            if x is None or x >= self.link.rail_hi_v(ch) or x <= gio.RAIL_LO_V:
                return True
        return bool(row["flags"] & 0x20)

    @staticmethod
    def _frame_cells(r):
        return ([r["seq"], r["t_ms"]] + ["" if x is None else f"{x:.6f}" for x in r["v"]]
                + [f"{x:.4f}" for x in r["accel"]] + [f"{x:.5f}" for x in r["quat"]] + [r["sgam"], r["flags"]])

    # --- session control --------------------------------------------------------
    def start_session(self, person, words, reps, hand="sol"):
        person = person.strip().lower().translate(str.maketrans("çğıöşüâî", "cgiosuai"))
        person = "".join(c if c.isascii() and c.isalnum() else "_" for c in person) or "kisi"
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = self.out_root / f"{person}_{stamp}"
        (self.dir / "trials").mkdir(parents=True, exist_ok=True)
        self.person, self.words, self.reps = person, list(words), int(reps)
        self.queue = []
        rng = random.Random(stamp)
        for r in range(1, self.reps + 1):
            order = list(self.words)
            rng.shuffle(order)
            self.queue += [(r, w) for w in order]
        self.trial_i = 0
        self.cal_steps = [(p, str(r)) for r in range(1, CAL_ROUNDS + 1) for p in ("open", "fist")]
        self.cal_i = 0
        self.meta = {
            "session": self.dir.name, "person": person, "hand": hand,
            "started": datetime.datetime.now().isoformat(timespec="seconds"),
            "firmware_info": getattr(self.link, "info", ""), "fw": getattr(self.link, "fw", None),
            "rate_hz": self.rate(), "map": [gio.CHANNEL_NAMES[c] for c in self.fmap],
            "finger_order": ["thumb", "index", "middle", "ring", "pinky"],
            "full_scale_v": [self.link.full_scale_v(c) for c in self.fmap],
            "words": self.words, "reps": self.reps, "pre_s": PRE_S, "trial_s": TRIAL_S,
            "cal_hold_s": CAL_HOLD_S, "cal_use_s": CAL_USE_S, "calibration": {},
            "demo": isinstance(self.link, DemoLink),
        }
        with (self.dir / "calib.csv").open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(["phase", "round"] + FRAME_COLS)
        with (self.dir / "trials.csv").open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(["trial", "round", "word", "file", "frames", "cue_frame", "rail", "flags_or"])
        self._save_meta()
        self.state = "cal_wait"
        self.msg = f"Oturum: {self.dir.name}"

    def _save_meta(self):
        (self.dir / "session.json").write_text(json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def press(self):
        """Space: bekleyen adımı başlat."""
        with self.lock:
            if self.state == "cal_wait":
                self._begin(int(CAL_HOLD_S * self.rate()))
                self.state = "cal_rec"
            elif self.state == "trial_wait" and self.trial_i < len(self.queue):
                self._begin(int(TRIAL_S * self.rate()))
                self.cue_frame = None
                self.state = "trial_rec"

    def _begin(self, n):
        self.frames, self.target_n, self.capturing = [], n, True

    def mark_cue(self):
        """Arayüz 'yap' komutunu gösterdiği anda çağırır."""
        with self.lock:
            if self.state == "trial_rec" and self.cue_frame is None:
                self.cue_frame = len(self.frames)

    def finish(self):
        """Kelimeleri bitir, son kalibrasyona geç."""
        with self.lock:
            if self.state in ("trial_wait",):
                self.cal_steps += [("open", "end"), ("fist", "end")]
                self.state = "cal_wait"

    def redo_last(self):
        with self.lock:
            if self.state != "trial_wait" or not self.last_trial:
                return
            idx, path = self.last_trial
            self.last_trial = None
            path.unlink(missing_ok=True)
            rows = list(csv.reader((self.dir / "trials.csv").open(encoding="utf-8")))
            rows = [r for r in rows if r[0] != str(idx + 1)]
            with (self.dir / "trials.csv").open("w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerows(rows)
            self.trial_i = idx
            self.msg = f"Silindi: {path.name}. Aynı kelimeyi tekrar al."

    def _capture_done(self):
        with self.lock:
            frames = list(self.frames)
            state = self.state
        if state == "cal_rec":
            self._save_cal(frames)
        elif state == "trial_rec":
            self._save_trial(frames)

    def _save_cal(self, frames):
        phase, rnd = self.cal_steps[self.cal_i]
        with (self.dir / "calib.csv").open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            for r in frames:
                w.writerow([phase, rnd] + self._frame_cells(r))
        use = frames[-int(CAL_USE_S * self.rate()):]
        med = []
        for i in range(5):
            xs = [r["v"][i] for r in use if r["v"][i] is not None]
            med.append(round(statistics.median(xs), 6) if xs else None)
        rail = any(self.rail(r) for r in frames)
        with self.lock:
            self.cal_values[(phase, rnd)] = med
            self.meta["calibration"][f"{phase}_{rnd}"] = med
            if rail:
                self.meta.setdefault("rail_events", []).append(f"calib {phase}_{rnd}")
            self._save_meta()
            self.cal_i += 1
            if self.cal_i < len(self.cal_steps):
                self.state = "cal_wait"
                self.msg = "UYARI: bir parmak ADC sınırına değdi." if rail else ""
            elif self.cal_steps[-1][1] == "end":
                self.meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
                self._save_meta()
                self.state = "done"
                self.msg = f"Oturum bitti: {self.dir}"
            else:
                self.state = "trial_wait"
                self.msg = self.cal_report()

    def cal_report(self):
        """Açık-yumruk farkı ve turlar arası oynama (mV), ham medyanlardan."""
        parts = []
        for i in range(5):
            o = [v[i] for (p, r), v in self.cal_values.items() if p == "open" and r != "end" and v[i] is not None]
            f = [v[i] for (p, r), v in self.cal_values.items() if p == "fist" and r != "end" and v[i] is not None]
            if not o or not f:
                parts.append(f"{FINGERS_TR[i]} --")
                continue
            step = (statistics.median(f) - statistics.median(o)) * 1000
            spread = max(max(o) - min(o), max(f) - min(f)) * 1000
            warn = " !" if abs(step) < 30 or spread > abs(step) / 2 else ""
            parts.append(f"{FINGERS_TR[i]} {step:+.0f} mV (oynama {spread:.0f}){warn}")
        return "Kalibrasyon: " + " | ".join(parts)

    def _save_trial(self, frames):
        with self.lock:
            rnd, word = self.queue[self.trial_i]
            idx = self.trial_i
            cue = self.cue_frame if self.cue_frame is not None else int(PRE_S * self.rate())
        name = f"{idx + 1:03d}_{word}.csv"
        path = self.dir / "trials" / name
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(FRAME_COLS)
            for r in frames:
                w.writerow(self._frame_cells(r))
        rail = any(self.rail(r) for r in frames)
        flags_or = 0
        for r in frames:
            flags_or |= r["flags"]
        seqs = [r["seq"] for r in frames]
        gaps = sum(max(0, b - a - 1) for a, b in zip(seqs, seqs[1:]))
        with (self.dir / "trials.csv").open("a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow([idx + 1, rnd, word, f"trials/{name}", len(frames), cue, int(rail), flags_or])
        with self.lock:
            self.last_trial = (idx, path)
            self.trial_i += 1
            warn = []
            if rail:
                warn.append("ADC sınırı")
            if gaps:
                warn.append(f"{gaps} kare kayıp")
            self.msg = f"Kaydedildi: {name}" + (f"  UYARI: {', '.join(warn)} (Backspace ile tekrar al)" if warn else "")
            if self.trial_i >= len(self.queue):
                self.cal_steps += [("open", "end"), ("fist", "end")]
                self.state = "cal_wait"
            else:
                self.state = "trial_wait"


# ---------------------------------------------------------------------------
# Arayüz
# ---------------------------------------------------------------------------
BG, CARD, FG, MUTED = "#0f172a", "#1e293b", "#f8fafc", "#94a3b8"


class App:
    def __init__(self, root, engine: SessionEngine, demo=False):
        self.root, self.E, self.demo = root, engine, demo
        root.title("İşaret kaydı" + (" (DEMO: sahte veri)" if demo else f" ({engine.link.port})"))
        root.geometry("980x640")
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self._close)
        root.bind("<space>", self._space)
        root.bind("<BackSpace>", self._back)
        self._build()
        engine.link.start()
        self._tick()

    def _build(self):
        top = tk.Frame(self.root, bg=BG)
        top.pack(fill="x", padx=14, pady=(10, 4))
        self.conn = tk.Label(top, text="BAĞLANIYOR", bg="#334155", fg="#fbbf24", font=("Segoe UI", 9, "bold"), padx=8)
        self.conn.pack(side="right")
        self.info = tk.Label(top, text="", bg=BG, fg=MUTED, font=("Consolas", 9), anchor="w")
        self.info.pack(side="left", fill="x", expand=True)

        self.setup = tk.Frame(self.root, bg=CARD, padx=14, pady=12)
        self.setup.pack(fill="x", padx=14, pady=6)
        tk.Label(self.setup, text="Kişi:", bg=CARD, fg=FG, font=("Segoe UI", 11, "bold")).grid(row=0, column=0, sticky="w")
        self.person = tk.StringVar(value="")
        e = tk.Entry(self.setup, textvariable=self.person, width=14, font=("Consolas", 12), bg=BG, fg=FG,
                     insertbackground="white", relief="flat")
        e.grid(row=0, column=1, sticky="w", padx=6)
        e.focus_set()
        tk.Label(self.setup, text="Tekrar:", bg=CARD, fg=FG, font=("Segoe UI", 11, "bold")).grid(row=0, column=2, padx=(16, 0))
        self.reps = tk.StringVar(value="15")
        tk.Entry(self.setup, textvariable=self.reps, width=4, font=("Consolas", 12), bg=BG, fg=FG,
                 insertbackground="white", relief="flat").grid(row=0, column=3, padx=6)
        tk.Label(self.setup, text="El: SOL", bg=CARD, fg=FG, font=("Segoe UI", 11, "bold")).grid(row=0, column=4, padx=16)
        tk.Button(self.setup, text="Oturumu başlat", command=self._start, bg="#16a34a", fg="white", relief="flat",
                  font=("Segoe UI", 11, "bold"), padx=12).grid(row=0, column=5, padx=6)
        tk.Label(self.setup, text="Kelimeler: " + ", ".join(word_label(w).split(" (")[0] for w in self.E.words),
                 bg=CARD, fg=MUTED, font=("Segoe UI", 9), wraplength=900, justify="left").grid(
            row=1, column=0, columnspan=6, sticky="w", pady=(8, 0))

        self.big = tk.Label(self.root, text="Adını yaz ve 'Oturumu başlat'a bas.", bg=BG, fg="#38bdf8",
                            font=("Segoe UI", 30, "bold"), wraplength=940, justify="center")
        self.big.pack(fill="x", pady=(18, 4))
        self.sub = tk.Label(self.root, text="", bg=BG, fg=FG, font=("Segoe UI", 14), wraplength=940)
        self.sub.pack(fill="x")

        bars = tk.Frame(self.root, bg=CARD, padx=14, pady=10)
        bars.pack(fill="x", padx=14, pady=12)
        self.rows = []
        for i in range(5):
            r = tk.Frame(bars, bg=CARD)
            r.pack(fill="x", pady=2)
            tk.Label(r, text=f"{FINGERS_TR[i]} {gio.CHANNEL_NAMES[self.E.fmap[i]]}", width=14, anchor="w", bg=CARD,
                     fg=gio.FINGER_COLORS[i], font=("Consolas", 10, "bold")).pack(side="left")
            cv = tk.Canvas(r, width=420, height=16, bg=BG, highlightthickness=0)
            cv.pack(side="left", padx=6)
            rect = cv.create_rectangle(0, 0, 0, 16, fill=gio.FINGER_COLORS[i], width=0)
            lbl = tk.Label(r, text="", bg=CARD, fg=FG, font=("Consolas", 10), anchor="w")
            lbl.pack(side="left", fill="x", expand=True)
            self.rows.append((cv, rect, lbl))
        tk.Label(bars, text="Çubuklar ham gerilim (1,2–2,2 V). Büküldükçe gerilim düşer.", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 8)).pack(anchor="w", pady=(4, 0))

        bot = tk.Frame(self.root, bg=BG)
        bot.pack(fill="x", padx=14)
        self.finish_btn = tk.Button(bot, text="Kelimeleri bitir (son kalibrasyon)", command=self.E.finish,
                                    bg="#334155", fg="#e2e8f0", relief="flat", font=("Segoe UI", 9))
        self.finish_btn.pack(side="right")
        self.status = tk.Label(bot, text="", bg=BG, fg=MUTED, font=("Segoe UI", 10), anchor="w", justify="left",
                               wraplength=700)
        self.status.pack(side="left", fill="x", expand=True)

    def _start(self):
        if not self.person.get().strip():
            self.big.config(text="Önce adını yaz.")
            return
        try:
            reps = max(1, int(self.reps.get()))
        except ValueError:
            reps = 15
        self.E.start_session(self.person.get(), self.E.words, reps)
        self.setup.pack_forget()
        self.root.focus_set()

    def _space(self, _e):
        if self.E.state == "setup":
            return None
        self.E.press()
        return "break"

    def _back(self, _e):
        if self.E.state != "setup":
            self.E.redo_last()

    def _close(self):
        self.E.link.stop()
        self.root.destroy()

    def _tick(self):
        E, L = self.E, self.E.link
        with E.lock:
            st, row = E.state, E.latest
            nfr, tgt = len(E.frames), E.target_n
            msg = E.msg
            qi, qn = E.trial_i, len(E.queue)
            cur = E.queue[qi] if qi < qn else None
            cal = E.cal_steps[E.cal_i] if E.cal_i < len(E.cal_steps) else None
        live = L.connected and L.last is not None
        self.conn.config(text=f"CANLI {L.rate_hz():.0f} Hz" if live else "VERİ YOK",
                         bg="#14532d" if live else "#7f1d1d", fg="#4ade80" if live else "#fca5a5")
        self.info.config(text=f"{L.port} | fw {getattr(L, 'fw', '?')} | " +
                              " ".join(f"{FINGERS_TR[i][:3]} ±{L.full_scale_v(c):.3f}V" for i, c in enumerate(E.fmap))
                              + (f" | {L.error}" if L.error else ""))
        rate = E.rate()
        if st == "cal_wait" and cal:
            rnd = "son tur" if cal[1] == "end" else f"tur {cal[1]}/{CAL_ROUNDS}"
            self.big.config(text=POSE_TEXT[cal[0]], fg="#38bdf8")
            self.sub.config(text=f"Kalibrasyon, {rnd}. Pozu al, hazır olunca SPACE.")
        elif st == "cal_rec":
            self.big.config(text="Kıpırdama...", fg="#fbbf24")
            self.sub.config(text=f"{max(0.0, (tgt - nfr) / rate):.1f} s")
        elif st == "trial_wait" and cur:
            self.big.config(text=f"Sıradaki: {word_label(cur[1])}", fg="#38bdf8")
            self.sub.config(text=f"Elini dinlendir, hazır olunca SPACE.   ({qi + 1}/{qn}, tur {cur[0]}/{E.reps})"
                                 "   Backspace = son kaydı sil, tekrar al")
        elif st == "trial_rec" and cur:
            if nfr < int(PRE_S * rate):
                self.big.config(text="Hazır...", fg="#fbbf24")
                self.sub.config(text="")
            else:
                E.mark_cue()
                self.big.config(text=f"{word_label(cur[1]).split(' (')[0]} yap!", fg="#4ade80")
                self.sub.config(text=f"{max(0.0, (tgt - nfr) / rate):.1f} s")
        elif st == "done":
            self.big.config(text="Oturum bitti. Teşekkürler!", fg="#4ade80")
            self.sub.config(text=str(E.dir))
        self.finish_btn.config(state="normal" if st == "trial_wait" else "disabled")
        self.status.config(text=msg)

        if row is not None:
            for i in range(5):
                cv, rect, lbl = self.rows[i]
                v = row["v"][i]
                if v is None:
                    cv.coords(rect, 0, 0, 0, 16)
                    lbl.config(text="okunmadı", fg="#fca5a5")
                    continue
                frac = min(1.0, max(0.0, (v - 1.2) / 1.0))
                cv.coords(rect, 0, 0, int(420 * frac), 16)
                hot = v >= L.rail_hi_v(E.fmap[i])
                lbl.config(text=f"{v:.4f} V" + ("  ADC SINIRI!" if hot else ""), fg="#fca5a5" if hot else FG)
        if self.demo:
            L.bend = 1.0 if (st == "cal_rec" and cal and cal[0] == "fist") else (
                0.5 + 0.5 * math.sin(time.monotonic() * 3) if st == "trial_rec" else 0.0)
        self.root.after(40, self._tick)


# ---------------------------------------------------------------------------
# Özet (eldivensiz): bir oturum klasörünü kontrol eder
# ---------------------------------------------------------------------------
def summarize(d: pathlib.Path):
    meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
    print(f"Oturum {meta['session']}  kişi={meta['person']}  el={meta['hand']}  fw={meta.get('fw')}  "
          f"{meta['rate_hz']} Hz  demo={meta.get('demo')}")
    cal = meta.get("calibration", {})
    print("Kalibrasyon medyanları (V):")
    for k in sorted(cal):
        print(f"  {k:8s} " + "  ".join("  --  " if x is None else f"{x:.4f}" for x in cal[k]))
    rows = list(csv.DictReader((d / "trials.csv").open(encoding="utf-8")))
    per = {}
    for r in rows:
        per.setdefault(r["word"], []).append(r)
    print(f"Kayıt: {len(rows)} deneme")
    for w in meta["words"]:
        rs = per.get(w, [])
        rail = sum(int(r["rail"]) for r in rs)
        fr = sorted({int(r["frames"]) for r in rs})
        missing = [r["file"] for r in rs if not (d / r["file"]).exists()]
        print(f"  {w:12s} {len(rs):3d} deneme  kare={fr}  sınır={rail}" + (f"  EKSİK DOSYA {missing}" if missing else ""))
    for r in rows[:1]:
        with (d / r["file"]).open(encoding="utf-8") as fh:
            hdr = next(csv.reader(fh))
        print("Sütunlar:", ",".join(hdr))


def main():
    ap = argparse.ArgumentParser(description="Yönlendirmeli işaret kaydı")
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--map", default=",".join(gio.CHANNEL_NAMES[c] for c in gio.DEFAULT_MAP),
                    help="başparmak,işaret,orta,yüzük,serçe ADC girişi (varsayılan B0,A1,A0,A2,A3)")
    ap.add_argument("--out", default=None, help="kayıt kökü (varsayılan data/sessions, demo: data/sessions_demo)")
    ap.add_argument("--words", default=",".join(DEFAULT_WORDS), help="virgülle kelime listesi")
    ap.add_argument("--demo", action="store_true", help="eldivensiz, sahte veriyle dene")
    ap.add_argument("--summary", default=None, help="kayıtlı oturum klasörünü özetle")
    a = ap.parse_args()
    if a.summary:
        summarize(pathlib.Path(a.summary))
        return
    out = pathlib.Path(a.out) if a.out else REPO / "data" / ("sessions_demo" if a.demo else "sessions")
    link = DemoLink() if a.demo else gio.GloveLink(a.port, a.baud)
    eng = SessionEngine(link, gio.parse_map(a.map), out)
    eng.words = [w.strip().upper() for w in a.words.split(",") if w.strip()]
    root = tk.Tk()
    App(root, eng, demo=a.demo)
    root.mainloop()


if __name__ == "__main__":
    main()
