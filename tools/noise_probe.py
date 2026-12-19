#!/usr/bin/env python3
"""
Gürültü ve bükülme sinyali ölçümü (GloveStream v3 firmware'i ile). numpy / pyserial gerekmez.

    python noise_probe.py --port COM6
    python noise_probe.py --map B0,A1,A0,A2,A3          # parmak -> ADC girişi (başparmak..serçe)
    python noise_probe.py --analyze ../data/diagnostics/noise_20261207_155941.csv   # sadece analiz

Ekrandaki yazıyı ve bip seslerini takip et (varsayılan 4 tekrar, toplam ~55 s):
  REST   12 s : el masada DÜZ, hiç kıpırdamadan          -> elektriksel gürültü
  FIST / OPEN : 5'er saniye yumruk, sonra masada düz el  -> sinyal büyüklüğü, tekrarlanabilirlik, sünme
                (--cycles N ile tekrar sayısı değişir)

Ölçtükleri:
  * dinlenmede gürültü (std, tepeden tepeye, 100 ms ortalama sonrası tepeden tepeye)
  * gürültünün frekansı (yavaş kayma mı, hızlı titreşim mi, 50 Hz şebeke mi)
  * parmaklar ARASI korelasyon: hepsi birlikte oynuyorsa kaynak ortak (3V3 besleme / referans),
    ayrı ayrı oynuyorsa her sensörün kendi teması (pogo pin, iplik)
  * yumruk - açık farkı ve bunun gürültüye oranı (SNR)
Kayıt: <repo>/data/diagnostics/noise_<zaman>.csv
"""

import argparse
import csv
import datetime
import math
import pathlib
import statistics as st
import sys
import threading
import time

import glove_io as gio

try:
    import winsound
except ImportError:  # not Windows
    winsound = None

NAMES = ["Başparmak", "İşaret", "Orta", "Yüzük", "Serçe"]
def build_phases(cycles):  # (name, seconds, prompt)
    ph = [("REST", 12, "Elini masaya DÜZ koy, parmaklar düz ve gevşek. HİÇ KIPIRDAMA.")]
    for i in range(1, cycles + 1):
        ph.append((f"FIST{i}", 5, f"({i}/{cycles}) YUMRUK yap (başparmak işaret+orta parmağın ÜSTÜNDE) ve TUT."))
        ph.append((f"OPEN{i}", 5, f"({i}/{cycles}) Elini masaya DÜZ koy ve TUT."))
    return ph
SKIP_S = {"REST": 1.0}       # seconds dropped at the start of a phase (moving into position)
SKIP_DEFAULT_S = 1.5
TAIL_S = 2.5                 # settled part of each hold used for the open/fist separation
CH = gio.CHANNEL_NAMES


def beep(freq=880, ms=150):
    if winsound:
        try:
            winsound.Beep(freq, ms)
        except RuntimeError:
            pass


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------
class Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.phase = "PRE"
        self.rows = []

    def set_phase(self, p):
        with self.lock:
            self.phase = p

    def on_frame(self, fr):
        with self.lock:
            self.rows.append([self.phase, fr.seq, fr.t_ms] +
                             ["" if u is None else u for u in fr.uv] + [fr.flags])


def record(port, out_dir: pathlib.Path, cycles: int) -> pathlib.Path:
    PHASES = build_phases(cycles)
    link = gio.GloveLink(port)
    rec = Recorder()
    link.add_listener(rec.on_frame)
    link.start()
    t0 = time.monotonic()
    while link.frames < 50:
        if time.monotonic() - t0 > 10:
            link.stop()
            sys.exit(f"Karttan veri gelmiyor ({port}). {link.error}\n"
                     "flex_diag / glove_recorder / hand_twin / Serial Monitor kapalı mı?")
        time.sleep(0.1)
    print(link.info or "(INFO satırı gelmedi)")
    print(f"Hız: {link.rate_hz():.0f} Hz\n")

    input("Eldiveni tak, elini masaya düz koy. Hazır olunca ENTER'a bas... ")
    print("=" * 60)
    print(f">>> {PHASES[0][2]}")
    print("=" * 60)
    for i in (3, 2, 1):
        print(f"   başlıyor: {i}")
        beep(600, 100)
        time.sleep(0.9)

    for name, secs, prompt in PHASES:
        rec.set_phase(name)
        print(f"\n>>> {prompt}   [{name}, {secs} s]")
        beep(880 if "FIST" not in name else 1200, 200)
        end = time.monotonic() + secs
        while time.monotonic() < end:
            left = end - time.monotonic()
            print(f"\r   kalan {left:4.1f} s ", end="", flush=True)
            time.sleep(0.1)
        print()
    rec.set_phase("POST")
    beep(1000, 120)
    beep(1400, 250)
    print("\nBİTTİ. Elini serbest bırakabilirsin.\n")
    link.stop()

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"noise_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv"
    with rec.lock:
        rows = list(rec.rows)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phase", "seq", "t_ms"] + CH + ["flags"])
        w.writerows(rows)
    print(f"Kayıt: {path}  ({len(rows)} kare)\n")
    return path


# ---------------------------------------------------------------------------
# Analysis helpers (pure Python)
# ---------------------------------------------------------------------------
def detrend(x):
    n = len(x)
    if n < 3:
        return [v - (sum(x) / n if n else 0) for v in x]
    tm = (n - 1) / 2
    xm = sum(x) / n
    den = sum((i - tm) ** 2 for i in range(n))
    b = sum((i - tm) * (v - xm) for i, v in enumerate(x)) / den
    return [v - xm - b * (i - tm) for i, v in enumerate(x)]


def moving_avg(x, w):
    if w <= 1 or len(x) < w:
        return list(x)
    out, s = [], sum(x[:w])
    out.append(s / w)
    for i in range(w, len(x)):
        s += x[i] - x[i - w]
        out.append(s / w)
    return out


def pp(x):
    return max(x) - min(x) if x else float("nan")


def corr(a, b):
    ma, mb = st.fmean(a), st.fmean(b)
    sa = math.sqrt(sum((v - ma) ** 2 for v in a))
    sb = math.sqrt(sum((v - mb) ** 2 for v in b))
    if sa == 0 or sb == 0:
        return float("nan")
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def spectrum(x, fs):
    """Power per DFT bin k=1..n/2 of an already detrended series -> [(freq, power)]."""
    n = len(x)
    c = [math.cos(2 * math.pi * i / n) for i in range(n)]
    s = [math.sin(2 * math.pi * i / n) for i in range(n)]
    out = []
    for k in range(1, n // 2 + 1):
        re = im = 0.0
        idx = 0
        for v in x:
            re += v * c[idx]
            im += v * s[idx]
            idx += k
            if idx >= n:
                idx -= n
        out.append((k * fs / n, re * re + im * im))
    return out


BANDS = [(0, 1, "<1 Hz (yavaş kayma)"), (1, 5, "1-5 Hz"), (5, 20, "5-20 Hz"), (20, 1e9, ">20 Hz (hızlı)")]


def segment(rows, phase):
    r = [x for x in rows if x["phase"] == phase]
    if not r:
        return []
    t0 = int(r[0]["t_ms"])
    skip = SKIP_S.get(phase, SKIP_DEFAULT_S) * 1000
    return [x for x in r if int(x["t_ms"]) - t0 >= skip]


def cols_mv(rows, chans):
    """Rows where every channel in chans is valid -> list per channel, in mV."""
    good = [x for x in rows if all(x[c] not in ("", None) for c in chans)]
    return [[int(x[c]) / 1000.0 for x in good] for c in chans]


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def analyze(path: pathlib.Path, fmap):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    chans = [CH[i] for i in fmap]
    data = [x for x in rows if x["phase"] not in ("PRE", "POST")]
    if not data:
        sys.exit("Kayıtta ölçüm yok.")

    t = [int(x["t_ms"]) for x in data]
    fs = (len(t) - 1) / ((t[-1] - t[0]) / 1000.0) if t[-1] > t[0] else 125.0
    seqs = [int(x["seq"]) for x in data]
    drops = sum(max(0, b - a - 1) for a, b in zip(seqs, seqs[1:]))
    fl = [int(x["flags"]) for x in data]
    print(f"Dosya: {path}")
    print(f"Hız {fs:.1f} Hz | kare {len(data)} | kayıp {drops} | geç kalan {sum(1 for v in fl if v & 8)}"
          f" | ADC okuma hatası {sum(1 for v in fl if v & 16)} | tam skala {sum(1 for v in fl if v & 32)}")
    print("Parmak -> giriş: " + ", ".join(f"{n}={c}" for n, c in zip(NAMES, chans)))

    # ---- REST noise -------------------------------------------------------
    rest = cols_mv(segment(rows, "REST"), chans)
    if len(rest[0]) < 100:
        sys.exit("REST bölümü çok kısa.")
    w = max(1, round(fs * 0.1))
    print(f"\n=== 1) DİNLENMEDE GÜRÜLTÜ (el düz, {len(rest[0]) / fs:.1f} s) ===")
    print(f"{'Parmak':<10}{'ort mV':>9}{'std':>7}{'t-t ham':>9}{'t-t 100ms':>10}{'kayma':>8}   "
          + "  ".join(f"{b[2]:>12}" for b in BANDS) + "   en güçlü frekanslar")
    rest_std, rest_pp, rest_mean = [], [], []
    for name, x in zip(NAMES, rest):
        d = detrend(x)
        n = len(x)
        drift = st.fmean(x[-int(fs):]) - st.fmean(x[: int(fs)])
        sp = spectrum(d, fs)
        tot = sum(p for _, p in sp) or 1.0
        frac = [sum(p for f_, p in sp if lo <= f_ < hi) / tot * 100 for lo, hi, _ in BANDS]
        peaks = sorted(sp, key=lambda fp: fp[1], reverse=True)[:3]
        sd = st.pstdev(x)
        rest_std.append(sd)
        rest_pp.append(pp(x))
        rest_mean.append(st.fmean(x))
        print(f"{name:<10}{st.fmean(x):9.1f}{sd:7.2f}{pp(x):9.1f}{pp(moving_avg(x, w)):10.1f}{drift:+8.1f}   "
              + "  ".join(f"{v:11.0f}%" for v in frac) + "   "
              + ", ".join(f"{f_:.1f}Hz" for f_, _ in peaks))
    print("  (std / t-t = tepeden tepeye, mV. 'kayma' = son 1 s - ilk 1 s. Yüzdeler gürültü gücünün dağılımı.)")

    # ---- correlation / common mode ---------------------------------------
    dets = [detrend(x) for x in rest]
    print("\n=== 2) PARMAKLAR BİRLİKTE Mİ OYNUYOR? (korelasyon, 1 = aynı anda aynı yöne) ===")
    print(" " * 10 + "".join(f"{n[:6]:>8}" for n in NAMES))
    cm = [[corr(a, b) for b in dets] for a in dets]
    for name, row in zip(NAMES, cm):
        print(f"{name:<10}" + "".join(f"{v:8.2f}" for v in row))
    offdiag = [abs(cm[i][j]) for i in range(5) for j in range(5) if i < j and not math.isnan(cm[i][j])]
    mean_abs_corr = st.fmean(offdiag) if offdiag else float("nan")

    # Supply noise scales every node by the same fraction: dV_i / V_i = dVcc / Vcc.
    frac_dev = [[v / m if m > 50 else 0.0 for v in d] for d, m in zip(dets, rest_mean)]
    print("\n  Ortak gürültü çıkarılırsa (diğer 4 parmağın oransal sapmasının medyanı kullanılarak):")
    cm_red = []
    for i, name in enumerate(NAMES):
        others = [frac_dev[j] for j in range(5) if j != i and rest_mean[j] > 50]
        if len(others) < 2 or rest_mean[i] <= 50:
            print(f"   {name:<10} hesaplanamadı")
            continue
        ref = [st.median(vals) for vals in zip(*others)]
        di = frac_dev[i]
        rr = sum(r * r for r in ref)
        beta = sum(a * r for a, r in zip(di, ref)) / rr if rr else 0.0
        resid = [a - beta * r for a, r in zip(di, ref)]
        red = 1 - st.pstdev(resid) / st.pstdev(di) if st.pstdev(di) else 0.0
        cm_red.append(red)
        print(f"   {name:<10} std {rest_std[i]:5.2f} mV -> {rest_std[i] * (1 - red):5.2f} mV"
              f"  ({red * 100:3.0f}% azalma, eğim {beta:+.2f}; besleme gürültüsünde ~+1)")

    # ---- bend signal ------------------------------------------------------
    order = []
    for x in rows:
        if x["phase"] not in order and x["phase"] not in ("PRE", "POST"):
            order.append(x["phase"])
    segs, tails, fulls = {}, {}, {}
    for ph in order:
        s = cols_mv(segment(rows, ph), chans)
        if s and len(s[0]) > 2 * 125 * 0.5:
            segs[ph] = s
            r = [x for x in rows if x["phase"] == ph]
            t_end = int(r[-1]["t_ms"])
            tails[ph] = cols_mv([x for x in r if t_end - int(x["t_ms"]) <= TAIL_S * 1000], chans)
            fulls[ph] = cols_mv(r, chans)
    opens = [p for p in order if (p == "REST" or p.startswith("OPEN")) and p in segs]
    fists = [p for p in order if p.startswith("FIST") and p in segs]
    if not fists or len(opens) < 2:
        print("\n  AÇ/YUMRUK bölümleri eksik, bükülme analizi atlandı.")
        return
    # step k = fist k minus the open phase right before it
    pairs = []
    for f_ in fists:
        before = [p for p in opens if order.index(p) < order.index(f_)]
        if before:
            pairs.append((before[-1], f_))

    def settle(x):  # last 1 s mean - first 1 s mean
        k = max(1, int(fs))
        return st.fmean(x[-k:]) - st.fmean(x[:k])

    print(f"\n=== 3) YUMRUK / MASADA DÜZ ({len(fists)} tekrar, her tutuşun ilk {SKIP_DEFAULT_S} s'si atıldı) ===")
    print("  Her tekrar için medyan (mV):")
    print(f"  {'Parmak':<10}" + "".join(f"{p:>8}" for p in order if p in segs))
    for i, name in enumerate(NAMES):
        print(f"  {name:<10}" + "".join(f"{st.median(segs[p][i]):8.0f}" for p in order if p in segs))

    print(f"\n{'Parmak':<10}{'adım ort':>9}{'min..max':>15}{'açık yay.':>10}{'yumr. yay.':>11}"
          f"{'SNR':>7}{'sünme yumr':>11}{'sünme açık':>11}{'geri tepme':>11}{'ayrım payı':>11}   değerlendirme")
    for i, name in enumerate(NAMES):
        steps = [st.median(segs[f_][i]) - st.median(segs[o][i]) for o, f_ in pairs]
        step = st.fmean(steps)
        # Rebound: during a fist the value first overshoots (deepest point ~1 s after closing), then
        # gives part of it back while the hand is STILL closed. % of the deepest step that is lost.
        rebounds, deeps = [], []
        for o, f_ in pairs:
            r = [x for x in rows if x["phase"] == f_]
            t0 = int(r[0]["t_ms"])
            bins = {}
            for x in r:
                if x[chans[i]] not in ("", None):
                    bins.setdefault((int(x["t_ms"]) - t0) // 100, []).append(int(x[chans[i]]) / 1000.0)
            b = [st.fmean(bins[k]) for k in sorted(bins)]
            if len(b) < 15:
                continue
            ext = min(b) if step < 0 else max(b)
            end = st.fmean(b[-10:])
            deep = abs(ext - st.median(segs[o][i]))
            if deep > 0:
                rebounds.append(abs(end - ext) / deep * 100)
                deeps.append(deep)
        # meaningless when the finger never moves clearly out of the noise
        if not deeps or st.fmean(deeps) < 5 * rest_std[i]:
            rebounds = []
        rebound = st.fmean(rebounds) if rebounds else float("nan")
        open_lv = [st.median(segs[p][i]) for p in opens]
        fist_lv = [st.median(segs[p][i]) for p in fists]
        snr = abs(step) / rest_std[i] if rest_std[i] else float("inf")
        cr_f = st.fmean(abs(settle(segs[p][i])) for p in fists)
        cr_o = st.fmean(abs(settle(segs[p][i])) for p in opens if p != "REST") if len(opens) > 1 else float("nan")
        # worst-case separation: 100 ms averages over the settled tail of every hold
        # (REST left out: it is the glove settling in, not a repeated pose)
        o_all = sum((moving_avg(tails[p][i], w) for p in opens if p != "REST"), [])
        f_all = sum((moving_avg(tails[p][i], w) for p in fists), [])
        if not o_all:
            o_all = moving_avg(tails["REST"][i], w)
        gap = (min(o_all) - max(f_all)) if step < 0 else (min(f_all) - max(o_all))
        margin = gap / abs(step) * 100 if step else float("-inf")
        # Bending only moves the value one way. A big excursion past the open level in the
        # OTHER direction is not bending: part of the sensor is shorted (or the joint jumped).
        sgn = -1 if step < 0 else 1
        thr = max(0.5 * abs(step), 50.0, 5 * rest_std[i])
        lim = (max(open_lv) if sgn < 0 else min(open_lv)) - sgn * thr
        spikes, worst = 0, 0.0
        for p in order:
            if p == "REST" or p not in fulls:
                continue
            v = moving_avg(fulls[p][i], w)
            over = [(x - lim) * -sgn for x in v]
            if any(o > 0 for o in over):
                spikes += 1
                worst = max(worst, max(over) + thr)
        notes = []
        if spikes:
            notes.append(f"TERS SIÇRAMA {spikes} bölümde (açığın {worst:.0f} mV ötesine: kısa devre?)")
        if snr < 3:
            notes.append("TEPKİ YOK")
        if any(s * step < 0 for s in steps):
            notes.append("bazı yumruklar ZIT yönde")
        elif min(abs(s) for s in steps) < 0.5 * max(abs(s) for s in steps):
            notes.append("adım tutarsız")
        if pp(open_lv) > 0.3 * abs(step):
            notes.append("açık seviyesi kayıyor")
        if cr_f > 0.25 * abs(step):
            notes.append("yumrukta sünüyor")
        if rebound > 30:
            notes.append("yumrukta GERİ TEPİYOR (kumaş kayıyor?)")
        notes.append("AYRILIYOR" if gap > 0 else "ÇAKIŞIYOR")
        print(f"{name:<10}{step:+9.1f}{min(steps):+7.0f}..{max(steps):+5.0f}{pp(open_lv):10.1f}{pp(fist_lv):11.1f}"
              f"{snr:7.0f}{cr_f:11.1f}{cr_o:11.1f}{rebound:10.0f}%{margin:10.0f}%   " + ", ".join(notes))
    print("  adım = yumruk - önceki açık.  yay. = tekrarlar arası en büyük fark (küçük = tekrarlanabilir).")
    print("  sünme = tutuş içinde son 1 s - ilk 1 s (değer duruyor mu, kayıyor mu).")
    print("  geri tepme = yumrukta en derin noktadan sonra, el hâlâ kapalıyken geri verilen kısım / en derin adım.")
    print(f"  ayrım payı = her tutuşun son {TAIL_S} s'sinde en kötü açık ile en kötü yumruk arası boşluk / adım")
    print("               (100 ms ort.). Negatif = çakışma.")

    # ---- summary ------------------------------------------------------------
    print("\n=== ÖZET ===")
    if not math.isnan(mean_abs_corr):
        if mean_abs_corr > 0.6 and cm_red and st.fmean(cm_red) > 0.4:
            print(f" * Parmaklar birlikte oynuyor (ort. |korelasyon| {mean_abs_corr:.2f}): gürültünün çoğu ORTAK kaynaklı,")
            print("   büyük ihtimalle 3V3 beslemesi. Oransal ölçümle (3V3'ü de ölçüp bölmek) yazılımda büyük ölçüde silinir.")
        elif mean_abs_corr < 0.3:
            print(f" * Parmaklar bağımsız oynuyor (ort. |korelasyon| {mean_abs_corr:.2f}): gürültü her sensörün KENDİ")
            print("   yolunda (kablo-iplik bağlantısı, 3V3 örgü teması, iletken iplik). Besleme suçlu değil.")
        else:
            print(f" * Karışık (ort. |korelasyon| {mean_abs_corr:.2f}): hem ortak hem sensöre özel gürültü var.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--map", default=None, help="parmak -> giriş, örn. B0,A1,A0,A2,A3")
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parent.parent / "data" / "diagnostics"))
    ap.add_argument("--analyze", default=None, help="kayıtlı CSV'yi yeniden analiz et")
    ap.add_argument("--cycles", type=int, default=4, help="yumruk / masada düz tekrar sayısı")
    a = ap.parse_args()
    fmap = gio.parse_map(a.map) if a.map else list(gio.DEFAULT_MAP)
    path = pathlib.Path(a.analyze) if a.analyze else record(a.port, pathlib.Path(a.out), a.cycles)
    analyze(path, fmap)


if __name__ == "__main__":
    main()
