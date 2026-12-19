#!/usr/bin/env python3
"""
hand_twin.html "Teşhis kaydı" dosyasını değerlendirir.

    python analyze_twin_diag.py twin_teshis_....json

Her parmak için, her AÇ / YUMRUK adımının son 2 saniyesinin medyanını u cinsinden verir
(u = 0 kalibrasyondaki açık el, u = 1 kalibrasyondaki yumruk; kırpılmamış).
Sonra şunlara bakar:
  - ilk AÇ: kalibrasyondan sonra açık el 0'a oturuyor mu? (oturmuyorsa kalibrasyon pozu / kayma)
  - yumruktan SONRAKİ AÇ: 0'a dönüyor mu? (dönmüyorsa histerezis)
  - geri dönüş süresi: yumruktan açığa geçince u'nun 0.1'in altına inmesi kaç saniye sürüyor (sürünme)
  - yumruk 1'e ulaşıyor mu?
"""
import json
import statistics as st
import sys

NAMES = ["Başparmak", "İşaret", "Orta", "Yüzük", "Serçe"]


def main(path):
    d = json.load(open(path, encoding="utf-8"))
    cols = d["columns"]
    ci = {c: i for i, c in enumerate(cols)}
    rows = d["rows"]
    seq = d["sequence"]
    print(f"{path}\n  {len(rows)} kare, {d.get('rate_hz', 0):.0f} Hz, medyan {d.get('median_n')}, EMA {d.get('ema_tau_s')} s")
    print("  kart:", d.get("info"), f"| doygun kare: {d.get('sat_frames', '?')}/{d.get('frames', '?')}")
    print("  kalibrasyon açık (V):  ", " ".join(f"{v:.4f}" for v in d["cal"]["open"]))
    print("  kalibrasyon yumruk (V):", " ".join(f"{v:.4f}" for v in d["cal"]["closed"]))
    print("  bayraklar:", d["cal"]["flag"])

    steps = sorted({r[ci["step"]] for r in rows})
    tab = {}   # (step, finger) -> median u of last 2 s
    for k in steps:
        rs = [r for r in rows if r[ci["step"]] == k]
        t_end = rs[-1][ci["t"]]
        tail = [r for r in rs if r[ci["t"]] >= t_end - 2.0]
        for f in range(5):
            vals = [r[ci[f"u{f}"]] for r in tail if r[ci[f"u{f}"]] is not None]
            tab[(k, f)] = st.median(vals) if vals else None

    print("\n  u (son 2 s medyanı)   " + "  ".join(f"{seq[k][0]:>7}" for k in steps))
    for f in range(5):
        print(f"  {NAMES[f]:10}            " + "  ".join(
            f"{tab[(k, f)]:7.2f}" if tab[(k, f)] is not None else "     --" for k in steps))

    # geri dönüş süresi: YUMRUK -> AÇ geçişlerinde u < 0.1'e iniş
    print("\n  Yorum:")
    opens = [k for k in steps if seq[k][0] == "AÇ"]
    fists = [k for k in steps if seq[k][0] == "YUMRUK"]
    for f in range(5):
        first_open = tab.get((opens[0], f))
        later = [tab.get((k, f)) for k in opens[1:] if tab.get((k, f)) is not None]
        fist = [tab.get((k, f)) for k in fists if tab.get((k, f)) is not None]
        rec = []
        for k in opens[1:]:
            rs = [r for r in rows if r[ci["step"]] == k and r[ci[f"u{f}"]] is not None]
            if not rs:
                continue
            t0 = rs[0][ci["t"]]
            hit = next((r[ci["t"]] - t0 for r in rs if r[ci[f"u{f}"]] < 0.1), None)
            rec.append(hit)
        msg = []
        if first_open is not None and abs(first_open) > 0.1:
            msg.append(f"ilk açık el bile u={first_open:.2f} (kalibrasyondaki açık pozdan farklı)")
        if later and first_open is not None and max(later) - first_open > 0.1:
            msg.append(f"yumruktan sonra açık u={max(later):.2f}'de kalıyor (HİSTEREZİS)")
        slow = [r for r in rec if r is None or r > 1.0]
        if slow:
            msg.append("geri dönüş yavaş: " + ", ".join("dönmedi" if r is None else f"{r:.1f} s" for r in rec))
        if fist and min(fist) < 0.8:
            msg.append(f"yumruk u={min(fist):.2f}'ye kadar iniyor (tam 1'e ulaşmıyor)")
        print(f"  {NAMES[f]:10} " + ("; ".join(msg) if msg else "sorun yok"))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("kullanım: python analyze_twin_diag.py twin_teshis_....json")
    main(sys.argv[1])
