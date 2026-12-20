# T-Edge sensörlü eldiven

İşaret dili tanıma için sensörlü eldiven: 5 parmakta iletken iplik bükülme sensörü (ADS1015 + ADS1115) ve el
yönelimi için BNO055, ESP32-S3 üzerinden 125 Hz ham veri akışı.

- **Firmware:** `firmware/GloveStream/` — derle ve yükle: `firmware\flash.bat` (COM6)
- **Araçlar:** `tools/` — canlı grafik ve testler (`flex_diag.py`), stres testi (`noise_probe.py`),
  model verisi için yönlendirmeli kelime kaydı (`sign_session.py`), serbest kayıt (`glove_recorder.py`)
- **Dijital ikiz:** `web/hand_twin.html` (Chrome/Edge, Web Serial)
- **Bulgular:** [docs/FINDINGS.md](docs/FINDINGS.md) — yeni eldivende 5/5 parmak güvenilir
- **Donanım:** [docs/HARDWARE.md](docs/HARDWARE.md) — kart, devre, parmak eşlemesi, firmware ayrıntıları
- **Ajanlar için:** [AGENTS.md](AGENTS.md)

Gereken: Windows, Python 3 (ek paket gerekmez), Arduino IDE 2 (arduino-cli içinde) ve Adafruit BNO055 kütüphanesi.
