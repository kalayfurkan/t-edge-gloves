# T-Edge sensörlü eldiven

İşaret dili tanıma için sensörlü eldiven: 5 parmakta iletken iplik bükülme sensörü, el yönelimi için BNO055,
ESP32-S3 üzerinden Bluetooth ya da USB ile 125 Hz ham veri akışı.

**Başla:** `python tools\sign_server.py`, açılan sayfada **Connect Bluetooth**, sonra **Calibrate**.
Chrome ya da Edge gerekir.

- **Plan:** [docs/50 word target.md](<docs/50 word target.md>) — 50 kelime hedefi, yöntem, sonuçlar
- **Donanım:** [docs/HARDWARE.md](docs/HARDWARE.md) · **Sensör testleri:** [docs/FINDINGS.md](docs/FINDINGS.md)
- **Firmware:** `firmware\flash.bat` (USB, COM6)
- **Araçlar, komutlar, veri formatı:** [AGENTS.md](AGENTS.md)

Gereken: Windows, Python 3. Model karşılaştırması için numpy ve scikit-learn; firmware için Arduino IDE 2 ve Adafruit
BNO055 kütüphanesi.
