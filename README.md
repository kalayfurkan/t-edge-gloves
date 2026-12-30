# T-Edge sensor glove

A sensor glove for sign language recognition: conductive-thread bend sensors on 5 fingers, a BNO055 for hand
orientation, and a raw 125 Hz data stream from an ESP32-S3 over Bluetooth or USB.

**Start:** double-click `Start recorder.bat` (or run `python tools\sign_server.py`), then on the page that opens click **Connect Bluetooth**, then **Calibrate**.
Needs Chrome or Edge. If the ASL word browser is in `words/`, it opens too.

- **Plan:** [docs/50 word target.md](<docs/50 word target.md>) — the 50-word target, method, results
- **Results:** [docs/model ideas.md](<docs/model ideas.md>), short report: `docs/report/index.html`
- **Hardware:** [docs/HARDWARE.md](docs/HARDWARE.md) · **Sensor tests:** [docs/FINDINGS.md](docs/FINDINGS.md)
- **Firmware:** `firmware\flash.bat` (USB, COM6)
- **Tools, commands, data format:** [AGENTS.md](AGENTS.md)
- **Fable's word classifier,** made separately from the recordings alone: [work done by fable](<work done by fable/README.md>)

Requirements: Windows, Python 3. numpy, scipy, numba and scikit-learn for the model comparison; Arduino IDE 2 and the Adafruit
BNO055 library for the firmware.
