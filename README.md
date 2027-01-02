# T-Edge sensor glove

A sensor glove for sign language recognition: conductive-thread bend sensors on 5 fingers, a BNO055 for hand
orientation, and a raw 125 Hz data stream from an ESP32-S3 over Bluetooth or USB.

**Start:** double-click `Start recorder.bat` (or run `python tools\sign_server.py`), then on the page that opens click **Connect Bluetooth**, then **Calibrate**.
Needs Chrome or Edge. If the ASL word browser is in `words/`, it opens too.

- **Plan:** [docs/50 word target.md](<docs/50 word target.md>) — the 50-word target, method, results
- **Models:** [models](models/README.md) — nine models, trained and tested on N new splits with one command: `python models\run.py N`
- **Results:** [models/results/summary.md](models/results/summary.md), [docs/model ideas.md](<docs/model ideas.md>), short report: `docs/report/index.html`
- **Hardware:** [docs/HARDWARE.md](docs/HARDWARE.md) · **Sensor tests:** [docs/FINDINGS.md](docs/FINDINGS.md)
- **Firmware:** `firmware\flash.bat` (USB, COM6)
- **Tools, commands, data format:** [AGENTS.md](AGENTS.md)
- **Made separately from the recordings alone:** Fable's word classifier: [fable_work](fable_work/README.md) · Astra's models: [astra_work](astra_work/AGENTS.md)

Requirements: Windows, Python 3. numpy, scipy, numba, scikit-learn and pandas (and `g++` for Astra's two, one of them is the model of `tools/predict.py`) for the models; Arduino IDE 2 and the Adafruit
BNO055 library for the firmware.
