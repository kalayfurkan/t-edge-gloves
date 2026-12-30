# T-Edge sensor glove: Fable's word classifier

A sensor glove for sign language: conductive-thread bend sensors on 5 fingers, a BNO055 for hand orientation, and a raw 125 Hz data
stream from an ESP32-S3 over Bluetooth or USB. This folder holds the classifier that Fable built from the recordings alone, and what is
needed to train it again when there are more recordings. The first line of work is in the separate `t-edge-gloves` folder.

- **Result and method:** [runs/all_recordings/REPORT.md](runs/all_recordings/REPORT.md), trained on all recordings: the model in use.
  Fable's first training: [fable/REPORT.md](fable/REPORT.md)
- **Try the model with the glove:** double-click `Try Fable model.bat`, then **Connect Bluetooth**. Needs Chrome, Edge or Brave. Nothing is saved.
- **Record new signs:** `Start recorder.bat` in the `t-edge-gloves` folder. This folder only reads those recordings.
- **Name the word of one recording:** `python tools\fable_guess.py <recording.csv>`
- **Train again, commands, data format, rules:** [AGENTS.md](AGENTS.md)
- **Hardware:** [docs/HARDWARE.md](docs/HARDWARE.md) · **Sensor tests:** [docs/FINDINGS.md](docs/FINDINGS.md) · **Firmware:** `firmware\flash.bat` (USB, COM6)

Requirements: Windows, Python 3 with numpy, pandas, scikit-learn, scipy and joblib; Arduino IDE 2 and the Adafruit BNO055 library for the firmware.
