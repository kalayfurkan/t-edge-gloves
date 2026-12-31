# T-Edge ASL Sensor Glove

A left-hand sensor glove for American Sign Language (ASL) recognition: conductive-thread bend sensors on 5 fingers, a BNO055 IMU for 3D hand orientation and linear acceleration, and a raw 125 Hz data stream from an ESP32-S3 over Bluetooth LE or USB.

**Start recording / viewing takes:** double-click `Start recorder.bat` (or run `python tools\sign_server.py`), then in Chrome or Edge click **Connect Bluetooth** and **Calibrate (5 rounds)** (optionally followed by **Calibrate thumb**). If the ASL word browser is present in `words/`, it opens alongside the recorder.

- **Project context, dataset & working rules:** [AGENTS.md](AGENTS.md)
- **Hardware & circuit:** [docs/HARDWARE.md](docs/HARDWARE.md)
- **Sensor tests & findings:** [docs/FINDINGS.md](docs/FINDINGS.md)
- **Firmware build & upload:** `firmware\flash.bat` (USB, COM6)

Requirements: Windows, Python 3 for the recorder server and diagnostic tools; Arduino IDE 2 and the Adafruit BNO055 library for building firmware.
