# Astra / Edge Recognition Work (`Fuse-R int16 + Relative16`)

Complete Phase 1 → Phase 4 isolated-word recognition pipeline and on-device **ESP32-S3** deployment for the 50-word T-Edge ASL sensor glove dataset (`545` valid takes in `../recordings/`).

## Summary of Results

- **Model:** `Fuse-R int16 + Relative16`
  - **Branch 1 (55%):** `DBA-Scale` — variance-weighted, Sakoe–Chiba (`±4`) DTW against 100 per-signer DBA prototypes (`32 × 14`) with regularized per-finger affine gain/offset compensation.
  - **Branch 2 (45%):** `MiniRocket-lite + Ridge` — 384 deterministic length-9 dilated ternary kernels (`1,536` features) scored by a dual-fitted primal ridge classifier.
  - **Open-set Verifier:** `Relative16` — 19-feature relative-score & compact-centroid logistic verifier.
  - **Quantization:** `int16` per-row packed prototypes, ridge weights, and centroids (`float32` scales).
- **Team 50-Word Benchmark ([docs/TEAM_BENCHMARK_RESULTS.md](docs/TEAM_BENCHMARK_RESULTS.md)):**
  - Literal team split (last take `< 20261231_000000` per word, 50 test / 463 train): **50 / 50 (100.0%)**.
  - Wearing-disjoint control (entire `(who, cal_time)` wearing of each test query excluded): **49 / 50 (98.0%)** (`hot` → `dont_like`), cross-signer zero-shot **43 / 50 (86.0%)**, 1-shot **46 / 50 (92.0%)**, 2-shot **50 / 50 (100.0%)**.
  - Open-set rejection remains the primary limitation (`46%` pooled false-accept rate at `98%` taught-word retention on the disjoint 50-word control).
- **ESP32-S3 Hardware Deployment ([docs/PHASE4_EMBEDDED_RESULTS.md](docs/PHASE4_EMBEDDED_RESULTS.md), [firmware/GloveRecognition/](../firmware/GloveRecognition/)):**
  - Enrolled on all `545` takes (`545 / 545` exact top-5 and acceptance parity between PC and embedded C++17).
  - Flash: **951,849 bytes** (`30%` of 3 MiB `app0` partition; model tables `~286 KiB`).
  - Static RAM: **75,640 bytes** (`23%`; `~152 KiB` minimum free heap while streaming BLE + running FreeRTOS inference worker on Core 0).
  - Measured on-board inference latency: **159.4 ms** median (`0` dropped 125 Hz frames over USB and Bluetooth LE).
  - `capture.h` automatic isolated-sign state machine updated with 5-frame rolling median stillness checks and relative BNO055 acceleration deltas (`accClose`) for real physical sensor noise (raw captured stream in `samples[]` untouched).

## Reports & Documentation

- [docs/PHASE1_RESULTS.md](docs/PHASE1_RESULTS.md) & [docs/PHASE1B_RESULTS.md](docs/PHASE1B_RESULTS.md) — Template-matching, DTW, DBA-Scale, and baseline open-set study.
- [docs/PHASE2_RESULTS.md](docs/PHASE2_RESULTS.md) & [docs/PHASE2B_RESULTS.md](docs/PHASE2B_RESULTS.md) — Hybrid learning (`Fuse-R`), `int16` packing, and `Relative16` verifier ([docs/PHASE2_CHAMPION.json](docs/PHASE2_CHAMPION.json)).
- [docs/FINAL_EXAM_RESULTS.md](docs/FINAL_EXAM_RESULTS.md) — One-time sealed holdout and prospective evaluation.
- [docs/TEAM_BENCHMARK_RESULTS.md](docs/TEAM_BENCHMARK_RESULTS.md) — Shared 50-word team split results.
- [docs/PHASE4_EMBEDDED_RESULTS.md](docs/PHASE4_EMBEDDED_RESULTS.md) — Physical ESP32-S3 measurements, BLE/USB protocol, and reproduction steps.
- PDF summaries in `docs/`: `T-Edge Project Summary.pdf`, `T-Edge Glove Report.pdf`, `T-Edge Technical Report.pdf`.

## Running Live Recognition & Flashing Firmware

- **Start the Live Recognition + Recorder UI** (uses `../recordings/` and `../words/` automatically):
  ```powershell
  cd astra_work
  .\Start recorder.bat
  # or: python tools\sign_server.py
  ```
  Supports **Record Training Data**, **Live Recognition — Manual** (`Space` start/stop), and **Live Recognition — Automatic** (desk-rest → sign → hold final pose → return suppression), running inference on **ESP32-S3**, **PC**, or **Compare PC & ESP32-S3**.

- **Compile & upload ESP32-S3 recognition firmware (`COM6`):**
  The identical sketch is located at both `firmware/GloveRecognition/` (repo root) and `astra_work/firmware/GloveRecognition/`:
  ```powershell
  powershell -ExecutionPolicy Bypass -File astra_work\tools\phase4\board.ps1 -Action compile
  powershell -ExecutionPolicy Bypass -File astra_work\tools\phase4\board.ps1 -Action upload -Port COM6
  ```
  *(To revert the board back to the raw streaming-only v6 firmware at any time, run `firmware\flash.bat` from the repository root.)*
