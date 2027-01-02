# 2 DTW and convolution, averaged

Two models score every word. For every recording both lists of scores are brought to mean 0 and spread 1, then added. The highest sum is the answer.

- **DTW:** the same as model 3 (finger values limited to 0-1, every training recording is a template).
- **Convolution:** the same as model 4, but each finger is measured on its own range within the recording. So this half does not need the calibration.

**Learns in training:** the linear classifier of the convolution. The DTW only keeps the training recordings.

**Clean-up:** `points_50` (01, own, motion). **From:** `SPECS["DTW and convolution, averaged"]` in `tools/word_lab/models.py`.
