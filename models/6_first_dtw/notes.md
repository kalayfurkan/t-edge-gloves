# 6 The recorder's first DTW

The first model of the project. A new recording is compared with every training recording, the word of the closest one is the answer.

**Learns in training:** nothing is fitted, all training recordings are kept as templates.

**Settings:** 100 points per sign, compared moments at most 15 points apart. Cost of a moment: 0.4 x fingers + 0.4 x orientation (1 - dot product of the
quaternions squared) + 0.2 x acceleration.

**Score of a word:** minus the logarithm of the distance to its closest recording.

**Clean-up:** `first_dtw_100`. **From:** `SPECS["DTW in the recorder now"]` in `tools/word_lab/models.py`, which computes the same as `tools/dtw_core.py`.
