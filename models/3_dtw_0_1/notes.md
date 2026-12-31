# 3 DTW, finger values limited to 0-1

DTW compares two signs moment by moment and allows one of them to be faster in places. A new recording is compared with every training recording. The word
of the closest one is the answer.

**Learns in training:** nothing is fitted, all training recordings are kept as templates.

**Settings:** fingers : rotation : movement = 1 : 1 : 0.5, compared moments at most 8 of the 50 points apart. Finger values below 0 (open hand) or above 1
(fist) are cut off.

**Score of a word:** minus the logarithm of the distance to its closest recording.

**Clean-up:** `points_50` (01, motion). **From:** `SPECS["DTW, finger values limited to 0-1"]` in `tools/word_lab/models.py`.
