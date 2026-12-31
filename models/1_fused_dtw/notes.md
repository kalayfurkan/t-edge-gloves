# 1 Fused DTW

DTW compares two signs moment by moment and allows one of them to be faster in places. This model keeps one averaged template per word, for both people
together, and corrects the finger values before it compares.

**Learns in training**
- One finger scale (gain and offset per finger) for every wearing, from the words the wearings share. It needs the calibration time of the training
  recordings for that.
- One averaged template per word (3 rounds of DTW averaging), started from the most typical recording. Scales and templates improve each other 4 times.

**A new recording**
- Half of the difference between its flat hand at the start and the usual flat hand is taken off.
- It is compared with every template. Every word may correct each finger a little further but pays for it. The lowest cost is the answer.

**Settings:** fingers : rotation : movement = 1 : 1 : 0.5, compared moments at most 16% of the sign apart, finger values limited to -0.25..1.25.

**Clean-up:** `points_50` (lin, rest, motion). **From:** `SPECS["Fused DTW"]` in `tools/word_lab/models.py`.
