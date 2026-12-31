# 7 Fable's model

Every recording becomes 133 numbers: the mean finger bend (40), tilt (24) and direction (32) in 8 equal parts of the movement, and 37 numbers about how lively
the movement is. Linear discriminant analysis draws the borders between the words.

**Learns in training:** mean and spread of the 133 numbers, the mean of every word, and one shared covariance (shrinkage chosen automatically, Ledoit-Wolf).

**A new recording:** one score per word, the highest is the answer. `sure` is the highest probability; Fable's report warns that it is often near 1 for wrong
answers too.

**Clean-up:** `fable`. The calibration is not used, the flat hand at the start is the reference.
**From:** the final recipe in `fable_work/runs/all_recordings/work/common.py`. Report: `fable_work/runs/all_recordings/REPORT.md`.
