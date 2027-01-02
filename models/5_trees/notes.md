# 5 Trees

Every recording becomes 1,598 numbers: how high and low each of the 17 channels goes, and how fast it changes, in the whole sign, its halves, quarters and
eighths (quantiles).

**Learns in training:** 300 extra trees. Their random choices are the same every time (`random_state=0`).

**A new recording:** the share of the trees that vote for a word is its score (as a logarithm). The highest is the answer.

**Clean-up:** `points_50` (cut, motion). **From:** `SPECS["Trees"]` in `tools/word_lab/models.py`.
