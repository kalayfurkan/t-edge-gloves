# 4 Convolution

1,500 random filters, each 7 points long, slide along the sign: 500 on neighbouring points, 500 on every second and 500 on every fourth point. The filters are
random but always the same ones, they are never trained. Each filter gives two numbers: at how many places it responds, and its strongest response.

**Learns in training:** a linear classifier (ridge regression, strength 300) on these 3,000 numbers, and their mean and spread.

**A new recording:** the same 3,000 numbers, one score per word, the highest is the answer.

**Clean-up:** `points_50` (cut, motion). **From:** `SPECS["Convolution"]` in `tools/word_lab/models.py`.
