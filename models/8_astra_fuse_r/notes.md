# 8 Astra Fuse-R

Astra's final model, "Fuse-R int16 + Relative16". Two halves score every word:
- **DTW** with one averaged template per word and person. Every template may correct the gain and offset of each finger a little and pays for it.
- **384 random filters** with a linear classifier (ridge regression).

The answer is the highest sum of 0.55 x DTW and 0.45 x filters.

**Learns in training**
- the weight of each channel, the templates (5 rounds of averaging) and the classifier
- how to bring the two halves to one scale, from four inner tests on the training recordings. The recordings of one wearing always stay together there.
- Relative16, a second small classifier that says how likely a movement is none of the words. It does not change the answer. The log has it as `sure`
  (minus the Relative16 score).

The parameters are kept as 16-bit whole numbers, as they would be on the glove's ESP32.

**Clean-up:** `astra`. **From:** `astra_work/tools/phase3`; `engine/` holds unchanged copies of its C++ files. The engine is compiled at the first start
(into `build/`, not in git) and needs `g++`. At least four wearings and four words are needed for training.
