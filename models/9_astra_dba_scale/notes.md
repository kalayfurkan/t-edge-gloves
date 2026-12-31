# 9 Astra DBA-Scale

Astra's earlier model, "DBA-Scale + Joint": DTW with one averaged template per word and person. Every template may correct the gain and offset of each finger a
little to fit the recording, and pays for it. The word of the closest template is the answer.

**Learns in training**
- the weight of each channel, from how much it varies between recordings of the same word
- the templates (5 rounds of averaging, started from the most typical recording)
- how far recordings of one word usually are from each other. This is only used for `sure`: minus the Joint score = distance / usual distance x (distance /
  distance of the second-best word).

**Score of a word:** minus the distance to its closest template.

**Clean-up:** `astra`. **From:** `Gallery` with the variant `DBA-Scale` in `astra_work/tools/phase1/study_match.py`; `engine/study_dtw.cpp` is an unchanged
copy. The engine is compiled at the first start (into `build/`, not in git) and needs `g++`.
