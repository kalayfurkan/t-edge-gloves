# Plan written before the test set was opened

Written 2026-12-29, after all development experiments and before any test recording was read.

**Chosen recipe (will not be changed after seeing test results)**
- Cleaning: running upper quantile on the flex voltages; flex as fractional voltage drop relative to the
  recording's own flat-hand start; orientation turned so the fingers point along +x at the start.
- Features (133): movement from onset to end cut into 8 time slices; per slice the 5 finger bends,
  the tilt (3) and the heading-aligned finger/back-of-hand directions (4); plus movement statistics.
- Model: standardise + linear discriminant analysis with automatic shrinkage.
- Trained on the 183 development recordings, evaluated once on the 68 test recordings.

**Main result**: accuracy on all 68 test recordings, with 95 % Wilson interval; also per person and per word.

**Secondary analyses fixed in advance (information only; they cannot change the choice)**
1. person_1 test words whose dev recordings are all from another day (new day) vs. the same evening.
2. person_2 test words that person_2 also has in dev (one recording, two days earlier) vs. words the model
   has only ever seen from person_1.
3. Person transfer: same recipe trained on person_1's dev recordings only, tested on person_2's test recordings.
4. Two models that were not chosen, for comparison: extra trees, and the average of LDA and extra trees.
5. How many test recordings are predicted as one of the 14 single-recording words.
