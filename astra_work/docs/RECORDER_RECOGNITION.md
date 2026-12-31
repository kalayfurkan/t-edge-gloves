# Recorder recognition

The [recorder](../web/sign_recorder.html) requests a prediction after a successful save and when a saved take opens. This runs on the local Python server. Folder-only mode retains its existing behavior. Saving, waveform display and calibration do not depend on successful prediction.

The top word and three alternatives show softmax probabilities over taught labels only. **Low confidence / unknown** means the verifier score exceeded the frozen cutoff, even if one taught word dominates. Hover over the result for the score, cutoff and inference time. Passing the threshold does not guarantee a sign is taught. See [final rejection results](FINAL_EXAM_RESULTS.md).

## Local API

`POST /api/classify` accepts a JSON object with the folder name in `word` and the saved CSV filename in `name`. The word is used to locate the recording. The inference function receives only its encoded measurements.

| Response field | Meaning |
|---|---|
| predicted_word | Highest fused score, even on rejection |
| top5 | Five ordered objects with word and probability. Probabilities use the entire gallery vocabulary |
| accepted | True when score ≤ threshold |
| score, threshold, policy | Relative16 nonconformity, applied cutoff and frozen policy |
| inference_ms | Native inference and ranking on the cached encoded vector |
| total_ms | Snapshot scan, any necessary encoding and model fit, and inference after obtaining the service lock |
| gallery_size, calibration_size | Eligible final references and separate calibration observations used before refit |
| cache_hit, skipped, excluded_wearing | Model reuse, invalid pairs skipped during decoding and query exclusion |

The recorder warms the full model in the background. A C++17 compiler (`g++` or `CXX`) is needed for the first local build of the [ranking bridge](../tools/phase3/ranking.cpp). It includes the pinned engine directly. Compiled binaries are cached in `build/phase3/`. The service checks the champion manifest and frozen input hashes before loading the bridge.

## Enrollment and evaluation boundaries

The [live service](../tools/phase3/live.py) is independent of the [one-time exam](FINAL_EXAM_RESULTS.md). It can enroll all valid recordings, including former exam data. For a saved query it excludes every take in the same signer and calibration session, and identical CSV copies across sessions. A first take in a new wearing can reuse the previously warmed fit. Additional takes from that wearing can reuse the same references. A changed eligible snapshot triggers refitting. The cache holds up to five fits and checks names, modification times and sizes of both files.

For two signers, the development Pool reservation sessions are used where available, with the registered backups when needed. Single-signer enrollment uses Same. For a new signer without registered reservations, the earliest session can serve as a reserve if another session exists. The calibration model excludes reserved wearings. Only taught reserved scores enter the rank statistic. The deployment model then refits on every eligible take and supplies the out-of-wearing anchors. It uses the frozen Quarter or Mid formula. This all-data refit is specific to the recorder. The exam always kept reserved wearings outside the final gallery.

Offline checks use a temporary copy on a loopback test port. They cover saved-file requests, error responses, cache changes, agreement with the frozen inference ABI and replay of sensor frames with Node and DOM stand-ins. No physical glove or ESP32 execution was performed.

```powershell
python -m unittest discover -s tools/phase3 -v
```
