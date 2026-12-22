#pragma once

#include <stddef.h>
#include <stdint.h>

namespace dtw {

constexpr size_t kFrames = 100;
constexpr size_t kMaxInputFrames = 200;
constexpr size_t kChannels = 12;
constexpr size_t kWords = 200;
constexpr size_t kTemplatesPerWord = 3;
constexpr size_t kMaxTemplates = kWords * kTemplatesPerWord;
constexpr uint16_t kNoWord = 0xffff;
constexpr size_t kBankHeaderBytes = 64;
constexpr size_t kRecordHeaderBytes = 16;

struct Frame {
  float acceleration[3];  // BNO055 linear acceleration, m/s^2, sensor axes.
  float flex[5];          // Calibrated [0, 1]; absolute shape is retained.
  float quaternion[4];   // w,x,y,z; prepare() normalizes these.
};

struct PackedFrame {
  int16_t value[kChannels];  // Accel x100, flex x32767, quaternion x16384.
};

struct Workspace {
  Frame incoming[kMaxInputFrames];
  Frame query[kFrames];
  Frame candidate[kFrames];
  PackedFrame packed[kFrames];
  float rows[2][kFrames + 1];
};

static_assert(sizeof(Frame) == 48, "Unexpected frame layout");
static_assert(sizeof(PackedFrame) == 24, "Unexpected packed frame layout");
static_assert(sizeof(Workspace) == 22408, "Update the memory budget");
static_assert(sizeof(Workspace) <= 32 * 1024, "Recognizer exceeds buffer budget");

constexpr size_t kTemplatePayloadBytes = kFrames * sizeof(PackedFrame);
constexpr size_t bankBytes(size_t templateCount) {
  return kBankHeaderBytes + templateCount * (kRecordHeaderBytes + kTemplatePayloadBytes);
}

enum class Status {
  Ok, InvalidLength, InvalidSample, InvalidConfig, InvalidTemplate,
  NoTemplates, ReadFailed
};

struct Config {
  size_t radius = 15;
  float accelerationWeight = 1.0f / 3.0f;
  float flexWeight = 1.0f / 3.0f;
  float orientationWeight = 1.0f / 3.0f;
};

struct Match {
  uint16_t word = kNoWord;
  float score = 0;
};

struct Result {
  Match best;
  Match runnerUp;  // Always a different word, if one exists.
  size_t compared = 0;
};

// The reader fills exactly kFrames packed frames. It must not change ws.query
// or ws.rows. The dummy reader uses a small fixture; future readers can load
// one record from the reserved flash partition through this same interface.
using TemplateReader = bool (*)(void* context, size_t index, uint16_t& word,
                               PackedFrame* destination);

// Input and output must not overlap. Input times are uniformly spaced.
// Preserves endpoints; applies a triangular low-pass kernel when reducing
// length, and shortest-hemisphere quaternion interpolation/normalization.
Status prepare(const Frame* input, size_t count, Frame* output);
Status pack(const Frame* input, PackedFrame* output);
Status unpack(const PackedFrame* input, Frame* output);
Status distance(const Frame* a, const Frame* b, Workspace& ws,
                float& score, const Config& config = Config());
Status recognize(Workspace& ws, size_t templateCount, TemplateReader reader,
                 void* context, Result& result, const Config& config = Config());
const char* statusName(Status status);

}  // namespace dtw
