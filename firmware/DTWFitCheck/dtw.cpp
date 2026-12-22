#include "dtw.h"

#include <math.h>

namespace dtw {
namespace {

bool validFrame(const Frame& f) {
  for (float v : f.acceleration) {
    if (!isfinite(v) || v < -327.68f || v > 327.67f) return false;
  }
  for (float v : f.flex) {
    if (!isfinite(v) || v < 0.0f || v > 1.0f) return false;
  }
  float norm2 = 0;
  for (float v : f.quaternion) {
    if (!isfinite(v)) return false;
    norm2 += v * v;
  }
  return isfinite(norm2) && norm2 >= 1.0e-12f;
}

void normalize(Frame& f) {
  float norm2 = 0;
  for (float v : f.quaternion) norm2 += v * v;
  const float scale = 1.0f / sqrtf(norm2);
  for (float& v : f.quaternion) v *= scale;
}

bool prepared(const Frame* sequence) {
  if (!sequence) return false;
  for (size_t i = 0; i < kFrames; ++i) {
    if (!validFrame(sequence[i])) return false;
    float norm2 = 0;
    for (float v : sequence[i].quaternion) norm2 += v * v;
    if (fabsf(norm2 - 1.0f) > 1.0e-4f) return false;
  }
  return true;
}

bool validConfig(const Config& c) {
  const float total = c.accelerationWeight + c.flexWeight + c.orientationWeight;
  return c.radius < kFrames && isfinite(c.accelerationWeight) &&
         isfinite(c.flexWeight) && isfinite(c.orientationWeight) &&
         c.accelerationWeight >= 0 && c.flexWeight >= 0 &&
         c.orientationWeight >= 0 && isfinite(total) && total > 0;
}

float localCost(const Frame& a, const Frame& b, const Config& c) {
  float acceleration = 0, flex = 0, dot = 0;
  for (size_t i = 0; i < 3; ++i) {
    const float d = (a.acceleration[i] - b.acceleration[i]) / 9.80665f;
    acceleration += d * d;
  }
  for (size_t i = 0; i < 5; ++i) {
    const float d = a.flex[i] - b.flex[i];
    flex += d * d;
  }
  for (size_t i = 0; i < 4; ++i) dot += a.quaternion[i] * b.quaternion[i];
  dot = fmaxf(-1.0f, fminf(1.0f, dot));
  return c.accelerationWeight * (acceleration / 3.0f) +
         c.flexWeight * (flex / 5.0f) +
         c.orientationWeight * (1.0f - dot * dot);
}

bool better(const Match& a, const Match& b) {
  return b.word == kNoWord || a.score < b.score ||
         (a.score == b.score && a.word < b.word);
}

void consider(Result& result, const Match& candidate) {
  if (candidate.word == result.best.word) {
    if (candidate.score < result.best.score) result.best = candidate;
  } else if (candidate.word == result.runnerUp.word) {
    if (candidate.score < result.runnerUp.score) result.runnerUp = candidate;
    if (better(result.runnerUp, result.best)) {
      const Match old = result.best;
      result.best = result.runnerUp;
      result.runnerUp = old;
    }
  } else if (better(candidate, result.best)) {
    result.runnerUp = result.best;
    result.best = candidate;
  } else if (better(candidate, result.runnerUp)) {
    result.runnerUp = candidate;
  }
}

}  // namespace

Status prepare(const Frame* input, size_t count, Frame* output) {
  if (!input || !output || count < 2 || count > kMaxInputFrames) {
    return Status::InvalidLength;
  }
  // Disallow overlap: a previous output frame must never overwrite input.
  const uintptr_t inBegin = reinterpret_cast<uintptr_t>(input);
  const uintptr_t outBegin = reinterpret_cast<uintptr_t>(output);
  if (inBegin < outBegin + kFrames * sizeof(Frame) &&
      outBegin < inBegin + count * sizeof(Frame)) return Status::InvalidSample;
  for (size_t i = 0; i < count; ++i) {
    if (!validFrame(input[i])) return Status::InvalidSample;
  }

  const float step = static_cast<float>(count - 1) / (kFrames - 1);
  const float support = fmaxf(1.0f, step);
  for (size_t j = 0; j < kFrames; ++j) {
    if (j == 0 || j == kFrames - 1) {
      output[j] = input[j == 0 ? 0 : count - 1];
      normalize(output[j]);
      continue;
    }
    const float position = j * step;
    const int first = static_cast<int>(fmaxf(0, ceilf(position - support)));
    const int last = static_cast<int>(fminf(count - 1, floorf(position + support)));
    Frame reference = input[static_cast<size_t>(position + 0.5f)];
    normalize(reference);
    Frame value = {};
    float total = 0;
    for (int i = first; i <= last; ++i) {
      const float weight = fmaxf(0, 1.0f - fabsf(position - i) / support);
      if (weight == 0) continue;
      Frame sample = input[i];
      normalize(sample);
      float dot = 0;
      for (size_t k = 0; k < 4; ++k) dot += reference.quaternion[k] * sample.quaternion[k];
      const float sign = dot < 0 ? -1.0f : 1.0f;
      for (size_t k = 0; k < 3; ++k) value.acceleration[k] += weight * sample.acceleration[k];
      for (size_t k = 0; k < 5; ++k) value.flex[k] += weight * sample.flex[k];
      for (size_t k = 0; k < 4; ++k) value.quaternion[k] += weight * sign * sample.quaternion[k];
      total += weight;
    }
    if (!(total > 0)) return Status::InvalidSample;
    for (float& v : value.acceleration) v /= total;
    for (float& v : value.flex) v = fmaxf(0, fminf(1, v / total));
    for (float& v : value.quaternion) v /= total;
    if (!validFrame(value)) return Status::InvalidSample;
    normalize(value);
    output[j] = value;
  }
  return Status::Ok;
}

Status pack(const Frame* input, PackedFrame* output) {
  if (!input || !output) return Status::InvalidSample;
  for (size_t i = 0; i < kFrames; ++i) {
    if (!validFrame(input[i])) return Status::InvalidSample;
    Frame f = input[i];
    normalize(f);
    for (size_t c = 0; c < kChannels; ++c) {
      const float value = c < 3 ? f.acceleration[c] * 100.0f :
                          c < 8 ? f.flex[c - 3] * 32767.0f :
                                  f.quaternion[c - 8] * 16384.0f;
      const long rounded = lroundf(value);
      if (rounded < -32768 || rounded > 32767) return Status::InvalidSample;
      output[i].value[c] = static_cast<int16_t>(rounded);
    }
  }
  return Status::Ok;
}

Status unpack(const PackedFrame* input, Frame* output) {
  if (!input || !output) return Status::InvalidTemplate;
  for (size_t i = 0; i < kFrames; ++i) {
    Frame& f = output[i];
    for (size_t c = 0; c < 3; ++c) f.acceleration[c] = input[i].value[c] / 100.0f;
    for (size_t c = 0; c < 5; ++c) f.flex[c] = input[i].value[c + 3] / 32767.0f;
    for (size_t c = 0; c < 4; ++c) f.quaternion[c] = input[i].value[c + 8] / 16384.0f;
    if (!validFrame(f)) return Status::InvalidTemplate;
    normalize(f);
  }
  return Status::Ok;
}

Status distance(const Frame* a, const Frame* b, Workspace& ws,
                float& score, const Config& config) {
  score = INFINITY;
  if (!validConfig(config)) return Status::InvalidConfig;
  if (!prepared(a) || !prepared(b)) return Status::InvalidSample;
  Config weights = config;
  const float total = config.accelerationWeight + config.flexWeight + config.orientationWeight;
  weights.accelerationWeight /= total;
  weights.flexWeight /= total;
  weights.orientationWeight /= total;
  float* previous = ws.rows[0];
  float* current = ws.rows[1];
  for (size_t j = 0; j <= kFrames; ++j) previous[j] = INFINITY;
  previous[0] = 0;
  for (size_t i = 1; i <= kFrames; ++i) {
    for (size_t j = 0; j <= kFrames; ++j) current[j] = INFINITY;
    const size_t first = i > config.radius ? i - config.radius : 1;
    const size_t last = i + config.radius < kFrames ? i + config.radius : kFrames;
    for (size_t j = first; j <= last; ++j) {
      const float before = fminf(previous[j - 1], fminf(previous[j], current[j - 1]));
      current[j] = localCost(a[i - 1], b[j - 1], weights) + before;
    }
    float* temp = previous;
    previous = current;
    current = temp;
  }
  score = previous[kFrames] / kFrames;
  return Status::Ok;
}

Status recognize(Workspace& ws, size_t templateCount, TemplateReader reader,
                 void* context, Result& result, const Config& config) {
  result = Result();
  if (!templateCount) return Status::NoTemplates;
  if (templateCount > kMaxTemplates) return Status::InvalidLength;
  if (!reader) return Status::ReadFailed;
  if (!validConfig(config)) return Status::InvalidConfig;
  if (!prepared(ws.query)) return Status::InvalidSample;
  Result pending;
  for (size_t index = 0; index < templateCount; ++index) {
    uint16_t word = kNoWord;
    if (!reader(context, index, word, ws.packed)) return Status::ReadFailed;
    if (word == kNoWord) return Status::InvalidTemplate;
    Status status = unpack(ws.packed, ws.candidate);
    if (status != Status::Ok) return status;
    float score;
    status = distance(ws.query, ws.candidate, ws, score, config);
    if (status != Status::Ok) return status;
    consider(pending, Match{word, score});
    ++pending.compared;
  }
  result = pending;
  return Status::Ok;
}

const char* statusName(Status status) {
  switch (status) {
    case Status::Ok: return "OK";
    case Status::InvalidLength: return "INVALID_LENGTH";
    case Status::InvalidSample: return "INVALID_SAMPLE";
    case Status::InvalidConfig: return "INVALID_CONFIG";
    case Status::InvalidTemplate: return "INVALID_TEMPLATE";
    case Status::NoTemplates: return "NO_TEMPLATES";
    case Status::ReadFailed: return "READ_FAILED";
  }
  return "UNKNOWN_STATUS";
}

}  // namespace dtw
