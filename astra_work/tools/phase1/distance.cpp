// Single-precision reference distances. The DTW workspace is two rows.
#include <algorithm>
#include <cmath>
#include <limits>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

namespace {
constexpr int frames = 32;

float squared(const float* a, const float* b, const float* weights, int dim) {
    float result = 0;
    for (int d = 0; d < dim; ++d) {
        const float x = a[d] - b[d];
        result += weights[d] * x * x;
    }
    return result;
}

float cosine(const float* a, const float* b, const float* weights, int dim) {
    float aa = 0, ab = 0, bb = 0;
    for (int i = 0; i < frames; ++i) {
        for (int d = 0; d < dim; ++d, ++a, ++b) {
            aa += weights[d] * *a * *a;
            ab += weights[d] * *a * *b;
            bb += weights[d] * *b * *b;
        }
    }
    if (aa == 0 || bb == 0) return aa == bb ? 0 : 1;
    return std::max(0.f, 1 - ab / std::sqrt(aa * bb));
}

float distance(const float* a, const float* b, const float* weights,
               int dim, int radius, float penalty) {
    if (radius < 0) return cosine(a, b, weights, dim);
    if (!radius) {
        float s = 0;
        for (int i = 0; i < frames; ++i)
            s += squared(a + i * dim, b + i * dim, weights, dim);
        return std::sqrt(s / frames);
    }
    constexpr float inf = std::numeric_limits<float>::infinity();
    float rows[2][frames+1];
    auto prev = rows[0], curr = rows[1];
    std::fill(prev, prev + frames + 1, inf);
    prev[0] = 0;
    for (int i = 1; i <= frames; ++i) {
        const int first = std::max(1, i - radius), last = std::min(frames, i + radius);
        curr[first-1] = inf;
        if (last < frames) curr[last+1] = inf;
        for (int j = first; j <= last; ++j) {
            float step = std::min(prev[j-1], std::min(prev[j], curr[j-1]) + penalty);
            curr[j] = step + squared(a + (i-1)*dim, b + (j-1)*dim, weights, dim);
        }
        std::swap(curr, prev);
    }
    return std::sqrt(prev[frames] / frames);
}
}  // namespace

extern "C" EXPORT void distances(const float* query, const float* templates,
                                  const int* indices, int count, const float* weights,
                                  int dim, int radius, float penalty, float* output) {
    for (int i = 0; i < count; ++i) {
        output[i] = distance(query, templates + indices[i] * frames * dim,
                             weights, dim, radius, penalty);
    }
}
