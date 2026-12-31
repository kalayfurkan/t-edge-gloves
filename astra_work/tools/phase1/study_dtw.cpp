// Phase 1B: banded DTW, per-pair regularized finger adjustment and offline DBA.
#include <algorithm>
#include <cmath>
#include <limits>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

namespace {
constexpr int N = 32, D = 14, W = 4;
struct Series { float x[N][D]; };
struct Path {
    unsigned char back[N][2*W+1];
    template<class F> void walk(F visit) const {
        int i = N-1, j = N-1;
        while (i >= 0 && j >= 0) {
            visit(i, j);
            const int step = back[i][j-i+W];
            if (step != 2) --i;
            if (step != 1) --j;
        }
    }
};

float dtw(const Series& a, const Series& b, const float* w, Path* path) {
    constexpr float inf = std::numeric_limits<float>::infinity();
    float rows[2][N+1];
    auto prev = rows[0], curr = rows[1];
    std::fill(prev, prev+N+1, inf);
    prev[0] = 0;
    for (int i=0; i<N; ++i) {
        int lo = std::max(0, i-W), hi = std::min(N-1, i+W);
        curr[lo] = inf;
        if (hi < N-1) curr[hi+2] = inf;
        for (int j=lo; j<=hi; ++j) {
            float best = prev[j];
            int move = 0;
            if (prev[j+1] < best) { best = prev[j+1]; move = 1; }
            if (curr[j] < best) { best = curr[j]; move = 2; }
            if (path) path->back[i][j-i+W] = move;
            float local = 0;
            for (int d=0; d<D; ++d) {
                float delta = a.x[i][d] - b.x[j][d];
                local += w[d]*delta*delta;
            }
            curr[j+1] = best + local;
        }
        std::swap(prev, curr);
    }
    return prev[N];
}

float compare(const Series& q, const Series& t, const float* w, bool affine) {
    if (!affine) return std::sqrt(dtw(q, t, w, nullptr)/N);
    // First path determines the paired observations. Fit a gain and offset
    // toward identity per finger, then permit one realignment.
    Path path;
    dtw(q, t, w, &path);
    float xx[5]{}, sx[5]{}, xr[5]{}, sr[5]{}, n = 0;
    path.walk([&](int i, int j) {
        ++n;
        for (int d=0; d<5; ++d) {
            float x = t.x[j][d], r = q.x[i][d] - x;
            xx[d] += x*x; sx[d] += x; xr[d] += x*r; sr[d] += r;
        }
    });
    Series adjusted = t;
    float penalty = 0;
    for (int d=0; d<5; ++d) {
        // Solve the 2x2 ridge system for (gain - 1, offset).
        const float a = xx[d]+.35f*n, b = sx[d], c = 3.f*n;
        float dg = (xr[d]*c - sr[d]*b)/(a*c-b*b);
        dg = std::clamp(dg, -.30f, .30f);
        float offset = std::clamp((sr[d]-dg*b)/c, -.15f, .15f);
        penalty += n*w[d]*(.35f*dg*dg + 2*offset*offset);
        for (int j=0; j<N; ++j) adjusted.x[j][d] = (1+dg)*t.x[j][d]+offset;
    }
    return std::sqrt((dtw(q, adjusted, w, nullptr)+penalty)/N);
}

// Convert averaged rotation columns back to an orthonormal pair.
void project(float* x, const float* previous) {
    x[0] += 1; x[4] += 1;
    float* y = x+3;
    auto dot = [](float* u, float* v) { return u[0]*v[0]+u[1]*v[1]+u[2]*v[2]; };
    auto unit = [&](float* a) {
        float n = std::sqrt(dot(a, a));
        if (n < 1e-6f) return false;
        for (int k=0; k<3; ++k) a[k] /= n;
        return true;
    };
    bool ok = unit(x);
    float s = dot(x,y);
    for (int k=0; k<3; ++k) y[k] -= s*x[k];
    if (!ok || !unit(y)) {
        std::copy(previous, previous+6, x);
    } else {
        x[0] -= 1; x[4] -= 1;
    }
}
} // namespace

// Same pooled within-word residual variance as Phase 1A diagonal_weights.
// Gallery is contiguous by word for this operation only.
extern "C" EXPORT void fit_diagonal(const Series* rows, const int* sizes,
                                     int words, float* out) {
    double residual[D]{};
    for (int k=0; k<words; ++k) {
        int n = sizes[k];
        if (n > 1) {
            for (int i=0; i<N; ++i) {
                double mu[D]{};
                for (int j=0; j<n; ++j)
                    for (int d=0; d<D; ++d) mu[d] += rows[j].x[i][d];
                for (double& x : mu) x /= n;
                for (int j=0; j<n; ++j) {
                    for (int d=0; d<D; ++d) {
                        double x = rows[j].x[i][d] - mu[d];
                        residual[d] += x*x;
                    }
                }
            }
        }
        rows += n;
    }
    double total = 0;
    for (double v : residual) total += v;
    for (int d=0; d<D; ++d) {
        double base = 1. / (d < 5 ? 5 : d < 11 ? 6 : 3);
        out[d] = total ? base / (.2 + .8*residual[d]*D/total) : base;
    }
}

extern "C" EXPORT void compare_batch(const Series* q, const Series* refs, int count,
                                      const float* weights, int affine, float* out) {
    for (int j=0; j<count; ++j) out[j] = compare(*q, refs[j], weights, affine);
}

extern "C" EXPORT void prototype(const Series* refs, int count, const float* w,
                                  int iterations, Series* result) {
    // Caller orders ties by take ID. Construct in the observed feature
    // space, leaving any query-dependent affine adjustment for inference.
    float best = std::numeric_limits<float>::infinity();
    for (int k=0; k<count; ++k) {
        float sum = 0;
        for (int j=0; j<count; ++j) sum += compare(refs[k], refs[j], w, false);
        if (sum < best) { best = sum; *result = refs[k]; }
    }
    if (count == 1) return;
    for (int it=0; it<iterations; ++it) {
        Series next{};
        int matches[N]{};
        for (int k=0; k<count; ++k) {
            Path path;
            dtw(*result, refs[k], w, &path);
            path.walk([&](int i, int j) {
                ++matches[i];
                for (int d=0; d<D; ++d) next.x[i][d] += refs[k].x[j][d];
            });
        }
        for (int i=0; i<N; ++i) {
            for (float& v : next.x[i]) v /= matches[i];
            project(next.x[i]+5, result->x[i]+5);
        }
        *result = next;
    }
}
