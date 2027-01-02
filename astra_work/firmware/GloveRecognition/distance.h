// Generated frozen DTW subset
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

