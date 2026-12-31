#pragma once
#include <array>
#include <cstdint>
#include <vector>

// Inputs are frozen Phase 1B Series. Every transform below is per take.
namespace { namespace p2 {
using Vec = std::vector<float>;
using Mat = std::vector<Vec>;
constexpr int kernels = 384, rocket_size = kernels*4, interval_size = 8*D*7+D+3*5*6;
struct Kernel {
    int8_t taps[9], channels[3], dilation, count;
    bool pad;
};
inline std::array<Kernel, kernels> make_kernels() {
    std::array<Kernel,kernels> out{};
    uint32_t state = 0x6f43ba21u;
    auto draw = [&]() {
        state ^= state<<13; state ^= state>>17; state ^= state<<5;
        return state;
    };
    for (int k=0; k<kernels; ++k) {
        auto& h = out[k];
        h.dilation = 1 + k%4;
        h.pad = h.dilation==4 || (draw()&1);
        h.count = 1 + draw()%3;
        for (int i=0; i<h.count; ++i) {
            int c;
            do { c = draw()%(D*2); }
            while (std::find(h.channels,h.channels+i,c)!=h.channels+i);
            h.channels[i] = c;
        }
        std::fill_n(h.taps,9,-1);
        for (int i=0; i<3; ++i) {
            int t;
            do { t = draw()%9; } while (h.taps[t]!=-1);
            h.taps[t] = 2;
        }
    }
    return out;
}

inline Vec rocket(const Series& s) {
    static const auto bank = make_kernels();
    float data[2*D][N];
    for (int d=0; d<D; ++d) for (int i=0; i<N; ++i) {
        data[d][i] = s.x[i][d];
        data[D+d][i] = s.x[std::min(i+1,N-1)][d]-s.x[std::max(i-1,0)][d];
    }
    Vec f;
    f.reserve(rocket_size);
    for (const Kernel& h : bank) {
        float projection[N+32]{};
        for (int j=0; j<h.count; ++j)
            for (int i=0; i<N; ++i) projection[16+i] += data[h.channels[j]][i];
        int border = h.pad ? 0 : 4*h.dilation;
        float peak = -1.e20f;
        int below = 0, pos = 0, above = 0;
        for (int i=border; i<N-border; ++i) {
            float x = 0;
            for (int j=0; j<9; ++j) x += h.taps[j]*projection[16+i+(j-4)*h.dilation];
            x /= 3.f*h.count;
            below += x>-.15f; pos += x>0; above += x>.15f;
            peak = std::max(peak,x);
        }
        float n = N-2*border;
        f.insert(f.end(), {below/n, pos/n, above/n, peak});
    }
    return f;
}

inline Vec intervals(const Series& s) {
    Vec f;
    f.reserve(interval_size);
    constexpr int windows[][2] = {{0,32},{0,16},{16,32},{0,8},{8,16},{16,24},{24,32},{28,32}};
    for (auto& window : windows) {
        int a = window[0], n = window[1]-a;
        for (int d=0; d<D; ++d) {
            float x[N], sum=0, energy=0, slope=0, speed=0;
            for (int j=0; j<n; ++j) {
                x[j] = s.x[a+j][d];
                sum += x[j]; energy += x[j]*x[j];
                slope += (j-.5f*(n-1))*x[j];
                if (j) speed += std::abs(x[j]-x[j-1]);
            }
            std::sort(x,x+n);
            auto quant = [&](float p) {
                float k = (n-1)*p;
                int i = int(k);
                return x[i]+(k-i)*(x[i+1]-x[i]);
            };
            f.insert(f.end(), {quant(.1f),quant(.5f),quant(.9f),sum/n,
                               slope*12/(n*(n+1)),energy/n,speed/(n-1)});
        }
    }
    f.insert(f.end(),s.x[N-1],s.x[N-1]+D);
    for (int a : {0,16,28}) for (int d=0; d<5; ++d) for (int j=5; j<11; ++j) {
        float sum=0;
        for (int i=a; i<N; ++i) sum += s.x[i][d]*s.x[i][j];
        f.push_back(sum/(N-a));
    }
    return f;
}
}} // private p2 implementation
