// Hardware wire representation for /api/live. Scoring still uses the PC champion.
#include "../../firmware/GloveRecognition/encode.h"
#if defined(_WIN32)
#define EDGE_API __declspec(dllexport)
#else
#define EDGE_API
#endif
static_assert(sizeof(edge::Frame)==13*4);
extern "C" EDGE_API int encode_live(const edge::Frame* frames,int count,
                                    const edge::Calibration* cal,edge::Series* output){
    return edge::encode(frames,count,*cal,*output);
}
