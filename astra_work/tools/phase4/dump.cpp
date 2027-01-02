// Host only. Serialize the fitted production path, omitting training-only metadata.
#include "../phase3/ranking.cpp"
#include <fstream>
#include <iomanip>
extern "C" EXPORT int dump(const p2::Pipeline* model, const char* path) {
    auto& m=model->packed;
    auto& center=m.centers[1];
    auto& v=model->ver[3];
    if (m.bias.size()!=50 || v.rule!=p2::REL || v.compact!=1 || v.model.w.size()!=19) return 1;
    std::ofstream out(path);
    out<<std::hexfloat;
    auto emit=[&](const char* type, const char* name, const auto& values){
        out<<"inline constexpr "<<type<<" "<<name<<"[]={\n";
        int i=0;
        for(auto x: values){
            out<<+x;
            if constexpr(std::is_floating_point_v<decltype(x)>) out<<"f";
            out<<",";
            if (++i%24==0) out<<"\n";
        }
        out<<"};\n";
    };
    emit("int16_t","proto",m.templates.codes);
    emit("float","ps",m.templates.scales);
    emit("uint16_t","ids",m.ids);
    emit("float","weights",m.weights);
    emit("int16_t","ridge",m.ridge.codes);
    emit("float","rs",m.ridge.scales);
    emit("float","bias",m.bias);
    emit("int16_t","centroid",center.table.codes);
    emit("float","cs",center.table.scales);
    emit("float","mu",center.mu);
    emit("float","inv",center.inv);
    emit("float","verifier",v.model.w);
    emit("float","params",p2::Vec{model->cal.dba,model->cal.rocket,v.model.bias});
    out<<"inline constexpr Kernel bank[]={\n";
    for(auto h:p2::make_kernels()){
        out<<"{{";
        for(auto t:h.taps) out<<+t<<",";
        out<<"},{";
        for(auto c:h.channels) out<<+c<<",";
        out<<"},"<<+h.dilation<<","<<+h.count<<","<<h.pad<<"},\n";
    }
    out<<"};\n";
    return out.flush()?0:2;
}
