#pragma once
// [EXAMPLE ONLY] Lightweight JSON output helpers, not installed SDK API.
#include <perception/types/results.hpp>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace perception::example {
inline std::string Quote(const std::string& value) {
    std::ostringstream out;out<<'"';
    for(unsigned char c:value) {
        if(c=='"'||c=='\\') out<<'\\'<<c;
        else if(c<32) out<<"\\u00"<<std::hex<<std::setw(2)<<std::setfill('0')<<int(c)<<std::dec;
        else out<<c;
    }
    out<<'"';return out.str();
}
// Batch historically emits null for nonfinite numbers. Other callers keep
// their existing stream formatting and validate results before publication.
inline void WriteNumber(std::ostream& out,float value,bool finite_or_null) {
    if (finite_or_null && !std::isfinite(value)) out<<"null";
    else out<<value;
}
inline void WriteDetections(std::ostream& out,const DetectionResult& result,bool finite_or_null=false) {
    out<<'[';bool first=true;
    for(const auto& d:result.objects) {
        if(!first)out<<',';
        first=false;
        const auto& b=d.box;
        out<<"{\"class_id\":"<<d.class_id<<",\"score\":";
        WriteNumber(out,d.score,finite_or_null);out<<",\"box\":[";
        const float values[]={b.center.x,b.center.y,b.center.z,b.length,b.width,b.height,b.yaw};
        for (int i=0;i<7;++i) {if (i) out<<',';WriteNumber(out,values[i],finite_or_null);}
        out<<"],\"velocity\":";
        if (d.velocity) {
            out<<'[';WriteNumber(out,d.velocity->x,finite_or_null);out<<',';
            WriteNumber(out,d.velocity->y,finite_or_null);out<<']';
        } else out<<"null";
        out<<'}';
    }
    out<<']';
}
} // namespace perception::example
