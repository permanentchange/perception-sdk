#pragma once
// CPU reference and GPU path deliberately use the same per-candidate math.
#include "core.hpp"
#include <cmath>

#ifdef __CUDACC__
#define CP_HD __host__ __device__
#else
#define CP_HD
#endif
namespace perception::centerpoint {
struct DecodeParameters {
    float range[6], post_range[6], voxel[3];
    int stride, width, height;
    float score_threshold;
    bool log_dimensions, physical_velocity;
};
struct HeadPointers { const float *reg, *height, *dim, *rot, *vel, *heat; };
CP_HD inline bool IsFinite(float x) {
#ifdef __CUDA_ARCH__
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}
CP_HD inline float WrapYaw(float x) {
    constexpr float pi=3.14159265358979323846f;
    float r=fmodf(x+pi,2*pi); if(r<0) r+=2*pi; return r-pi;
}
CP_HD inline Candidate DecodeOne(const DecodeParameters& p,const HeadPointers& h,
                                 int label,int cls,std::size_t index,std::uint64_t ordinal) {
    Candidate a; a.ordinal=ordinal; a.label=label;
    const std::size_t hw=std::size_t(p.width)*p.height;
    const float heat=h.heat[std::size_t(cls)*hw+index];
    if(!IsFinite(heat)) return a;
    a.score=heat>=0?1.0f/(1.0f+expf(-heat)):expf(heat)/(1.0f+expf(heat));
    if(a.score<=p.score_threshold) { a.score=-1; return a; }
    a.box[0]=(float(index%p.width)+h.reg[index])*p.stride*p.voxel[0]+p.range[0];
    a.box[1]=(float(index/p.width)+h.reg[hw+index])*p.stride*p.voxel[1]+p.range[1];
    a.box[2]=h.height[index]; a.valid=true;
    for(int d=0;d<3;++d) {
        const float v=h.dim[std::size_t(d)*hw+index];
        a.box[3+d]=p.log_dimensions?expf(fminf(20.0f,fmaxf(-20.0f,v))):v;
        a.valid=a.valid && IsFinite(v) && IsFinite(a.box[d]) && IsFinite(a.box[3+d]) &&
            a.box[3+d]>0 && a.box[d]>=p.post_range[d] && a.box[d]<=p.post_range[d+3];
    }
    const float sn=h.rot[index],cs=h.rot[hw+index];
    a.valid=a.valid && IsFinite(sn) && IsFinite(cs) && (sn!=0 || cs!=0);
    a.box[6]=WrapYaw(atan2f(sn,cs));
    if(p.physical_velocity && h.vel) {
        a.vx=h.vel[index]; a.vy=h.vel[hw+index]; a.velocity_valid=IsFinite(a.vx)&&IsFinite(a.vy);
    }
    return a;
}
inline DecodeParameters MakeDecodeParameters(const Model& m,int w,int h) {
    DecodeParameters p{};
    for(int i=0;i<6;++i) {p.range[i]=m.range[i]; p.post_range[i]=m.post_range[i];}
    for(int i=0;i<3;++i) p.voxel[i]=m.voxel[i];
    p.stride=m.stride; p.width=w; p.height=h; p.score_threshold=m.decode_threshold;
    p.log_dimensions=m.log_dimensions; p.physical_velocity=m.physical_velocity;
    return p;
}
} // namespace perception::centerpoint
#undef CP_HD
