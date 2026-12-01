// CenterPoint decode/grouped-NMS semantics adapted from lidar-inference-tool
// 9e7d2f759f05c182f9bb85749957b8b957a72cad (MIT).
// Copyright (c) 2026 lidar-inference-tool contributors.
// See third_party/licenses/lidar-inference-tool.LICENSE.
#include "core.hpp"
#include "decode_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <set>
#include <stdexcept>
#include <type_traits>

namespace perception::centerpoint {
namespace {
Status bad(const std::string& text) { return {ErrorCode::InvalidArgument, text}; }
Status config_bad(const std::string& text) { return {ErrorCode::InvalidConfig, text}; }
bool finite(float x) { return std::isfinite(x); }
bool name_ok(const std::string& s) {
    const auto lower=[](char c) { return c>='a' && c<='z'; };
    return !s.empty() && lower(s.front()) && std::all_of(s.begin(),s.end(),[&](char c) {
        return lower(c) || (c>='0' && c<='9') || c=='_';
    });
}
bool box_ok(const Box3D& b) {
    return finite(b.center.x) && finite(b.center.y) && finite(b.center.z) &&
        finite(b.length) && finite(b.width) && finite(b.height) && finite(b.yaw) &&
        b.length>0 && b.width>0 && b.height>0;
}
float wrap(float x) {
    constexpr float pi=3.14159265358979323846f;
    float r=std::fmod(x+pi,2*pi);
    if(r<0) r+=2*pi;
    return r-pi;
}
bool before(const Candidate& a,const Candidate& b) {
    return a.score>b.score || (a.score==b.score && a.ordinal<b.ordinal);
}
template<class T> float read_number(const unsigned char* p) {
    T v{}; std::memcpy(&v,p,sizeof(v)); return static_cast<float>(v);
}
float read_field(const unsigned char* p, ScalarType t) {
    switch(t) {
    case ScalarType::Int8: return read_number<std::int8_t>(p);
    case ScalarType::UInt8: return read_number<std::uint8_t>(p);
    case ScalarType::Int16: return read_number<std::int16_t>(p);
    case ScalarType::UInt16: return read_number<std::uint16_t>(p);
    case ScalarType::Int32: return read_number<std::int32_t>(p);
    case ScalarType::UInt32: return read_number<std::uint32_t>(p);
    case ScalarType::Int64: return read_number<std::int64_t>(p);
    case ScalarType::UInt64: return read_number<std::uint64_t>(p);
    case ScalarType::Float32: return read_number<float>(p);
    case ScalarType::Float64: return read_number<double>(p);
    }
    throw std::invalid_argument("invalid scalar type");
}
struct P { double x,y; };
double cross(P a,P b,P p) { return (b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x); }
std::vector<P> corners(const Candidate& a) {
    const double c=std::cos(a.box[6]),s=std::sin(a.box[6]);
    std::vector<P> out;
    for(const P p : {P{-1,-1},P{1,-1},P{1,1},P{-1,1}}) {
        const double x=p.x*a.box[3]*0.5,y=p.y*a.box[4]*0.5;
        out.push_back({a.box[0]+c*x-s*y,a.box[1]+s*x+c*y});
    }
    return out;
}
double intersection(const Candidate& a,const Candidate& b) {
    auto poly=corners(a); const auto clip=corners(b);
    for(std::size_t i=0;i<clip.size() && !poly.empty();++i) {
        const P u=clip[i],v=clip[(i+1)%clip.size()];
        std::vector<P> next;
        P prev=poly.back(); double dp=cross(u,v,prev);
        for(P cur:poly) {
            const double dc=cross(u,v,cur);
            if((dc>=0)!=(dp>=0)) {
                const double f=dp/(dp-dc);
                next.push_back({prev.x+f*(cur.x-prev.x),prev.y+f*(cur.y-prev.y)});
            }
            if(dc>=0) next.push_back(cur);
            prev=cur; dp=dc;
        }
        poly=std::move(next);
    }
    double area=0;
    // Translation-invariant triangulation avoids cancellation far from the origin.
    for(std::size_t i=1;i+1<poly.size();++i) area+=cross(poly[0],poly[i],poly[i+1]);
    return std::abs(area)*0.5;
}
} // namespace

bool CheckedMultiply(std::size_t a,std::size_t b,std::size_t& result) noexcept {
    if(b && a>std::numeric_limits<std::size_t>::max()/b) return false;
    result=a*b; return true;
}
std::size_t ScalarBytes(ScalarType type) noexcept {
    switch(type) {
    case ScalarType::Int8: case ScalarType::UInt8: return 1;
    case ScalarType::Int16: case ScalarType::UInt16: return 2;
    case ScalarType::Int32: case ScalarType::UInt32: case ScalarType::Float32: return 4;
    case ScalarType::Int64: case ScalarType::UInt64: case ScalarType::Float64: return 8;
    }
    return 0;
}
std::array<int,3> GridSize(const Model& m) {
    std::array<int,3> g{};
    for(int i=0;i<3;++i) g[i]=static_cast<int>(std::llround((double(m.range[i+3])-m.range[i])/m.voxel[i]));
    return g;
}
// Shape folding rule retained from the original CenterPoint voxel head executor.
Status NormalizeHeadShape(const std::vector<std::int64_t>& expected,
                          const std::vector<std::int64_t>& sparse,std::vector<std::int64_t>& out) {
    if(expected.empty() || sparse.empty() || sparse[0]!=1) return bad("invalid head/sparse shape");
    for(auto n:sparse) if(n<=0 || n>std::numeric_limits<int>::max()) return bad("invalid sparse dimension");
    for(auto n:expected) if(n==0 || n< -1 || n>std::numeric_limits<int>::max()) return bad("invalid head dimension");
    auto actual=sparse;
    if(expected.size()==4 && sparse.size()==5) {
        if(sparse[1]>std::numeric_limits<int>::max()/sparse[2]) return bad("folded channel overflow");
        actual={sparse[0],sparse[1]*sparse[2],sparse[3],sparse[4]};
    }
    if(actual.size()!=expected.size()) return bad("incompatible head rank");
    for(std::size_t i=0;i<actual.size();++i) if(expected[i]>0 && expected[i]!=actual[i]) return bad("incompatible head shape");
    out=std::move(actual); return {};
}
Status ValidateModel(const Model& m) {
    if(m.sparse_onnx.empty() || m.head_engine.empty() || m.head_input.empty()) return config_bad("missing model files/input name");
    if(!m.head_input_shape.empty()) {
        if((m.head_input_shape.size()!=4 && m.head_input_shape.size()!=5) || m.head_input_shape[0]!=1)
            return config_bad("head input shape must be NCHW/NCDHW with batch 1");
        for(auto n:m.head_input_shape) if(n<=0 || n>std::numeric_limits<int>::max()) return config_bad("invalid head input dimension");
    }
    if(m.topk_policy!=TopKPolicy::HeatmapThenFilter && m.topk_policy!=TopKPolicy::FilterThenTopK)
        return config_bad("unknown Top-K policy");
    if(m.nms!=NmsMetric::IoU && m.nms!=NmsMetric::IntersectionOverMin && m.nms!=NmsMetric::Circle)
        return config_bad("unknown NMS metric");
    if(m.features.size()<3 || m.features.size()>32 || m.features[0].name!="x" ||
        m.features[1].name!="y" || m.features[2].name!="z") return config_bad("features must start XYZ and contain 3..32 scalars");
    std::set<std::string> feature_names;
    for(std::size_t i=0;i<m.features.size();++i) {
        const auto& f=m.features[i];
        if(!name_ok(f.name) || !feature_names.insert(f.name).second ||
           (f.fill && (!finite(*f.fill) || i<3))) return config_bad("invalid model feature/default");
    }
    for(int i=0;i<3;++i) {
        if(!finite(m.range[i]) || !finite(m.range[i+3]) || m.range[i]>=m.range[i+3] ||
           !finite(m.post_range[i]) || !finite(m.post_range[i+3]) || m.post_range[i]>m.post_range[i+3] ||
           !finite(m.voxel[i]) || m.voxel[i]<=0) return config_bad("invalid spatial range/voxel");
        const double n=(double(m.range[i+3])-m.range[i])/m.voxel[i];
        if(n<1 || n>std::numeric_limits<int>::max() || std::abs(n-std::round(n))>1e-3)
            return config_bad("range must be an integer number of voxels");
    }
    const auto grid=GridSize(m);
    std::size_t volume=1;
    for(int i=0;i<3;++i) {
        if(m.sparse_shape[2-i]<grid[i] || !CheckedMultiply(volume,std::size_t(grid[i]),volume) ||
           volume>=std::numeric_limits<std::uint32_t>::max()) return config_bad("grid hash or sparse_shape invalid");
    }
    if(m.max_points<=0 || m.max_points>std::numeric_limits<int>::max()/4 || m.max_voxels<=0 ||
       m.max_voxels>m.max_points || m.max_points_per_voxel<=0 || m.stride<=0 || m.topk<=0)
        return config_bad("invalid capacities/stride/topk");
    std::size_t bytes=0;
    if(!CheckedMultiply(std::size_t(m.max_voxels),std::size_t(m.max_points_per_voxel),bytes) ||
       !CheckedMultiply(bytes,m.features.size()*sizeof(float),bytes)) return config_bad("voxel storage overflow");
    for(float x:m.model_to_ego) if(!finite(x)) return config_bad("invalid planar model_to_ego");
    auto probability=[](float x) { return finite(x) && x>=0 && x<=1; };
    if(!probability(m.decode_threshold) || !probability(m.final_threshold)) return config_bad("invalid score thresholds");
    if(m.physical_velocity && !m.has_velocity) return config_bad("physical velocity requires model channels");
    if(m.model_labels.empty() || m.tasks.empty() || m.groups.empty() || m.public_classes.empty() ||
       m.label_mapping.size()!=m.model_labels.size() || m.class_thresholds.size()!=m.model_labels.size())
        return config_bad("incomplete labels/tasks/groups/mapping");
    std::set<std::string> model_names,public_names,tensor_names{m.head_input};
    std::set<std::int32_t> public_ids;
    for(const auto& c:m.public_classes) if(c.name.empty() || !public_ids.insert(c.id).second || !public_names.insert(c.name).second)
        return config_bad("duplicate/empty public class");
    for(std::size_t i=0;i<m.model_labels.size();++i) {
        if(m.model_labels[i].empty() || !model_names.insert(m.model_labels[i]).second ||
           (m.label_mapping[i] && !public_ids.count(*m.label_mapping[i])) || !probability(m.class_thresholds[i]))
            return config_bad("invalid model class/mapping/threshold");
    }
    std::set<int> task_labels,group_labels;
    for(const auto& task:m.tasks) {
        if(task.labels.empty()) return config_bad("empty task");
        for(int label:task.labels) if(label<0 || std::size_t(label)>=m.model_labels.size() || !task_labels.insert(label).second)
            return config_bad("task label must occur exactly once");
        for(int i=0;i<6;++i) {
            if(i==4 && !m.has_velocity) { if(!task.tensors[i].empty()) return config_bad("unexpected velocity tensor"); continue; }
            if(task.tensors[i].empty() || !tensor_names.insert(task.tensors[i]).second) return config_bad("missing/duplicate tensor name");
        }
    }
    for(const auto& g:m.groups) {
        if(g.labels.empty() || g.pre_max<=0 || g.post_max<=0 || !finite(g.threshold) || g.threshold<0 ||
           (m.nms!=NmsMetric::Circle && g.threshold>1)) return config_bad("invalid NMS group");
        for(int label:g.labels) if(label<0 || std::size_t(label)>=m.model_labels.size() || !group_labels.insert(label).second)
            return config_bad("NMS label must occur exactly once");
    }
    if(task_labels.size()!=m.model_labels.size() || group_labels.size()!=m.model_labels.size()) return config_bad("all model classes require task and NMS group");
    if(m.self_box && (!box_ok(*m.self_box) || !probability(m.self_threshold) || m.nms==NmsMetric::Circle)) return config_bad("invalid self-box filtering");
    return {};
}
Status ValidateCloud(const PointCloudView& cloud,const CenterPointVoxelConfig& c,const Model& m,InputPlan& output) {
    if(c.ego_frame_id.empty() || cloud.header.frame_id!=c.ego_frame_id) return bad("expected configured Ego frame");
    if(!cloud.point_stride || cloud.point_count>std::size_t(m.max_points)) return bad("point count exceeds capacity or stride is zero");
    std::size_t bytes=0;
    if(!CheckedMultiply(cloud.point_count,cloud.point_stride,bytes) || cloud.buffer.size_bytes<bytes ||
       (cloud.buffer.size_bytes && !cloud.buffer.data)) return bad("point buffer extent invalid");
    switch(cloud.buffer.memory_type) {
    case MemoryType::Host: case MemoryType::HostPinned:
        if(cloud.buffer.device_id!=-1) return bad("Host device_id must be -1");
        break;
    case MemoryType::CudaDevice:
        if(cloud.buffer.device_id!=c.device_id) return bad("cross-device input is not supported");
        break;
    default: return {ErrorCode::UnsupportedFormat,"unsupported input memory type"};
    }
    std::set<std::string> names;
    for(std::size_t i=0;i<cloud.fields.size();++i) {
        const auto& f=cloud.fields[i]; const auto n=ScalarBytes(f.scalar_type);
        if(!name_ok(f.name) || !names.insert(f.name).second || !n || f.offset_bytes>cloud.point_stride ||
           n>cloud.point_stride-f.offset_bytes) return bad("point field invalid");
        if((f.name=="x" || f.name=="y" || f.name=="z") && f.scalar_type!=ScalarType::Float32)
            return {ErrorCode::UnsupportedFormat,"XYZ must be Float32"};
        for(std::size_t j=0;j<i;++j) {
            const auto& o=cloud.fields[j];
            if(f.offset_bytes<o.offset_bytes+ScalarBytes(o.scalar_type) && o.offset_bytes<f.offset_bytes+n) return bad("overlapping point fields");
        }
    }
    InputPlan p; p.packed_float=cloud.point_stride==m.features.size()*sizeof(float);
    for(std::size_t i=0;i<m.features.size();++i) {
        const auto& wanted=m.features[i];
        const auto f=std::find_if(cloud.fields.begin(),cloud.fields.end(),[&](const auto& x) { return x.name==wanted.name; });
        if(f==cloud.fields.end()) {
            if(!wanted.fill) return bad("missing required model feature: "+wanted.name);
            p.fields.push_back({0,ScalarType::Float32,*wanted.fill,true}); p.packed_float=false;
        } else {
            p.fields.push_back({f->offset_bytes,f->scalar_type,0,false});
            p.packed_float=p.packed_float && f->scalar_type==ScalarType::Float32 && f->offset_bytes==i*sizeof(float);
        }
    }
    for(float x:m.model_to_ego) p.packed_float=p.packed_float && x==0;
    p.packed_float=p.packed_float && reinterpret_cast<std::uintptr_t>(cloud.buffer.data)%alignof(float)==0;
    output=std::move(p); return {};
}
Status PackHost(const PointCloudView& cloud,const InputPlan& plan,const Model& m,std::vector<float>& out) {
    if(cloud.buffer.memory_type!=MemoryType::Host && cloud.buffer.memory_type!=MemoryType::HostPinned)
        return {ErrorCode::UnsupportedFormat,"PackHost cannot read Device memory"};
    if(plan.fields.size()!=m.features.size()) return bad("invalid packing plan");
    std::size_t count=0;
    if(!CheckedMultiply(cloud.point_count,plan.fields.size(),count)) return bad("packed count overflow");
    out.resize(count); // private staging buffer: retain capacity across frames
    const auto* source=static_cast<const unsigned char*>(cloud.buffer.data);
    const float c=std::cos(m.model_to_ego[3]),s=std::sin(m.model_to_ego[3]);
    for(std::size_t p=0;p<cloud.point_count;++p) {
        float* row=out.data()+p*plan.fields.size();
        for(std::size_t f=0;f<plan.fields.size();++f) {
            const auto& b=plan.fields[f]; row[f]=b.constant?b.fill:read_field(source+p*cloud.point_stride+b.offset,b.type);
        }
        const float x=row[0]-m.model_to_ego[0],y=row[1]-m.model_to_ego[1];
        row[0]=c*x+s*y; row[1]=-s*x+c*y; row[2]-=m.model_to_ego[2];
    }
    return {};
}
Status DecodeReference(const Model& m,const std::vector<Head>& heads,std::vector<Candidate>& out) {
    if(heads.size()!=m.tasks.size()) return bad("head task count mismatch");
    std::vector<Candidate> result;
    std::uint64_t ordinal=0;
    for(std::size_t t=0;t<heads.size();++t) {
        const auto& h=heads[t]; const auto& task=m.tasks[t];
        if(h.width<=0 || h.height<=0) return bad("invalid head extent");
        std::size_t hw=0;
        if(!CheckedMultiply(std::size_t(h.width),std::size_t(h.height),hw)) return bad("head overflow");
        const std::array<std::size_t,6> channels{2,1,3,2,m.has_velocity?2u:0u,task.labels.size()};
        for(int k=0;k<6;++k) {
            std::size_t n=0;
            if(!CheckedMultiply(hw,channels[k],n) || h.values[k].size()!=n) return bad("head channel/size mismatch");
        }
        std::vector<Candidate> candidates;
        const auto params=MakeDecodeParameters(m,h.width,h.height);
        const HeadPointers pointers{h.values[0].data(),h.values[1].data(),h.values[2].data(),
            h.values[3].data(),m.has_velocity?h.values[4].data():nullptr,h.values[5].data()};
        for(std::size_t k=0;k<task.labels.size();++k) for(std::size_t i=0;i<hw;++i) {
            auto a=DecodeOne(params,pointers,task.labels[k],static_cast<int>(k),i,ordinal++);
            if(a.score<0) continue;
            if(a.valid || m.topk_policy==TopKPolicy::HeatmapThenFilter) candidates.push_back(a);
        }
        std::sort(candidates.begin(),candidates.end(),before);
        if(candidates.size()>std::size_t(m.topk)) candidates.resize(m.topk);
        for(const auto& a:candidates) if(a.valid) result.push_back(a);
    }
    out=std::move(result); return {};
}
float Overlap(const Candidate& a,const Candidate& b,NmsMetric metric) {
    if(metric==NmsMetric::Circle) {
        const double x=double(a.box[0])-b.box[0],y=double(a.box[1])-b.box[1];
        return static_cast<float>(x*x+y*y);
    }
    const double aa=double(a.box[3])*a.box[4],bb=double(b.box[3])*b.box[4];
    if(aa<=0 || bb<=0) return 0;
    const double overlap=std::clamp(intersection(a,b),0.0,std::min(aa,bb));
    const double denom=metric==NmsMetric::IoU?aa+bb-overlap:std::min(aa,bb);
    return static_cast<float>(overlap/denom);
}
Status Postprocess(const Model& m,std::vector<Candidate> candidates,const FrameHeader& header,DetectionResult& output) {
    std::vector<Candidate> kept;
    Candidate ego;
    if(m.self_box) {
        const auto& b=*m.self_box; ego.box[0]=b.center.x; ego.box[1]=b.center.y; ego.box[2]=b.center.z;
        ego.box[3]=b.length; ego.box[4]=b.width; ego.box[5]=b.height; ego.box[6]=b.yaw;
    }
    for(const auto& a:candidates) if(a.label<0 || std::size_t(a.label)>=m.model_labels.size() || !finite(a.score))
        return bad("invalid decoded candidate label/score");
    for(const auto& group:m.groups) {
        std::vector<Candidate> current;
        for(const auto& a:candidates) if(a.valid && a.score>=m.class_thresholds[a.label] &&
            std::find(group.labels.begin(),group.labels.end(),a.label)!=group.labels.end()) current.push_back(a);
        std::sort(current.begin(),current.end(),before);
        if(current.size()>std::size_t(group.pre_max)) current.resize(group.pre_max);
        std::vector<Candidate> selected;
        for(const auto& a:current) {
            if(m.self_box && Overlap(ego,a,m.nms)>m.self_threshold) continue;
            const bool suppressed=std::any_of(selected.begin(),selected.end(),[&](const Candidate& b) {
                const float overlap=Overlap(a,b,m.nms);
                return m.nms==NmsMetric::Circle?overlap<=group.threshold:overlap>group.threshold;
            });
            if(!suppressed) {
                selected.push_back(a);
                if(selected.size()==std::size_t(group.post_max)) break;
            }
        }
        kept.insert(kept.end(),selected.begin(),selected.end());
    }
    std::sort(kept.begin(),kept.end(),before);
    DetectionResult next; next.header=header;
    const float c=std::cos(m.model_to_ego[3]),s=std::sin(m.model_to_ego[3]);
    for(const auto& a:kept) {
        if(a.score<m.final_threshold || !m.label_mapping[a.label]) continue;
        Detection d;
        d.box={{c*a.box[0]-s*a.box[1]+m.model_to_ego[0],s*a.box[0]+c*a.box[1]+m.model_to_ego[1],a.box[2]+m.model_to_ego[2]},
            a.box[3],a.box[4],a.box[5],wrap(a.box[6]+m.model_to_ego[3])};
        if(!box_ok(d.box)) return {ErrorCode::InferenceFailed,"invalid transformed box"};
        d.score=a.score; d.class_id=*m.label_mapping[a.label];
        if(a.velocity_valid) {
            const Vector2f v{c*a.vx-s*a.vy,s*a.vx+c*a.vy};
            if(finite(v.x) && finite(v.y)) d.velocity=v;
        }
        next.objects.push_back(d);
    }
    output=std::move(next); return {};
}
} // namespace perception::centerpoint
