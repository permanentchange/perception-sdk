#include "sparse_contract.hpp"
#include "ops.hpp"
#include <algorithm>
#include <numeric>
#include <map>
#include <utility>

namespace perception::bevfusion_det {
namespace {
// The legal k values form one arithmetic progression. Intersecting it with
// the output interval preserves that progression, including for dilation > 1.
SparseAxisSpan Span(int c,const std::array<int,6>& p) {
    const int output=p[1],kernel=p[2],stride=p[3],padding=p[4],dilation=p[5];
    SparseAxisSpan span;
    for(int k=0;k<kernel;++k) {
        const auto v=std::int64_t(c)+padding-std::int64_t(k)*dilation;
        if(v<0 || v%stride || v/stride>=output)continue;
        if(span.count==0)span.first=static_cast<int>(v/stride);
        ++span.count;
    }
    return span;
}
void PrepareAxis(const SparseStage& s,int a,SparseAxisLookup& lookup) {
    const std::array<int,6> p{s.input_shape[a],s.output_shape[a],s.kernel[a],
                              s.stride[a],s.padding[a],s.dilation[a]};
    if(lookup.initialized && lookup.parameters==p)return;
    // Bound the cache construction cost even for unusual legal model shapes.
    // Larger axes use the same exact calculation on demand.
    constexpr std::int64_t max_work=65536;
    lookup.initialized=false;
    lookup.parameters=p;
    lookup.step=p[5]/std::gcd(p[3],p[5]);
    lookup.spans.clear();
    if(p[0]>0 && std::int64_t(p[0])*p[2]<=max_work) {
        lookup.spans.resize(static_cast<std::size_t>(p[0]));
        for(int c=0;c<p[0];++c)lookup.spans[c]=Span(c,p);
    }
    lookup.initialized=true;
}
SparseAxisSpan GetSpan(const SparseAxisLookup& lookup,int c) {
    if(c>=0 && static_cast<std::size_t>(c)<lookup.spans.size())return lookup.spans[c];
    return Span(c,lookup.parameters);
}
[[noreturn]] void Overflow(const SparseStage& s) {
    throw Failure(ErrorCode::InferenceFailed,"Sparse output_bound exceeded: "+s.name);
}
} // namespace

SparseCapacityPlan BuildSparseCapacityPlan(const SparseContract& graph,int max_voxels) {
    SparseCapacityPlan plan;
    const auto fallback=[] { SparseCapacityPlan p;p.cpu_fallback=true;return p; };
    // The graph has already passed LoadSparseContract. Preserve each lineage's
    // accepted upper bound, not just the bound of the preceding graph node.
    std::map<int,std::int64_t> upper{{0,max_voxels}};
    // Bound optional GPU scratch and plan construction on unusual legal graphs.
    constexpr std::size_t max_bitmap_words=8*1024*1024/sizeof(std::uint32_t);
    constexpr std::int64_t max_axis_work=65536,max_candidates=32*1024*1024;
    std::size_t axis_entries=0;
    for(const auto& s:graph.stages) {
        const auto input=upper.at(s.input);
        if(s.subm) {
            if(input>s.bound) {
                // A root SubM preserves the actual VFE count. Later uncertain
                // lineages need coordinate propagation (CPU reference path).
                if(s.input!=0)return fallback();
                SparseCapacityCheck check;check.name=s.name;check.bound=s.bound;
                check.safe_inputs=s.bound;plan.checks.push_back(std::move(check));
            }
            upper[s.output]=std::min(input,std::int64_t(s.bound));
            continue;
        }
        std::int64_t cells=1,fanout=1;
        for(int a=0;a<3;++a) {
            cells*=s.output_shape[a];
            // Legal kernel indices repeat with period stride/gcd(stride,dilation).
            // Padding and output clipping can only reduce this maximum.
            const int period=s.stride[a]/std::gcd(s.stride[a],s.dilation[a]);
            const int axis_max=1+(s.kernel[a]-1)/period;
            fanout*=std::min(axis_max,s.output_shape[a]);
        }
        // Both cells and fanout are bounded by the validated output grid (INT_MAX).
        const auto produced=std::min(cells,input*fanout);
        if(produced>s.bound) {
            // Only direct descendants of the VFE have coordinates available.
            // Never silently skip a later uncertain check or approximate it.
            if(s.input!=0 || std::int64_t(max_voxels)*fanout>max_candidates)return fallback();
            SparseCapacityCheck check;check.name=s.name;check.bound=s.bound;
            check.safe_inputs=static_cast<int>(s.bound/fanout);
            check.output_shape=s.output_shape;
            check.bitmap_words=static_cast<std::size_t>((cells+31)/32);
            if(check.bitmap_words>max_bitmap_words)return fallback();
            for(int a=0;a<3;++a) {
                if(std::int64_t(s.input_shape[a])*s.kernel[a]>max_axis_work)return fallback();
                axis_entries+=static_cast<std::size_t>(s.input_shape[a]);
                if(axis_entries>262144)return fallback();
                SparseAxisLookup lookup;PrepareAxis(s,a,lookup);
                check.offsets[a]=static_cast<int>(check.spans.size());
                check.steps[a]=lookup.step;
                check.spans.insert(check.spans.end(),lookup.spans.begin(),lookup.spans.end());
            }
            plan.bitmap_words=std::max(plan.bitmap_words,check.bitmap_words);
            plan.checks.push_back(std::move(check));
        }
        // Following nodes are reached only after all preceding checks pass.
        upper[s.output]=std::min(produced,std::int64_t(s.bound));
    }
    return plan;
}

void CheckSparseCapacity(const std::vector<std::int32_t>& coors,const SparseContract& graph,SparseCapacityWorkspace& w) {
    // Avoid allocating diagnostic strings on the successful per-coordinate path.
    if(coors.empty() || coors.size()%4)throw Failure(ErrorCode::InvalidArgument,"Invalid sparse coordinates");
    int maximum=0;
    for(const auto& s:graph.stages)maximum=std::max(maximum,s.output);
    w.coordinates.resize(std::size_t(maximum)+1);
    for(auto& c:w.coordinates)c.clear();
    w.axes.resize(graph.stages.size());
    auto& input=w.coordinates[0];
    input.reserve(coors.size()/4);
    for(std::size_t i=0;i<coors.size();i+=4) {
        if(coors[i]!=0)throw Failure(ErrorCode::InvalidArgument,"Sparse batch must be zero");
        std::array<int,3> c{coors[i+1],coors[i+2],coors[i+3]};
        for(int a=0;a<3;++a)if(c[a]<0 || c[a]>=graph.input_shape[a])
            throw Failure(ErrorCode::InvalidArgument,"Out-of-grid sparse coordinates");
        input.push_back(c);
    }
    for(std::size_t index=0;index<graph.stages.size();++index) {
        const auto& s=graph.stages[index];
        const auto& in=w.coordinates.at(s.input);
        if(s.subm) {
            if(in.size()>std::size_t(s.bound))Overflow(s);
            continue;
        }
        auto& axes=w.axes[index];
        for(int a=0;a<3;++a)PrepareAxis(s,a,axes[a]);
        auto& out=w.coordinates.at(s.output);
        const auto& shape=s.output_shape;
        const auto plane=std::size_t(shape[1])*shape[2];
        const auto cells=std::size_t(shape[0])*plane;
        w.occupied.resize((cells+63)/64);
        std::fill(w.occupied.begin(),w.occupied.end(),0);
        for(const auto& c:in) {
            const auto zs=GetSpan(axes[0],c[0]);
            const auto ys=GetSpan(axes[1],c[1]);
            const auto xs=GetSpan(axes[2],c[2]);
            // Enumerate only legal Cartesian products, in the original z/y/x
            // kernel order. The bitset and per-node bound remain exact.
            for(int zi=0,z=zs.first;zi<zs.count;++zi,z-=axes[0].step) {
                const auto base=std::size_t(z)*plane;
                for(int yi=0,y=ys.first;yi<ys.count;++yi,y-=axes[1].step) {
                    const auto row=base+std::size_t(y)*shape[2];
                    for(int xi=0,x=xs.first;xi<xs.count;++xi,x-=axes[2].step) {
                        const auto key=row+std::size_t(x);
                        auto& word=w.occupied[key/64];
                        const auto bit=std::uint64_t{1}<<(key%64);
                        if(word&bit)continue;
                        if(out.size()>=std::size_t(s.bound))Overflow(s);
                        word|=bit;
                        out.push_back({z,y,x});
                    }
                }
            }
        }
    }
}
} // namespace perception::bevfusion_det
