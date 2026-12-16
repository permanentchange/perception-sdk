#include "sparse_contract.hpp"
#include "ops.hpp"
#include <algorithm>
#include <numeric>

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
