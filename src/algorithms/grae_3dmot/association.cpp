#include "association.hpp"
#include "assignment.hpp"
#include "config.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace perception::grae {
Status Associate(const GeometryFrame& detections,const std::vector<TrackSnapshot>& tracks,
                 const Tensor& logits,Association& output) {
    try {
        const auto n=detections.objects.size(),m=tracks.size();
        Require(n<=kMaxDetections && m<=kMaxTracks && logits.shape==std::vector<std::int64_t>({static_cast<std::int64_t>(n),static_cast<std::int64_t>(m)}) && logits.values.size()==n*m,
                "Invalid association logits shape/capacity",ErrorCode::InvalidArgument);
        auto validate=[&](const ObjectGeometry& g) {
            ValidateGeometry(g);
            Require(g.header.frame_id==detections.header.frame_id && g.header.timestamp_ns==detections.header.timestamp_ns &&
                    g.header.sequence_id==detections.header.sequence_id,"Association geometry header mismatch",ErrorCode::InvalidArgument);
        };
        for (const auto& g:detections.objects) validate(g);
        for (const auto& t:tracks) validate(t.predicted);
        std::vector<double> affinity(n*m);
        for (std::size_t i=0;i<n;++i) for (std::size_t j=0;j<m;++j) {
            const double x=logits.values[i*m+j];
            Require(std::isfinite(x),"Non-finite affinity logit",ErrorCode::InvalidArgument);
            const double z=std::exp(-std::abs(x));
            const double neural=x>=0 ? 1/(1+z) : z/(1+z);
            const auto& a=detections.objects[i].center; const auto& b=tracks[j].predicted.center;
            affinity[i*m+j]=0.5*neural+0.5*std::exp(-std::hypot(a.x-b.x,a.y-b.y));
        }
        Association next;
        std::vector<std::size_t> available(m); std::iota(available.begin(),available.end(),0);
        std::vector<bool> matched(n,false);
        for (int stage=0;stage<2;++stage) {
            std::vector<std::size_t> group;
            for (std::size_t i=0;i<n;++i) if ((detections.objects[i].score>0.24f)==(stage==0)) group.push_back(i);
            std::vector<double> costs;
            for (auto i:group) for (auto j:available)
                costs.push_back(detections.objects[i].model_class_index==tracks[j].predicted.model_class_index ?
                                1-affinity[i*m+j] : std::numeric_limits<double>::infinity());
            Assignment assignment;
            auto status=SolveAssignment(costs,group.size(),available.size(),stage==0 ? 0.9 : 0.8,assignment);
            if (!status.ok()) return status;
            for (std::size_t i=0;i<group.size();++i) if (assignment.row_to_column[i]>=0) {
                const auto row=group[i],column=available[assignment.row_to_column[i]];
                next.matches.push_back({row,column,affinity[row*m+column]}); matched[row]=true;
            }
            std::vector<std::size_t> remaining;
            for (std::size_t j=0;j<available.size();++j) if (assignment.column_to_row[j]<0) remaining.push_back(available[j]);
            available=std::move(remaining);
        }
        for (std::size_t i=0;i<n;++i) if (!matched[i]) next.unmatched_detections.push_back(i);
        next.unmatched_tracks=std::move(available);
        std::sort(next.matches.begin(),next.matches.end(),[](const auto& a,const auto& b){return a.detection<b.detection;});
        output=std::move(next); return {};
    } catch (const Failure& e) {return {e.code,e.what()};}
      catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Association allocation failed"};}
      catch (const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
}
} // namespace perception::grae
