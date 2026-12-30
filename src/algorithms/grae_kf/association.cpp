#include "association.hpp"
#include "config.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace perception::grae_kf {
using namespace ::perception::grae;
Status Associate(const GeometryFrame& detections,const std::vector<TrackSnapshot>& tracks,
                 const Tensor& logits,Association& output,const GRAEAssociationConfig& config) {
    AssociationWorkspace workspace;
    return Associate(detections,tracks,logits,output,workspace,config);
}
Status Associate(const GeometryFrame& detections,const std::vector<TrackSnapshot>& tracks,
                 const Tensor& logits,Association& output,AssociationWorkspace& workspace,const GRAEAssociationConfig& config) {
    try {
        CheckAssociation(config);
        const auto n=detections.objects.size(),m=tracks.size();
        Require(n<=kMaxDetections && m<=kMaxTracks && logits.shape.size()==2 &&
                logits.shape[0]==static_cast<std::int64_t>(n) && logits.shape[1]==static_cast<std::int64_t>(m) && logits.values.size()==n*m,
                "Invalid association logits shape/capacity",ErrorCode::InvalidArgument);
        auto validate=[&](const ObjectGeometry& g) {
            ValidateGeometry(g);
            Require(g.header.frame_id==detections.header.frame_id && g.header.timestamp_ns==detections.header.timestamp_ns &&
                    g.header.sequence_id==detections.header.sequence_id,"Association geometry header mismatch",ErrorCode::InvalidArgument);
        };
        for (const auto& g:detections.objects) validate(g);
        for (const auto& t:tracks) validate(t.predicted);
        auto& affinity=workspace.affinity;
        affinity.resize(n*m);
        const double inf=std::numeric_limits<double>::infinity();
        for (std::size_t i=0;i<n;++i) {
            const auto& detection=detections.objects[i];
            for (std::size_t j=0;j<m;++j) {
                const auto pair=i*m+j;
                const double x=logits.values[pair];
                // A forbidden class edge still has to pass input validation.
                if (!std::isfinite(x)) throw Failure(ErrorCode::InvalidArgument,"Non-finite affinity logit");
                const auto& track=tracks[j].predicted;
                if (detection.model_class_index!=track.model_class_index) {
                    affinity[pair]=0.0; // never read as a match/cost for this edge
                    continue;
                }
                const double z=std::exp(-std::abs(x));
                const double neural=x>=0 ? 1/(1+z) : z/(1+z);
                const auto& a=detection.center;const auto& b=track.center;
                affinity[pair]=config.neural_affinity_weight*neural+(1-config.neural_affinity_weight)*
                    std::exp(-std::hypot(a.x-b.x,a.y-b.y)/config.distance_scale_m);
            }
        }
        auto& next=workspace.candidate;
        next.matches.clear();next.unmatched_detections.clear();next.unmatched_tracks.clear();
        auto& available=workspace.available;
        available.resize(m);std::iota(available.begin(),available.end(),0);
        auto& matched=workspace.matched;
        matched.assign(n,0);
        auto& group=workspace.group;
        auto& costs=workspace.costs;
        auto& assignment=workspace.assignment;
        for (int stage=0;stage<2;++stage) {
            if (available.empty()) break;
            group.clear();
            for (std::size_t i=0;i<n;++i) if ((detections.objects[i].score>config.high_score_threshold)==(stage==0)) group.push_back(i);
            if (group.empty()) continue;
            costs.resize(group.size()*available.size());
            std::size_t index=0;
            for (auto i:group) for (auto j:available)
                costs[index++]=detections.objects[i].model_class_index==tracks[j].predicted.model_class_index ?
                               1-affinity[i*m+j] : inf;
            auto status=SolveAssignment(costs,group.size(),available.size(),stage==0 ? config.high_score_cost_limit : config.low_score_cost_limit,assignment,workspace.solver);
            if (!status.ok()) return status;
            for (std::size_t i=0;i<group.size();++i) if (assignment.row_to_column[i]>=0) {
                const auto row=group[i],column=available[assignment.row_to_column[i]];
                next.matches.push_back({row,column,affinity[row*m+column]});matched[row]=1;
            }
            // Stable in-place compaction retains the original column order
            // (including ties in the second confidence group).
            std::size_t remaining=0;
            for (std::size_t j=0;j<available.size();++j)
                if (assignment.column_to_row[j]<0) available[remaining++]=available[j];
            available.resize(remaining);
        }
        for (std::size_t i=0;i<n;++i) if (!matched[i]) next.unmatched_detections.push_back(i);
        next.unmatched_tracks.assign(available.begin(),available.end());
        std::sort(next.matches.begin(),next.matches.end(),[](const auto& a,const auto& b){return a.detection<b.detection;});
        std::swap(output,next);return {};
    } catch (const Failure& e) {return {e.code,e.what()};}
      catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Association allocation failed"};}
      catch (const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
}
} // namespace perception::grae_kf
