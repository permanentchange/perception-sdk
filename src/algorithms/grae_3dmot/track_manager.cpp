#include "track_manager.hpp"
#include "config.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace perception::grae {
namespace {
void Success(const Status& s) {if (!s.ok()) throw Failure(s.code,s.message);}
template<class F> Status Guard(F work) {
    try {work();return {};}
    catch (const Failure& e) {return {e.code,e.what()};}
    catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Track manager allocation failed"};}
    catch (const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
}
void CheckTensor(const Tensor& tensor,std::initializer_list<std::int64_t> shape) {
    std::size_t count=1;for (auto d:shape) count*=static_cast<std::size_t>(d);
    Require(tensor.shape==std::vector<std::int64_t>(shape) && tensor.values.size()==count,
            "Invalid tracking inference tensor shape",ErrorCode::InvalidArgument);
    for (auto x:tensor.values) Require(std::isfinite(x),"Non-finite tracking inference feature",ErrorCode::InvalidArgument);
}
std::array<float,kFeatureDimension> Row(const Tensor& tensor,std::size_t index) {
    std::array<float,kFeatureDimension> result{};
    std::copy_n(tensor.values.begin()+index*kFeatureDimension,kFeatureDimension,result.begin());return result;
}
} // namespace
Status AllocateTrackId(std::uint64_t& next,std::uint64_t& assigned) {
    if (!next) return {ErrorCode::InvalidState,"Track ID counter exhausted; Reset/recreate for new lifetime"};
    assigned=next;next=next==std::numeric_limits<std::uint64_t>::max() ? 0 : next+1;return {};
}
Status TrackManager::Prepare(const DetectionResult& detections,const FrameContext& context,
                             const GRAETrackerConfig& config,TrackingPlan& output) const {
    return Guard([&] {
        Require(revision_!=std::numeric_limits<std::uint64_t>::max(),"Track revision exhausted",ErrorCode::InvalidState);
        // Validate every detection, including low/unsupported ones, before filtering.
        GeometryFrame geometry;Success(DetectionsToReference(detections,context,config,geometry));
        if (last_header_) {
            Require(geometry.header.timestamp_ns>last_header_->timestamp_ns,"Tracking time must strictly increase",ErrorCode::InvalidArgument);
            Require(geometry.header.frame_id==last_header_->frame_id,"Tracking reference changed; Reset required",ErrorCode::InvalidArgument);
        }
        Require(ValidLimits(limits_),"Invalid tracking profile limits",ErrorCode::InvalidConfig);
        Require(tracks_.size()<=static_cast<std::size_t>(limits_.m),"Stored track capacity exceeded",ErrorCode::InvalidState);
        TrackingPlan plan;plan.owner=this;plan.revision=revision_;plan.predicted=tracks_;
        std::vector<TrackSnapshot> snapshots;
        for (auto& track:plan.predicted) {
            auto& g=track.snapshot.predicted;
            const double dt=static_cast<double>(geometry.header.timestamp_ns-g.header.timestamp_ns)*1e-9;
            if (g.velocity) {
                g.center.x+=g.velocity->value.x*dt;g.center.y+=g.velocity->value.y*dt;
            }
            g.header=geometry.header; // observation time and original observed center stay unchanged
            ValidateGeometry(g); snapshots.push_back(track.snapshot);
        }
        if (tracks_.empty()) {
            DetectionResult selected;selected.header=detections.header;
            std::vector<std::size_t> source,filtered=geometry.filtered_detection_indices;
            for (const auto& g:geometry.objects) {
                if (g.score>0.12f) {source.push_back(g.original_detection_index);selected.objects.push_back(detections.objects[g.original_detection_index]);}
                else filtered.push_back(g.original_detection_index);
            }
            Success(PrepareInputs(selected,context,config,snapshots,plan.input,limits_));
            for (auto& g:plan.input.detections.objects) g.original_detection_index=source.at(g.original_detection_index);
            std::sort(filtered.begin(),filtered.end());plan.input.detections.filtered_detection_indices=std::move(filtered);
        } else Success(PrepareInputs(detections,context,config,snapshots,plan.input,limits_));
        output=std::move(plan);
    });
}
Status TrackManager::Apply(const TrackingPlan& plan,const Output& inference,TrackingFrame& output,
                           const BeforeCommit& before_commit) {
    return Guard([&] {
        Require(plan.owner==this && plan.revision==revision_,"Stale/foreign tracking plan",ErrorCode::InvalidState);
        const auto& frame=plan.input.detections;
        const auto n=frame.objects.size(),m=plan.predicted.size();
        Require(n<=static_cast<std::size_t>(limits_.n) && m<=static_cast<std::size_t>(limits_.m),"Tracking plan capacity exceeded",ErrorCode::InvalidArgument);
        CheckTensor(inference.instance_feature,{static_cast<std::int64_t>(n),kFeatureDimension});
        CheckTensor(inference.motion_feature,{static_cast<std::int64_t>(n),kFeatureDimension});
        CheckTensor(inference.affinity_logits,{static_cast<std::int64_t>(n),static_cast<std::int64_t>(m)});
        std::vector<TrackSnapshot> snapshots;for (const auto& t:plan.predicted) snapshots.push_back(t.snapshot);
        Association association;Success(Associate(frame,snapshots,inference.affinity_logits,association));
        std::vector<int> matched(n,-1);std::vector<double> confidences(n);
        for (const auto& match:association.matches) {matched[match.detection]=static_cast<int>(match.track);confidences[match.detection]=match.confidence;}
        auto next_id=next_id_;
        std::vector<TrackState> next_tracks;
        TrackingFrame result;result.header=frame.header;
        for (std::size_t i=0;i<n;++i) {
            const auto& g=frame.objects[i];
            if (matched[i]<0 && g.score<=0.12f) continue;
            TrackState next;next.snapshot.predicted=g;next.last_observed_center=g.center;
            next.snapshot.motion_feature=Row(m==0 ? inference.instance_feature : inference.motion_feature,i);
            std::optional<double> confidence;
            if (matched[i]>=0) {
                const auto& old=plan.predicted[matched[i]];
                next.id=old.id;confidence=confidences[i];
                if (!g.velocity) {
                    const double dt=static_cast<double>(g.observation_time_ns-old.snapshot.predicted.observation_time_ns)*1e-9;
                    Require(dt>0,"Observation time must increase",ErrorCode::InvalidArgument);
                    const Vector3d velocity{(g.center.x-old.last_observed_center.x)/dt,(g.center.y-old.last_observed_center.y)/dt,0};
                    next.snapshot.predicted.velocity=Velocity{velocity,true};
                }
                for (std::size_t k=0;k<kFeatureDimension;++k)
                    next.snapshot.motion_feature[k]=static_cast<float>(old.snapshot.motion_feature[k]*(1-*confidence)+next.snapshot.motion_feature[k] * (*confidence));
            } else Success(AllocateTrackId(next_id,next.id));
            ValidateGeometry(next.snapshot.predicted);
            for (auto value:next.snapshot.motion_feature) Require(std::isfinite(value),"Updated Motion Feature overflow",ErrorCode::InvalidArgument);
            result.objects.push_back({next.id,next.snapshot.predicted,false,g.original_detection_index,confidence});
            next_tracks.push_back(std::move(next));
        }
        std::vector<TrackEstimate> fresh;
        for (auto j:association.unmatched_tracks) {
            auto track=plan.predicted[j];track.observed=false;
            if (n>0 && track.age<2) {
                auto geometry=track.snapshot.predicted;geometry.score*=0.1f;
                fresh.push_back({track.id,std::move(geometry),true,std::nullopt,std::nullopt});
            }
            // Same rule for empty and ordinary frames: age=1 after observation,
            // retain ages 1..11 then increment; discard pre-age 12 on next miss.
            if (track.age<12) {++track.age;next_tracks.push_back(std::move(track));}
        }
        std::stable_sort(fresh.begin(),fresh.end(),[](const auto& a,const auto& b){return a.geometry.score>b.geometry.score;});
        result.objects.insert(result.objects.end(),fresh.begin(),fresh.end());
        Require(next_tracks.size()<=static_cast<std::size_t>(limits_.m),"Next historical state exceeds actual Temporal profile capacity",ErrorCode::InvalidArgument);
        // All allocations/validation precede this no-throw commit.
        std::optional<FrameHeader> header=frame.header;
        static_assert(std::is_nothrow_move_assignable_v<decltype(tracks_)>);
        static_assert(std::is_nothrow_move_assignable_v<decltype(last_header_)>);
        static_assert(std::is_nothrow_move_assignable_v<TrackingFrame>);
        if (before_commit) Success(before_commit(result));
        tracks_=std::move(next_tracks);last_header_=std::move(header);next_id_=next_id;++revision_;
        output=std::move(result);
    });
}
Status TrackManager::Reset() {
    if (revision_==std::numeric_limits<std::uint64_t>::max()) return {ErrorCode::InvalidState,"Track revision exhausted; recreate manager"};
    tracks_.clear();last_header_.reset();next_id_=1;++revision_;return {};
}
} // namespace perception::grae
