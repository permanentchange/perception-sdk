#include "track_manager.hpp"
#include "config.hpp"
#include "profiling.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace perception::grae_kf {
using namespace ::perception::grae;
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
    Require(tensor.shape.size()==shape.size() &&
            std::equal(shape.begin(),shape.end(),tensor.shape.begin()) && tensor.values.size()==count,
            "Invalid tracking inference tensor shape",ErrorCode::InvalidArgument);
    for (auto x:tensor.values)
        if (!std::isfinite(x)) throw Failure(ErrorCode::InvalidArgument,"Non-finite tracking inference feature");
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
Status TrackManager::Prepare(GeometryFrame geometry,const ClassMapping& mapping,TrackingPlan& output) const {
    return Guard([&] {
        profiling::CpuStage stage("kalman_predict");
        CheckParameters(association_config_,lifecycle_);
        Require(ValidKalmanConfig(kalman_config_),"Invalid Kalman config",ErrorCode::InvalidConfig);
        Require(revision_!=std::numeric_limits<std::uint64_t>::max(),"Track revision exhausted",ErrorCode::InvalidState);
        // SDK validation/conversion has already examined even filtered detections.
        if (last_header_) {
            Require(geometry.header.timestamp_ns>last_header_->timestamp_ns,"Tracking time must strictly increase",ErrorCode::InvalidArgument);
            Require(geometry.header.frame_id==last_header_->frame_id,"Tracking reference changed; Reset required",ErrorCode::InvalidArgument);
        }
        Require(ValidLimits(limits_),"Invalid tracking profile limits",ErrorCode::InvalidConfig);
        Require(tracks_.size()<=static_cast<std::size_t>(limits_.m),"Stored track capacity exceeded",ErrorCode::InvalidState);
        auto& plan=prepare_scratch_;
        plan.owner=this;plan.revision=revision_;plan.predicted=tracks_;
        snapshots_.resize(plan.predicted.size());
        for (std::size_t j=0;j<plan.predicted.size();++j) {
            auto& track=plan.predicted[j];
            auto& g=track.snapshot.predicted;
            const double dt=static_cast<double>(geometry.header.timestamp_ns-g.header.timestamp_ns)*1e-9;
            Success(KalmanFilter::Predict(dt,kalman_config_,track.kalman));
            g.center.x=track.kalman.value(0);g.center.y=track.kalman.value(1);
            if (track.kalman.velocity_known)
                g.velocity=Velocity{{track.kalman.value(2),track.kalman.value(3),0},true};
            else g.velocity.reset();
            g.header=geometry.header; // prior at current time; last observed Z/size/yaw stay unchanged
            ValidateGeometry(g); snapshots_[j]=track.snapshot;
        }
        if (tracks_.empty()) {
            // Stable in-place filtering retains original SDK indices, with no
            // reconstruction or second coordinate transform of detections.
            auto& objects=geometry.objects;
            objects.erase(std::remove_if(objects.begin(),objects.end(),[&](const auto& g) {
                if (g.score>lifecycle_.new_track_score_threshold) return false;
                geometry.filtered_detection_indices.push_back(g.original_detection_index);
                return true;
            }),objects.end());
            auto& filtered=geometry.filtered_detection_indices;
            std::sort(filtered.begin(),filtered.end());
        }
        stage.Next("features");
        Success(PrepareInputsScratch(std::move(geometry),mapping,snapshots_,plan.input,feature_workspace_,limits_));
        static_assert(std::is_nothrow_swappable_v<TrackingPlan>);
        // Transfer the complete candidate, recycling the caller's old buffers.
        // Other outstanding plans retain independent owning storage.
        std::swap(output,plan);
    });
}
Status TrackManager::Apply(const TrackingPlan& plan,const Output& inference,TrackingFrame& output,
                           const BeforeCommit& before_commit) {
    return Guard([&] {
        profiling::CpuStage stage("association");
        Require(plan.owner==this && plan.revision==revision_,"Stale/foreign tracking plan",ErrorCode::InvalidState);
        const auto& frame=plan.input.detections;
        const auto n=frame.objects.size(),m=plan.predicted.size();
        Require(n<=static_cast<std::size_t>(limits_.n) && m<=static_cast<std::size_t>(limits_.m),"Tracking plan capacity exceeded",ErrorCode::InvalidArgument);
        CheckTensor(inference.instance_feature,{static_cast<std::int64_t>(n),kFeatureDimension});
        CheckTensor(inference.motion_feature,{static_cast<std::int64_t>(n),kFeatureDimension});
        CheckTensor(inference.affinity_logits,{static_cast<std::int64_t>(n),static_cast<std::int64_t>(m)});
        // The supplied plan can differ from the most recent Prepare. Copy its
        // actual snapshots into reusable storage; never borrow another plan.
        snapshots_.resize(m);
        for (std::size_t j=0;j<m;++j) snapshots_[j]=plan.predicted[j].snapshot;
        auto& association=association_;
        Success(Associate(frame,snapshots_,inference.affinity_logits,association,association_workspace_,association_config_));
        stage.Next("track_update");
        auto& matched=matched_;
        auto& confidences=confidences_;
        matched.assign(n,-1);confidences.assign(n,0);
        for (const auto& match:association.matches) {matched[match.detection]=static_cast<int>(match.track);confidences[match.detection]=match.confidence;}
        auto next_id=next_id_;
        auto& next_tracks=candidate_tracks_;
        next_tracks.clear();
        TrackingFrame result;result.header=frame.header;
        for (std::size_t i=0;i<n;++i) {
            const auto& g=frame.objects[i];
            if (matched[i]<0 && g.score<=lifecycle_.new_track_score_threshold) continue;
            TrackState next;next.snapshot.predicted=g;
            next.snapshot.motion_feature=Row(m==0 ? inference.instance_feature : inference.motion_feature,i);
            std::optional<double> confidence;
            if (matched[i]>=0) {
                const auto& old=plan.predicted[matched[i]];
                next.id=old.id;confidence=confidences[i];
                next.kalman=old.kalman; // already predicted exactly once into this frame
                {
                    profiling::CpuStage correction("kalman_correct");
                    Success(KalmanFilter::Correct(g.center,g.velocity,kalman_config_,next.kalman));
                }
                for (std::size_t k=0;k<kFeatureDimension;++k)
                    next.snapshot.motion_feature[k]=static_cast<float>(old.snapshot.motion_feature[k]*(1-*confidence)+next.snapshot.motion_feature[k] * (*confidence));
            } else {
                Success(AllocateTrackId(next_id,next.id));
                Success(KalmanFilter::Initialize(g.center,g.velocity,kalman_config_,next.kalman));
            }
            next.snapshot.predicted.center.x=next.kalman.value(0);
            next.snapshot.predicted.center.y=next.kalman.value(1);
            if (next.kalman.velocity_known)
                next.snapshot.predicted.velocity=Velocity{{next.kalman.value(2),next.kalman.value(3),0},true};
            else next.snapshot.predicted.velocity.reset();
            ValidateGeometry(next.snapshot.predicted);
            for (auto value:next.snapshot.motion_feature)
                if (!std::isfinite(value)) throw Failure(ErrorCode::InvalidArgument,"Updated Motion Feature overflow");
            result.objects.push_back({next.id,next.snapshot.predicted,false,g.original_detection_index,confidence});
            next_tracks.push_back(std::move(next));
        }
        auto& fresh=fresh_;
        fresh.clear();
        for (auto j:association.unmatched_tracks) {
            auto track=plan.predicted[j];track.observed=false;
            if (n>0 && track.age<=lifecycle_.prediction_output_frames) {
                auto geometry=track.snapshot.predicted;geometry.score*=lifecycle_.predicted_score_scale;
                fresh.push_back({track.id,std::move(geometry),true,std::nullopt,std::nullopt});
            }
            // Before increment, age equals the upcoming consecutive miss count.
            if (track.age<=lifecycle_.max_missed_frames) {++track.age;next_tracks.push_back(std::move(track));}
        }
        std::stable_sort(fresh.begin(),fresh.end(),[](const auto& a,const auto& b){return a.geometry.score>b.geometry.score;});
        result.objects.insert(result.objects.end(),fresh.begin(),fresh.end());
        Require(next_tracks.size()<=static_cast<std::size_t>(limits_.m),"Next historical state exceeds actual Temporal profile capacity",ErrorCode::InvalidArgument);
        // All allocations/validation precede this no-throw commit.
        std::optional<FrameHeader> header=frame.header;
        static_assert(std::is_nothrow_swappable_v<decltype(tracks_)>);
        static_assert(std::is_nothrow_move_assignable_v<decltype(last_header_)>);
        static_assert(std::is_nothrow_move_assignable_v<TrackingFrame>);
        stage.Stop();
        if (before_commit) Success(before_commit(result));
        stage.Next("track_update");
        tracks_.swap(next_tracks);last_header_=std::move(header);next_id_=next_id;++revision_;
        output=std::move(result);
    });
}
Status TrackManager::Reset() {
    if (revision_==std::numeric_limits<std::uint64_t>::max()) return {ErrorCode::InvalidState,"Track revision exhausted; recreate manager"};
    tracks_.clear();candidate_tracks_.clear();snapshots_.clear();fresh_.clear();
    prepare_scratch_.predicted.clear();matched_.clear();confidences_.clear();
    last_header_.reset();next_id_=1;++revision_;return {};
}
} // namespace perception::grae_kf
