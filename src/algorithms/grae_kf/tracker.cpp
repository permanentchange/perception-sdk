#include <perception/grae_kf.hpp>
#include "pipeline.hpp"
#include "config.hpp"
#include "profiling.hpp"
#include "common/tracking_history.hpp"
#include <type_traits>

namespace perception {
namespace {
class GRAEKFTracker final : public IGRAEKFTracker {
public:
    GRAEKFTracker(GRAEKFTrackerConfig config,std::unique_ptr<grae_kf::Pipeline> pipeline,
                std::vector<std::int32_t> supported)
        : config_(std::move(config)),pipeline_(std::move(pipeline)),supported_(std::move(supported)),history_(config_.history.duration_sec) {}

    Status Update(const DetectionResult& detections,const FrameContext& context,
                  TrackingResult& output) override {
        profiling::InferenceScope profile("GRAEKFTracker");
        try {
            TrackingResult candidate;
            std::vector<TrackingSnapshot> history;
            grae_kf::TrackingFrame internal;
            // Conversion can fail (in particular for predicted tilted boxes).
            // Pipeline invokes this only after constructing/validating the full
            // candidate state, and commits only if conversion succeeds.
            const auto status=pipeline_->Update(detections,context,internal,
                [&](const grae_kf::TrackingFrame& frame) -> Status {
                    profiling::CpuStage stage("output_geometry");
                    candidate.header=context.header;
                    candidate.objects.reserve(frame.objects.size());
                    for (const auto& estimate:frame.objects) {
                        Detection detection;
                        const auto converted=grae_kf::GeometryToEgo(estimate.geometry,context,config_.ego_frame_id,detection);
                        if (!converted.ok()) return converted;
                        candidate.objects.push_back({estimate.id,detection.box,detection.class_id,
                                                     detection.score,detection.velocity});
                    }
                    history=history_.Prepare(candidate,*context.ego_pose);
                    return {};
                });
            if (!status.ok()) return status;
            static_assert(std::is_nothrow_move_assignable_v<TrackingResult>);
            history_.Commit(history);
            output=std::move(candidate);
            profile.Success();
            return {};
        } catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"GRAEKF tracker output allocation failed"};}
          catch (const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
    }
    Status Reset() override {
        auto status=pipeline_->Reset();
        if (status.ok()) history_.Reset();
        return status;
    }
    const ClassTable& object_classes() const noexcept override {return config_.object_classes;}
    const std::vector<std::int32_t>& supported_class_ids() const noexcept override {return supported_;}
private:
    const GRAEKFTrackerConfig config_;
    std::unique_ptr<grae_kf::Pipeline> pipeline_;
    const std::vector<std::int32_t> supported_;
    detail::TrackingHistory history_;
};
} // namespace

Status CreateGRAEKFTracker(const GRAEKFTrackerConfig& config,std::unique_ptr<IGRAEKFTracker>& instance) {
    try {
        grae_kf::Require(!config.ego_frame_id.empty(),"Empty GRAEKF Ego frame",ErrorCode::InvalidConfig);
        grae_kf::Require(config.device_id>=0,"Negative GRAEKF device ID",ErrorCode::InvalidConfig);
        grae_kf::Require(detail::ValidHistoryDuration(config.history.duration_sec),
                      "Invalid history.duration_sec",ErrorCode::InvalidConfig);
        std::unique_ptr<grae_kf::Pipeline> pipeline;
        const auto status=grae_kf::Pipeline::Create(config,pipeline);
        if (!status.ok()) return status;
        // Stable declaration order; reuse the one immutable pipeline mapping.
        std::vector<std::int32_t> supported;
        for (const auto& entry:config.object_classes)
            if (pipeline->class_mapping().at(entry.id)>=0) supported.push_back(entry.id);
        auto candidate=std::make_unique<GRAEKFTracker>(config,std::move(pipeline),std::move(supported));
        instance=std::move(candidate);
        return {};
    } catch (const grae_kf::Failure& e) {return {e.code,e.what()};}
      catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"GRAEKF tracker allocation failed"};}
      catch (const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
}
} // namespace perception
