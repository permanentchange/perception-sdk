#include "pipeline.hpp"
#include "config.hpp"

namespace perception::grae {
Status Pipeline::Create(const GRAETrackerConfig& config,std::unique_ptr<Pipeline>& output) {
    try {
        Require(!config.ego_frame_id.empty(),"Empty GRAE Ego frame",ErrorCode::InvalidConfig);
        ClassMapping mapping;const auto checked=BuildClassMapping(config.object_classes,mapping,config.class_mapping);
        if (!checked.ok()) return checked;
        std::unique_ptr<Runtime> runtime;
        const auto status=Runtime::Create(config.model_config_path,config.device_id,runtime);
        if (!status.ok()) return status;
        auto next=std::unique_ptr<Pipeline>(new Pipeline(config,std::move(mapping),std::move(runtime)));
        output=std::move(next);return {};
    } catch (const Failure& e) {return {e.code,e.what()};}
      catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"GRAE pipeline allocation failed"};}
      catch (const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
}
Status Pipeline::Update(const DetectionResult& detections,const FrameContext& context,TrackingFrame& output,
                        const TrackManager::BeforeCommit& before_commit) {
    const auto health=runtime_->CheckHealth();
    if (!health.ok()) return health;
    GeometryFrame geometry;
    auto status=DetectionsToReference(detections,context,config_.ego_frame_id,mapping_,geometry);
    if (!status.ok()) return status;
    TrackingPlan plan;status=manager_.Prepare(std::move(geometry),mapping_,plan);
    if (!status.ok()) return status;
    Output inference;status=runtime_->Cascade(plan.input.features.spatial,plan.input.features.history,inference);
    if (!status.ok()) return status;
    return manager_.Apply(plan,inference,output,before_commit);
}
Status Pipeline::Reset() {
    const auto health=runtime_->CheckHealth();
    if (!health.ok()) return health;
    return manager_.Reset();
}
} // namespace perception::grae
