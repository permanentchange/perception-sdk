#include "pipeline.hpp"
#include "config.hpp"

namespace perception::grae {
Status Pipeline::Create(const GRAETrackerConfig& config,std::unique_ptr<Pipeline>& output) {
    try {
        Require(!config.ego_frame_id.empty(),"Empty GRAE Ego frame",ErrorCode::InvalidConfig);
        ClassMapping mapping;const auto checked=BuildClassMapping(config.object_classes,mapping);
        if (!checked.ok()) return checked;
        auto next=std::unique_ptr<Pipeline>(new Pipeline);next->config_=config;
        const auto status=Runtime::Create(config.model_config_path,config.device_id,next->runtime_);
        if (!status.ok()) return status;
        output=std::move(next);return {};
    } catch (const Failure& e) {return {e.code,e.what()};}
      catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"GRAE pipeline allocation failed"};}
      catch (const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
}
Status Pipeline::Update(const DetectionResult& detections,const FrameContext& context,TrackingFrame& output,
                        const TrackManager::BeforeCommit& before_commit) {
    if (!valid_) return {ErrorCode::InvalidState,"GRAE Runtime failed; recreate Pipeline"};
    TrackingPlan plan;auto status=manager_.Prepare(detections,context,config_,plan);
    if (!status.ok()) return status;
    Output inference;status=runtime_->Cascade(plan.input.features.spatial,plan.input.features.history,inference);
    if (!status.ok()) {if (status.code!=ErrorCode::InvalidArgument && status.code!=ErrorCode::OutOfMemory) valid_=false;return status;}
    return manager_.Apply(plan,inference,output,before_commit);
}
Status Pipeline::Reset() {
    if (!valid_) return {ErrorCode::InvalidState,"GRAE Runtime failed; recreate Pipeline"};
    try {
        // Runtime's own error classification is authoritative (host OOM can be
        // retried; CUDA OOM may invalidate its context). An empty call checks
        // health without enqueuing either engine, before discarding CPU state.
        SpatialInput empty{0,{{0,18},{}},{{0,0,19},{}},{{0,0},{}}};
        HistoryInput history{0,{{0,0,12},{}},{{0,0},{}},{{0,128},{}}};
        Output ignored;
        const auto status=runtime_->Cascade(empty,history,ignored);
        if (!status.ok()) {
            if (status.code!=ErrorCode::InvalidArgument && status.code!=ErrorCode::OutOfMemory) valid_=false;
            return status;
        }
        return manager_.Reset();
    } catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"GRAE reset allocation failed"};}
}
} // namespace perception::grae
