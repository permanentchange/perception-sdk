#pragma once
#include "track_manager.hpp"

namespace perception::grae {
// Private serial continuous-frame orchestrator; not an ITracker implementation.
class Pipeline {
public:
    static Status Create(const GRAETrackerConfig&,std::unique_ptr<Pipeline>& output);
    Status Update(const DetectionResult&,const FrameContext&,TrackingFrame& output,
                  const TrackManager::BeforeCommit& before_commit = {});
    Status Reset();
    const ClassMapping& class_mapping() const {return mapping_;}
    const TrackManager& manager() const {return manager_;}
private:
    Pipeline(const GRAETrackerConfig& config, ClassMapping mapping, std::unique_ptr<Runtime> runtime)
        : config_(config), mapping_(std::move(mapping)), runtime_(std::move(runtime)), manager_(runtime_->limits(),config.association,config.lifecycle) {}
    GRAETrackerConfig config_;
    const ClassMapping mapping_;
    std::unique_ptr<Runtime> runtime_;
    TrackManager manager_;
    // Serial Update reuses the caller-side owning candidate buffers. The
    // manager keeps a separate scratch plan for transactional Prepare.
    TrackingPlan plan_;
};
} // namespace perception::grae
