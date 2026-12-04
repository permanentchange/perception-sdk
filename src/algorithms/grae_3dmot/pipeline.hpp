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
    const TrackManager& manager() const {return manager_;}
private:
    Pipeline(const GRAETrackerConfig& config, std::unique_ptr<Runtime> runtime)
        : config_(config), runtime_(std::move(runtime)), manager_(runtime_->limits()) {}
    GRAETrackerConfig config_;
    std::unique_ptr<Runtime> runtime_;
    TrackManager manager_;
};
} // namespace perception::grae
