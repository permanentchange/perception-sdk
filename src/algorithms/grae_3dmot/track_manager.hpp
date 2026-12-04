#pragma once
#include "features.hpp"
#include "association.hpp"
#include <functional>

namespace perception::grae {
struct TrackState {
    std::uint64_t id{0};
    TrackSnapshot snapshot;
    Vector3d last_observed_center;
    int age{1}; // 1 on creation/match; pre-increment age decides retention/output
    bool observed{true};
};
struct TrackEstimate {
    std::uint64_t id{0};
    ObjectGeometry geometry; // reference frame; predicted copy has score*0.1
    bool predicted{false};
    std::optional<std::size_t> detection_index; // original SDK index, absent on prediction
    std::optional<double> confidence; // fused association, absent on new/predicted tracks
};
struct TrackingFrame {
    FrameHeader header;
    std::vector<TrackEstimate> objects;
};
class TrackManager;
struct TrackingPlan {
    PreparedInput input;
    std::vector<TrackState> predicted;
private:
    friend class TrackManager;
    const TrackManager* owner{nullptr};
    std::uint64_t revision{0};
};
// Checked internal counter helper; zero means exhausted. UINT64_MAX is usable.
Status AllocateTrackId(std::uint64_t& next, std::uint64_t& assigned);
// CPU-only two-phase transaction: Prepare does not mutate; Apply commits state
// and caller output together. Plans are instance-bound and invalid after commit/reset.
class TrackManager {
public:
    explicit TrackManager(Limits limits = {}) : limits_(limits) {}
    TrackManager(const TrackManager&)=delete;
    TrackManager& operator=(const TrackManager&)=delete;
    Status Prepare(const DetectionResult&,const FrameContext&,const GRAETrackerConfig&,TrackingPlan&) const;
    // Called on the complete candidate before the no-throw commit. Must not
    // reenter this manager. A failure leaves state, plan and output unchanged.
    using BeforeCommit = std::function<Status(const TrackingFrame&)>;
    Status Apply(const TrackingPlan&,const Output& inference,TrackingFrame& output,
                 const BeforeCommit& before_commit = {});
    Status Reset(); // new lifetime starts at ID=1 and accepts a new reference/time
    const std::vector<TrackState>& tracks() const {return tracks_;}
    std::uint64_t next_id() const {return next_id_;}
    const std::optional<FrameHeader>& last_header() const {return last_header_;}
private:
    const Limits limits_;
    std::vector<TrackState> tracks_;
    std::uint64_t next_id_{1},revision_{0};
    std::optional<FrameHeader> last_header_;
};
} // namespace perception::grae
