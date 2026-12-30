#pragma once
#include "models/grae/features.hpp"
#include "association.hpp"
#include "kalman.hpp"
#include <functional>

namespace perception::grae_kf {
using namespace ::perception::grae;
struct TrackState {
    std::uint64_t id{0};
    TrackSnapshot snapshot;
    KalmanState kalman;
    int age{1}; // 1 on creation/match; pre-increment age decides retention/output
    bool observed{true};
};
struct TrackEstimate {
    std::uint64_t id{0};
    ObjectGeometry geometry; // reference frame; predicted output scales score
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
// CPU-only serial two-phase transaction: Prepare only mutates private scratch;
// Apply commits state and caller output together. Plans own their buffers,
// are instance-bound, and are invalid after commit/reset.
class TrackManager {
public:
    explicit TrackManager(Limits limits = {},
                          GRAEAssociationConfig association = {}, GRAELifecycleConfig lifecycle = {}, GRAEKalmanConfig kalman = {})
        : limits_(limits), association_config_(association), lifecycle_(lifecycle), kalman_config_(kalman) {}
    TrackManager(const TrackManager&)=delete;
    TrackManager& operator=(const TrackManager&)=delete;
    Status Prepare(GeometryFrame,const ClassMapping&,TrackingPlan&) const;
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
    const GRAEAssociationConfig association_config_;
    const GRAELifecycleConfig lifecycle_;
    const GRAEKalmanConfig kalman_config_;
    std::vector<TrackState> tracks_;
    std::uint64_t next_id_{1},revision_{0};
    std::optional<FrameHeader> last_header_;
    // Two candidate plans (this scratch and the caller's) alternate ownership.
    // Scratch is never a live plan; a failed Prepare cannot modify caller data.
    mutable TrackingPlan prepare_scratch_;
    mutable FeatureWorkspace feature_workspace_;
    mutable std::vector<TrackSnapshot> snapshots_;
    AssociationWorkspace association_workspace_;
    Association association_;
    std::vector<TrackState> candidate_tracks_;
    std::vector<int> matched_;
    std::vector<double> confidences_;
    std::vector<TrackEstimate> fresh_;
};
} // namespace perception::grae_kf
