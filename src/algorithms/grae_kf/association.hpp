#pragma once
#include "models/grae/geometry.hpp"
#include "models/grae/runtime.hpp"
#include "models/grae/assignment.hpp"

namespace perception::grae_kf {
using namespace ::perception::grae;
struct Match { std::size_t detection, track; double confidence; };
struct Association {
    std::vector<Match> matches;
    std::vector<std::size_t> unmatched_detections, unmatched_tracks;
};
// Private serial candidate storage. No association state survives as input to
// another solve; all results are derived from the current frame and logits.
struct AssociationWorkspace {
    Association candidate;
    Assignment assignment;
    AssignmentWorkspace solver;
    std::vector<double> affinity, costs;
    std::vector<std::size_t> available, group;
    std::vector<unsigned char> matched;
};
Status Associate(const GeometryFrame&, const std::vector<TrackSnapshot>& predicted,
                 const Tensor& affinity_logits, Association& output, const GRAEAssociationConfig& config = {});
Status Associate(const GeometryFrame&, const std::vector<TrackSnapshot>& predicted,
                 const Tensor& affinity_logits, Association& output, AssociationWorkspace& workspace,
                 const GRAEAssociationConfig& config = {});
} // namespace perception::grae_kf
