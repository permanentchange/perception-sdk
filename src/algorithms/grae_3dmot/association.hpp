#pragma once
#include "geometry.hpp"
#include "runtime.hpp"

namespace perception::grae {
struct Match { std::size_t detection, track; double confidence; };
struct Association {
    std::vector<Match> matches;
    std::vector<std::size_t> unmatched_detections, unmatched_tracks;
};
Status Associate(const GeometryFrame&, const std::vector<TrackSnapshot>& predicted,
                 const Tensor& affinity_logits, Association& output);
} // namespace perception::grae
