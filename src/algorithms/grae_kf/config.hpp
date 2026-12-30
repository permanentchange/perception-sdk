#pragma once
// Private GRAE model contract; never installed as SDK API.
#include <perception/grae_kf.hpp>
#include "models/grae/config.hpp"
#include "kalman.hpp"
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>
#include <limits>

namespace perception::grae_kf {
using namespace ::perception::grae;
inline void CheckAssociation(const GRAEAssociationConfig& a) {
    const auto unit=[](double x) { return std::isfinite(x) && x>=0 && x<=1; };
    Require(unit(a.high_score_threshold) && unit(a.high_score_cost_limit) &&
            unit(a.low_score_cost_limit) && unit(a.neural_affinity_weight) &&
            std::isfinite(a.distance_scale_m) && a.distance_scale_m>0,
            "Invalid GRAE association parameters",ErrorCode::InvalidConfig);
}
inline void CheckParameters(const GRAEAssociationConfig& association,
                            const GRAELifecycleConfig& lifecycle) {
    CheckAssociation(association);
    Require(std::isfinite(lifecycle.new_track_score_threshold) && lifecycle.new_track_score_threshold>=0 &&
            lifecycle.new_track_score_threshold<=1 && std::isfinite(lifecycle.predicted_score_scale) &&
            lifecycle.predicted_score_scale>=0 && lifecycle.predicted_score_scale<=1 &&
            lifecycle.max_missed_frames>=0 && lifecycle.max_missed_frames<std::numeric_limits<std::int32_t>::max() &&
            lifecycle.prediction_output_frames>=0 && lifecycle.prediction_output_frames<=lifecycle.max_missed_frames,
            "Invalid GRAE lifecycle parameters",ErrorCode::InvalidConfig);
}
} // namespace perception::grae_kf
