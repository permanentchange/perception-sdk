#pragma once
#include "geometry.hpp"
#include "runtime.hpp" // Plain CPU tensor types only; no Runtime/Engine invocation here.

namespace perception::grae {
struct Features {
    SpatialInput spatial;
    HistoryInput history;
};
struct PreparedInput {
    GeometryFrame detections; // filtered/source indices and SDK/model classes retained
    Features features;
};
// Per-instance scratch for the CPU feature hot path. Owns only temporary
// arrays, never the committed track state or caller output.
struct FeatureWorkspace {
    std::vector<std::array<double,kGeometryDimension>> geometry_values;
    std::vector<std::array<float,kTemporalDimension>> detection_info, track_info;
};
// Exact predictor.py port order. All objects must share the current reference
// frame/header; history.predicted is caller-owned prediction, never updated here.
Status BuildFeatures(const GeometryFrame&, const std::vector<TrackSnapshot>&, Features& output, Limits limits = {});
// Consume already converted geometry, preserving source/filtered indices.
Status PrepareInputs(GeometryFrame, const ClassMapping&, const std::vector<TrackSnapshot>&,
                     PreparedInput& output, Limits limits = {});
// Internal candidate-only variant: reuses the destination tensor capacity.
// On failure scratch may be partially written. Never pass published output,
// committed state, or a live plan; Prepare exchanges candidates only on success.
Status PrepareInputsScratch(GeometryFrame, const ClassMapping&,
                            const std::vector<TrackSnapshot>&, PreparedInput& scratch,
                            FeatureWorkspace&, Limits);
// SDK adapter + class mapping + feature construction. The caller can pass
// features.spatial/history directly to Runtime::Cascade, or its separate entries.
Status PrepareInputs(const DetectionResult&, const FrameContext&, const GRAETrackerConfig&,
                     const std::vector<TrackSnapshot>&, PreparedInput& output, Limits limits = {});
} // namespace perception::grae
