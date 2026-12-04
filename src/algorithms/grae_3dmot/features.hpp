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
// Exact predictor.py port order. All objects must share the current reference
// frame/header; history.predicted is caller-owned prediction, never updated here.
Status BuildFeatures(const GeometryFrame&, const std::vector<TrackSnapshot>&, Features& output, Limits limits = {});
// Consume already converted geometry, preserving source/filtered indices.
Status PrepareInputs(GeometryFrame, const ClassMapping&, const std::vector<TrackSnapshot>&,
                     PreparedInput& output, Limits limits = {});
// SDK adapter + class mapping + feature construction. The caller can pass
// features.spatial/history directly to Runtime::Cascade, or its separate entries.
Status PrepareInputs(const DetectionResult&, const FrameContext&, const GRAETrackerConfig&,
                     const std::vector<TrackSnapshot>&, PreparedInput& output, Limits limits = {});
} // namespace perception::grae
