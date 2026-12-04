#pragma once
// Fixed GRAE model specification, private and CPU-only.
#include <array>

namespace perception::grae {
inline constexpr int kMaxDetections = 128;
inline constexpr int kMaxTracks = 256;
inline constexpr int kFeatureDimension = 128;
inline constexpr int kClassCount = 7;
inline constexpr int kGeometryDimension = 10;
inline constexpr int kCoordinateDimension = 18;
inline constexpr int kSpatialDimension = 19;
inline constexpr int kTemporalDimension = 12;
inline constexpr std::array<const char*, kClassCount> kClasses{
    "car", "pedestrian", "bicycle", "bus", "motorcycle", "trailer", "truck"};

// Actual profile maxima, checked against the engine at Runtime creation.
struct Limits {
    int n{kMaxDetections};
    int m{kMaxTracks};
};
inline bool ValidLimits(Limits limits) {
    return limits.n > 0 && limits.n <= kMaxDetections &&
           limits.m > 0 && limits.m <= kMaxTracks;
}
} // namespace perception::grae
