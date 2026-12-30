#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <perception/types/buffer.hpp>
#include <perception/types/geometry.hpp>

namespace perception {

struct ClassInfo {
    std::int32_t id{0};
    std::string name;
};
using ClassTable = std::vector<ClassInfo>;

struct Detection {
    Box3D box;
    std::int32_t class_id{0};
    float score{0};
    std::optional<Vector2f> velocity;
};

struct DetectionResult {
    FrameHeader header;
    std::vector<Detection> objects;
};

inline constexpr std::uint8_t kOccupancyFree = 0;
inline constexpr std::uint8_t kOccupancyUnknown = 255;

// Dense uint8 labels in XYZ order, Z fastest. Origin is the minimum corner.
struct OccupancyResult {
    FrameHeader header;
    Vector3f origin;
    Vector3f voxel_size;
    std::uint32_t size_x{0};
    std::uint32_t size_y{0};
    std::uint32_t size_z{0};
    Buffer labels;
};

struct TrackedObject {
    std::uint64_t track_id{0};
    Box3D box;
    std::int32_t class_id{0};
    float score{0};
    std::optional<Vector2f> velocity;
};

// Each snapshot retains its original Ego frame and pose; histories never recurse.
struct TrackingSnapshot {
    FrameHeader header;
    EgoPose ego_pose;
    std::vector<TrackedObject> objects;
};

struct TrackingResult {
    FrameHeader header;
    std::vector<TrackedObject> objects;
    std::vector<TrackingSnapshot> history{};
};

struct TrajectoryPoint {
    std::int64_t timestamp_ns{0};
    Vector3d position;
};

struct ObjectPrediction {
    std::uint64_t track_id{0};
    std::vector<TrajectoryPoint> points;
};

// All future positions use the fixed Ego basis of header, not future Ego frames.
struct PredictionResult {
    FrameHeader header;
    std::vector<ObjectPrediction> objects;
};

// Both results describe the same current Ego frame and are published together.
struct DetectionTrackingResult {
    DetectionResult detection;
    TrackingResult tracking;
};

struct DetectionTrackingPredictionResult {
    DetectionResult detection;
    TrackingResult tracking;
    PredictionResult prediction;
};

struct BEVFusionResult {
    DetectionResult detection;
    OccupancyResult occupancy;
};

}  // namespace perception
