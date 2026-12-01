#pragma once

#include <cstdint>
#include <string>

namespace perception {

struct Vector2f { float x{0}, y{0}; };
struct Vector3f { float x{0}, y{0}, z{0}; };
struct Vector3d { double x{0}, y{0}, z{0}; };
struct Quaterniond { double w{1}, x{0}, y{0}, z{0}; };

// p_target = R * p_source + translation, metres, quaternion wxyz.
struct RigidTransform {
    Vector3d translation;
    Quaterniond rotation;
};

struct FrameHeader {
    std::int64_t timestamp_ns{0};
    std::uint64_t sequence_id{0};
    std::string frame_id;
};

struct EgoPose {
    std::int64_t timestamp_ns{0};
    std::string reference_frame_id;
    RigidTransform T_reference_from_ego;
};

// Upright box; geometric centre, length along local X, yaw in [-pi, pi).
struct Box3D {
    Vector3f center;
    float length{0};
    float width{0};
    float height{0};
    float yaw{0};
};

}  // namespace perception
