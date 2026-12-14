#pragma once
// Private CPU geometry adapter; no detector, GPU or third-party math dependency.
#include <perception/grae_3dmot.hpp>
#include "contract.hpp"
#include <cstddef>
#include <map>
#include <optional>

namespace perception::grae {
// SDK only measures XY velocity. Its lift uses the documented source-plane
// motion assumption; the flag prevents treating the inferred vertical zero as measured.
struct Velocity {
    Vector3d value;
    bool source_plane_assumption{false};
};
struct ObjectGeometry {
    FrameHeader header; // frame and time at which center/rotation are expressed
    Vector3d center;
    Quaterniond rotation; // wxyz, full orientation; quaternion sign is preserved
    Vector3d size_wlh; // x=width, y=length, z=height; local dimensions never rotate
    float score{0};
    std::int32_t class_id{0};
    int model_class_index{-1};
    std::int64_t observation_time_ns{0}; // last actual observation, not prediction time
    std::optional<Velocity> velocity;
    std::size_t original_detection_index{0};
};
struct GeometryFrame {
    FrameHeader header; // fixed reference frame, including for empty detections
    std::vector<ObjectGeometry> objects;
    std::vector<std::size_t> filtered_detection_indices;
};
struct TrackSnapshot {
    ObjectGeometry predicted; // caller predicts into current reference frame/time
    std::array<float,kFeatureDimension> motion_feature{};
};
// -1 means a declared but unsupported class, not an unknown class ID.
using ClassMapping = std::map<std::int32_t,int>;
Status BuildClassMapping(const ClassTable&, ClassMapping& output,
                         const std::optional<GRAEClassMapping>& bindings = std::nullopt);
Status InverseTransform(const RigidTransform&, RigidTransform& output);
Status TransformGeometry(const ObjectGeometry&, const RigidTransform& target_from_source,
                         const std::string& source_frame, const std::string& target_frame,
                         ObjectGeometry& output);
// Mapping is immutable and validated at creation in the formal pipeline.
Status DetectionsToReference(const DetectionResult&, const FrameContext&, const std::string& ego_frame_id,
                             const ClassMapping&, GeometryFrame& output);
// Standalone CPU/diagnostic adapter validates and builds its mapping once.
Status DetectionsToReference(const DetectionResult&, const FrameContext&, const GRAETrackerConfig&,
                             GeometryFrame& output);
// Reject tilted boxes rather than silently project a full orientation into yaw.
// Uses the inverse of the matching current EgoPose; frame/time must agree.
Status GeometryToEgo(const ObjectGeometry&, const FrameContext&, const std::string& ego_frame_id,
                     Detection& output);
// Shared private validation for CPU geometry/features. Throws grae::Failure.
void ValidateGeometry(const ObjectGeometry&);
} // namespace perception::grae
