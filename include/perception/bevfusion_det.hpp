#pragma once
#include <perception/export.hpp>
#include <perception/status.hpp>
#include <perception/types/results.hpp>
#include <perception/types/sensor.hpp>
#include <memory>
#include <array>
#include <string>
#include <vector>

namespace perception {
// Optional native model calibration, row-major 4x4, column-vector convention.
// Preserves serialized Float32 matrices without a matrix/quaternion round trip.
struct BEVFusionDetCameraCalibration {
    std::string camera_id;
    std::uint32_t image_width{0}, image_height{0};
    std::array<float,16> cam2img{};
    std::array<float,16> cam2lidar{};
    std::array<float,16> lidar2img{};
};
// BEVFusionDet detection only. Host RGB8 images and host Float32 point fields.
// Input points are already in model_frame_id. No synchronization/deskew is performed.
struct BEVFusionDetConfig {
    std::string model_config_path;
    std::int32_t device_id{0};
    std::string model_frame_id{"lidar"};
    std::string ego_frame_id{"ego"};
    RigidTransform T_ego_from_lidar;
    std::vector<CameraCalibration> cameras;
    // Use either cameras (ego pinhole) or model_calibrations, never both.
    std::vector<BEVFusionDetCameraCalibration> model_calibrations;
    // All model-declared logical slots are retained. Missing enabled cameras are errors.
    std::vector<std::string> disabled_camera_ids;
    std::int64_t max_time_delta_ns{0};
    // Final output confidence threshold, default 0.3. Zero disables this final filter; model decoding thresholds still apply.
    float score_threshold{0.3f};
    // Optional diagnostics, new subdirectory per successful inference; no tensor injection.
    std::string diagnostic_directory;
};
class PERCEPTION_API IBEVFusionDet {
public:
    virtual ~IBEVFusionDet() = default;
    // Serial use per instance. Successful return owns its output and synchronizes GPU work.
    // Failure leaves result untouched. Velocity is absent until units are established.
    [[nodiscard]] virtual Status Infer(const FrameBundle&, DetectionResult&) = 0;
    [[nodiscard]] virtual const ClassTable& object_classes() const noexcept = 0;
    [[nodiscard]] virtual const std::vector<std::string>& required_camera_ids() const noexcept = 0;
protected:
    IBEVFusionDet() = default;
    IBEVFusionDet(const IBEVFusionDet&) = delete;
    IBEVFusionDet& operator=(const IBEVFusionDet&) = delete;
};
[[nodiscard]] PERCEPTION_API Status LoadBEVFusionDetConfig(const std::string&, BEVFusionDetConfig&);
[[nodiscard]] PERCEPTION_API Status CreateBEVFusionDet(const BEVFusionDetConfig&, std::unique_ptr<IBEVFusionDet>&);
} // namespace perception
