#pragma once
#include <perception/export.hpp>
#include <perception/status.hpp>
#include <perception/types/results.hpp>
#include <perception/types/sensor.hpp>
#include <memory>
#include <map>
#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include <optional>

namespace perception {
// Optional native pinhole calibration for frozen/reference datasets.
struct BEVFusionDetCameraCalibration {
    std::array<float,16> cam2img{},cam2lidar{},lidar2img{};
};
enum class BEVFusionDetCameraModel : std::uint8_t { Pinhole, OpenCVFisheye };
struct BEVFusionDetCameraSource {
    std::uint32_t width{},height{};
    BEVFusionDetCameraModel model{BEVFusionDetCameraModel::Pinhole};
    std::array<double,4> intrinsic{}; // fx, fy, cx, cy
    std::array<double,4> distortion{}; // OpenCV fisheye k1..k4
};
struct BEVFusionDetUndistort {
    std::uint32_t width{},height{}; // logical rectification canvas
    std::optional<std::array<double,4>> intrinsic; // explicit K'
    std::optional<double> balance; // alternative to explicit K'
    std::optional<double> fov_scale;
    std::array<std::uint8_t,3> border_rgb{};
};
struct BEVFusionDetCrop {std::uint32_t left{},top{},width{},height{};};
struct BEVFusionDetResize {
    std::uint32_t width{},height{};
    bool antialias{true}; // bilinear, adaptive footprint sampling
};
struct BEVFusionDetNormalize {
    std::array<float,3> mean{},stddev{}; // RGB8 units
};
struct BEVFusionDetCameraPreprocessing {
    std::optional<BEVFusionDetUndistort> undistort;
    std::optional<BEVFusionDetCrop> crop;
    BEVFusionDetResize resize;
    BEVFusionDetNormalize normalize;
};
struct BEVFusionDetCameraConfig {
    std::string camera_id;
    RigidTransform T_ego_from_camera;
    BEVFusionDetCameraSource source;
    BEVFusionDetCameraPreprocessing preprocessing;
    // Pinhole reference only; mutually exclusive with T_ego_from_camera in YAML.
    std::optional<BEVFusionDetCameraCalibration> native_calibration;
};
struct BEVFusionDetModelSpec {
    std::array<float,6> point_range{},post_range{};
    std::array<float,3> voxel{},dbound{};
    std::array<std::array<double,3>,3> pool_bounds{};
    std::array<int,3> grid{},sparse_shape{};
    std::array<int,2> image{},feature{},bev{},max_voxels{};
    std::array<int,5> sparse_dense{};
    std::array<float,2> pc_range{};
    int views{},camera_channels{},classes{},queries{},hidden{},lidar_channels{},max_points{},stride{},nms_kernel{};
    float score_threshold{};
    std::vector<float> frustum_x,frustum_y,frustum_depth;
    std::vector<std::string> class_names,slots;
};
struct BEVFusionDetTensorConfig {std::string dtype;std::vector<std::int64_t> shape;};
struct BEVFusionDetGraphConfig {
    std::string file, format;
    std::map<std::string,BEVFusionDetTensorConfig> inputs, outputs;
};
struct BEVFusionDetModelConfig {
    BEVFusionDetModelSpec spec;
    std::map<std::string,BEVFusionDetGraphConfig> graphs;
    std::map<std::string,std::string> query_inputs;
    ClassTable classes;
    std::vector<std::string> slots;
};

// BEVFusionDet detection only. Host RGB8 images and host Float32 point fields.
// Input XYZ must already match the model's trained coordinate convention.
// No synchronization/deskew or input point coordinate conversion is performed.
struct BEVFusionDetConfig {
    BEVFusionDetModelConfig model;
    std::int32_t device_id{0};
    std::string point_cloud_frame_id{"lidar"}; // Matches PointCloudView::header.frame_id.
    std::string ego_frame_id{"ego"}; // Context and DetectionResult frame; Ego FLU.
    // p_ego = T_ego_from_point_cloud * p_point_cloud; translation + Yaw only.
    // Frame names identify coordinates; changing a name does not transform data.
    RigidTransform T_ego_from_point_cloud;
    std::vector<BEVFusionDetCameraConfig> cameras;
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
[[nodiscard]] PERCEPTION_API Status LoadBEVFusionDetConfig(const std::string&, BEVFusionDetConfig&, const std::string& section);
[[nodiscard]] PERCEPTION_API Status CreateBEVFusionDet(const BEVFusionDetConfig&, std::unique_ptr<IBEVFusionDet>&);
} // namespace perception
