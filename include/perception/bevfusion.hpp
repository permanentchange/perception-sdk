#pragma once

#include <perception/export.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <perception/status.hpp>
#include <perception/types/results.hpp>
#include <perception/types/sensor.hpp>

namespace perception {

struct BEVFusionConfig {
    std::string model_config_path;
    std::int32_t device_id{0};
    MemoryType occupancy_memory_type{MemoryType::Host};
    std::string ego_frame_id{"ego"};
    std::vector<CameraCalibration> cameras;
};

class PERCEPTION_API IBEVFusion {
public:
    virtual ~IBEVFusion() = default;

    // Both outputs are valid only when Status is Ok.
    [[nodiscard]] virtual Status Infer(const FrameBundle& frame,
                                       BEVFusionResult& result) = 0;
    [[nodiscard]] virtual const ClassTable& object_classes() const noexcept = 0;
    [[nodiscard]] virtual const ClassTable& occupancy_classes() const noexcept = 0;
    [[nodiscard]] virtual const std::vector<std::string>& required_camera_ids()
        const noexcept = 0;

protected:
    IBEVFusion() = default;
    IBEVFusion(const IBEVFusion&) = delete;
    IBEVFusion& operator=(const IBEVFusion&) = delete;
};

[[nodiscard]] PERCEPTION_API Status LoadBEVFusionConfig(const std::string& yaml_path,
                                         BEVFusionConfig& config);
[[nodiscard]] PERCEPTION_API Status CreateBEVFusion(const BEVFusionConfig& config,
                                     std::unique_ptr<IBEVFusion>& instance);

}  // namespace perception
