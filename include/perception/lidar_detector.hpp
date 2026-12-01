#pragma once

#include <perception/export.hpp>

#include <perception/status.hpp>
#include <perception/types/results.hpp>
#include <perception/types/sensor.hpp>

namespace perception {

// Single-frame LiDAR detection. Inputs are borrowed until synchronous return.
class PERCEPTION_API ILidarDetector {
public:
    virtual ~ILidarDetector() = default;
    // On failure result is unchanged; DeviceLost needs process/device recovery.
    [[nodiscard]] virtual Status Infer(const PointCloudView& cloud,
                                       DetectionResult& result) = 0;
    [[nodiscard]] virtual const ClassTable& object_classes() const noexcept = 0;
protected:
    ILidarDetector() = default;
    ILidarDetector(const ILidarDetector&) = delete;
    ILidarDetector& operator=(const ILidarDetector&) = delete;
};

}  // namespace perception
