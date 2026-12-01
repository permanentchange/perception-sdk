#pragma once

#include <perception/export.hpp>

#include <cstdint>
#include <vector>

#include <perception/status.hpp>
#include <perception/types/results.hpp>
#include <perception/types/sensor.hpp>

namespace perception {

class PERCEPTION_API ITracker {
public:
    virtual ~ITracker() = default;

    // Recoverable errors preserve state; InvalidState requires Reset/recreation.
    [[nodiscard]] virtual Status Update(const DetectionResult& detections,
                                        const FrameContext& context,
                                        TrackingResult& result) = 0;
    [[nodiscard]] virtual Status Reset() = 0;
    [[nodiscard]] virtual const ClassTable& object_classes() const noexcept = 0;
    [[nodiscard]] virtual const std::vector<std::int32_t>& supported_class_ids()
        const noexcept = 0;

protected:
    ITracker() = default;
    ITracker(const ITracker&) = delete;
    ITracker& operator=(const ITracker&) = delete;
};

}  // namespace perception
