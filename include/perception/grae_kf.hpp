#pragma once
#include <perception/grae_3dmot.hpp>
namespace perception {
struct GRAEKalmanConfig {
    // Per-interval random acceleration: Q = sigma_a^2 B B^T,
    // B = [(dt^2/2) I; dt I], using the actual successful frame interval.
    double acceleration_std_mps2{2.0};
    // Measurement standard deviations; each axis uses the same variance.
    double position_measurement_std_m{0.3};
    double velocity_measurement_std_mps{1.0};
    double initial_position_std_m{0.3};
    // Used when no enabled raw detector velocity is available at birth.
    double initial_velocity_std_mps{5.0};
    // Observe original detector velocity, never position-difference velocity.
    bool use_detection_velocity{false};
};
struct GRAEKFTrackerConfig {
    GRAEModelConfig model;
    std::int32_t device_id{0};
    std::string ego_frame_id{"ego"};
    ClassTable object_classes;
    std::optional<GRAEClassMapping> class_mapping{};
    GRAEHistoryConfig history;
    GRAEAssociationConfig association;
    GRAELifecycleConfig lifecycle;
    GRAEKalmanConfig kalman;
};
// GRAE association with a planar XY/velocity KF in the continuous reference frame.
// Update/Reset, transactional failures and owning history follow ITracker.
class PERCEPTION_API IGRAEKFTracker : public ITracker {
public:
    ~IGRAEKFTracker() override = default;
protected:
    IGRAEKFTracker() = default;
};
[[nodiscard]] PERCEPTION_API Status LoadGRAEKFTrackerConfig(const std::string&,GRAEKFTrackerConfig&);
[[nodiscard]] PERCEPTION_API Status CreateGRAEKFTracker(const GRAEKFTrackerConfig&,std::unique_ptr<IGRAEKFTracker>&);
[[nodiscard]] PERCEPTION_API Status LoadGRAEKFTrackerConfig(const std::string&, GRAEKFTrackerConfig&, const std::string& section);
} // namespace perception
