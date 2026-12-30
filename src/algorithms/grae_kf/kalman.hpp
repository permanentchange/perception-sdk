#pragma once
// Adapted from hmartiro/kalman-cpp, Copyright (c) 2014 Hayk Martirosyan.
// MIT license: third_party/licenses/kalman-cpp.LICENSE.
// Source: 6b1df697f672f897c2ac897b20a1cd7ef675f3e6.
#include <perception/grae_kf.hpp>
#include "models/grae/geometry.hpp"
#include <Eigen/Core>
#include <cmath>
#include <limits>

namespace perception::grae_kf {
inline bool ValidKalmanConfig(const GRAEKalmanConfig& c) noexcept {
    for (double value:{c.acceleration_std_mps2,c.position_measurement_std_m,
                       c.velocity_measurement_std_mps,c.initial_position_std_m,c.initial_velocity_std_mps}) {
        if (!std::isfinite(value) || value<=0 || !std::isfinite(value*value) || value*value==0) return false;
    }
    return true;
}
struct KalmanState {
    Eigen::Vector4d value{Eigen::Vector4d::Zero()}; // x,y,vx,vy in fixed reference
    Eigen::Matrix4d covariance{Eigen::Matrix4d::Zero()};
    bool initialized{false},velocity_known{false};
};
// Fixed-size, double-precision adaptation of kalman-cpp. No heap allocations
// on valid paths; each operation preserves its argument on failure.
class KalmanFilter {
public:
    static Status Initialize(const Vector3d&,const std::optional<grae::Velocity>&,
                             const GRAEKalmanConfig&,KalmanState&);
    static Status Predict(double dt,const GRAEKalmanConfig&,KalmanState&);
    static Status Correct(const Vector3d&,const std::optional<grae::Velocity>&,
                          const GRAEKalmanConfig&,KalmanState&);
};
} // namespace perception::grae_kf
