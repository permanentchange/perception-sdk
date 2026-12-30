// Adapted from hmartiro/kalman-cpp, Copyright (c) 2014 Hayk Martirosyan.
// MIT license: third_party/licenses/kalman-cpp.LICENSE.
// Source: 6b1df697f672f897c2ac897b20a1cd7ef675f3e6.
// SDK changes: fixed XY/CV state; split prediction/correction; dt-dependent Q;
// linear solves, Joseph covariance update, validation and candidate publication.
#include "kalman.hpp"
#include <Eigen/Cholesky>
#include <algorithm>

namespace perception::grae_kf {
namespace {
bool Finite(const Vector3d& v) noexcept {return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);}
bool ValidState(const KalmanState& s) {
    if (!s.initialized || !s.value.allFinite() || !s.covariance.allFinite()) return false;
    const double scale=std::max(1.,s.covariance.cwiseAbs().maxCoeff());
    const double tolerance=64*std::numeric_limits<double>::epsilon()*scale;
    if ((s.covariance-s.covariance.transpose()).cwiseAbs().maxCoeff()>tolerance) return false;
    const Eigen::LDLT<Eigen::Matrix4d> factor(s.covariance);
    return factor.info()==Eigen::Success && factor.vectorD().allFinite() && factor.vectorD().minCoeff()>=-tolerance;
}
bool CorrectPair(const Eigen::Vector2d& measurement,int offset,double stddev,KalmanState& state) {
    Eigen::Matrix<double,2,4> h=Eigen::Matrix<double,2,4>::Zero();
    h.block<2,2>(0,offset).setIdentity();
    const Eigen::Matrix2d r=Eigen::Matrix2d::Identity()*(stddev*stddev);
    const Eigen::Matrix<double,4,2> ph=state.covariance*h.transpose();
    const Eigen::Matrix2d innovation=h*ph+r;
    if (!innovation.allFinite()) return false;
    const Eigen::LDLT<Eigen::Matrix2d> factor(innovation);
    if (factor.info()!=Eigen::Success || !factor.vectorD().allFinite() || factor.vectorD().minCoeff()<=0) return false;
    const Eigen::Matrix<double,4,2> gain=factor.solve(ph.transpose()).transpose();
    state.value+=gain*(measurement-h*state.value);
    const Eigen::Matrix4d residual=Eigen::Matrix4d::Identity()-gain*h;
    const Eigen::Matrix4d posterior=residual*state.covariance*residual.transpose()+gain*r*gain.transpose();
    state.covariance=0.5*posterior+0.5*posterior.transpose();
    return ValidState(state);
}
} // namespace
Status KalmanFilter::Initialize(const Vector3d& position,const std::optional<grae::Velocity>& velocity,
                                const GRAEKalmanConfig& c,KalmanState& output) {
    if (!ValidKalmanConfig(c)) return {ErrorCode::InvalidConfig,"Invalid GRAEKF Kalman parameters"};
    if (!Finite(position) || (velocity && !Finite(velocity->value)))
        return {ErrorCode::InvalidArgument,"Non-finite GRAEKF observation"};
    KalmanState next;next.value<<position.x,position.y,0,0;
    next.velocity_known=c.use_detection_velocity && velocity.has_value();
    if (next.velocity_known) next.value.tail<2>()<<velocity->value.x,velocity->value.y;
    const double velocity_std=next.velocity_known ? c.velocity_measurement_std_mps : c.initial_velocity_std_mps;
    next.covariance.diagonal()<<c.initial_position_std_m*c.initial_position_std_m,
        c.initial_position_std_m*c.initial_position_std_m,velocity_std*velocity_std,velocity_std*velocity_std;
    next.initialized=true;
    if (!ValidState(next)) return {ErrorCode::InferenceFailed,"Invalid initial Kalman covariance"};
    output=next;return {};
}
Status KalmanFilter::Predict(double dt,const GRAEKalmanConfig& c,KalmanState& output) {
    if (!ValidKalmanConfig(c)) return {ErrorCode::InvalidConfig,"Invalid GRAEKF Kalman parameters"};
    if (!std::isfinite(dt) || dt<=0) return {ErrorCode::InvalidArgument,"Kalman dt must be finite and positive"};
    if (!ValidState(output)) return {ErrorCode::InvalidState,"Invalid stored Kalman state"};
    auto next=output;
    Eigen::Matrix4d a=Eigen::Matrix4d::Identity();a(0,2)=dt;a(1,3)=dt;
    Eigen::Matrix<double,4,2> acceleration=Eigen::Matrix<double,4,2>::Zero();
    acceleration.topRows<2>()=Eigen::Matrix2d::Identity()*(.5*dt*dt*c.acceleration_std_mps2);
    acceleration.bottomRows<2>()=Eigen::Matrix2d::Identity()*(dt*c.acceleration_std_mps2);
    next.value=a*output.value;
    const Eigen::Matrix4d prior=a*output.covariance*a.transpose()+acceleration*acceleration.transpose();
    next.covariance=.5*prior+.5*prior.transpose();
    if (!ValidState(next)) return {ErrorCode::InferenceFailed,"Kalman prediction overflow/invalid covariance"};
    output=next;return {};
}
Status KalmanFilter::Correct(const Vector3d& position,const std::optional<grae::Velocity>& velocity,
                             const GRAEKalmanConfig& c,KalmanState& output) {
    if (!ValidKalmanConfig(c)) return {ErrorCode::InvalidConfig,"Invalid GRAEKF Kalman parameters"};
    if (!ValidState(output)) return {ErrorCode::InvalidState,"Invalid stored Kalman state"};
    if (!Finite(position) || (velocity && !Finite(velocity->value)))
        return {ErrorCode::InvalidArgument,"Non-finite GRAEKF observation"};
    auto next=output;
    if (!CorrectPair({position.x,position.y},0,c.position_measurement_std_m,next) ||
        (c.use_detection_velocity && velocity &&
         !CorrectPair({velocity->value.x,velocity->value.y},2,c.velocity_measurement_std_mps,next)))
        return {ErrorCode::InferenceFailed,"Kalman correction failed/invalid covariance"};
    next.velocity_known=true;output=next;return {};
}
} // namespace perception::grae_kf
