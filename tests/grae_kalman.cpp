#include "algorithms/grae_kf/kalman.hpp"
#include <Eigen/Eigenvalues>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace perception;
using namespace perception::grae_kf;
namespace {
void Check(bool value,const char* message) {if (!value) throw std::runtime_error(message);}
void Ok(const Status& status) {if (!status.ok()) throw std::runtime_error(status.message);}
void Near(double a,double b) {Check(std::abs(a-b)<1e-9,"numeric reference");}
}
int main() {
    try {
        GRAEKalmanConfig c;KalmanState state;
        const std::optional<grae::Velocity> raw=grae::Velocity{{100,0,0},true};
        Ok(KalmanFilter::Initialize({0,0,1},raw,c,state));
        Check(!state.velocity_known && state.value(2)==0,"default ignores raw detector speed");
        Ok(KalmanFilter::Predict(1,c,state));
        Near(state.covariance(0,0),26.09);Near(state.covariance(0,2),27);Near(state.covariance(2,2),29);
        Ok(KalmanFilter::Correct({1,0,1},raw,c,state));
        Near(state.value(0),26.09/26.18);Near(state.value(2),27/26.18);
        Check(state.velocity_known,"second observation provides estimated speed");
        const auto before=state;
        for (double dt:{0.,-1.,std::numeric_limits<double>::infinity()}) {
            Check(!KalmanFilter::Predict(dt,c,state).ok(),"invalid dt");
            Check(state.value==before.value && state.covariance==before.covariance,"failed prediction preserves state");
        }
        Check(!KalmanFilter::Correct({std::numeric_limits<double>::quiet_NaN(),0,0},{},c,state).ok(),"NaN observation");
        Check(state.value==before.value && state.covariance==before.covariance,"failed correction preserves state");
        c.use_detection_velocity=true;Ok(KalmanFilter::Initialize({0,0,1},raw,c,state));
        Check(state.velocity_known && state.value(2)==100,"optional velocity initialization");
        c={};Ok(KalmanFilter::Initialize({0,0,1},{},c,state));
        for (int i=1;i<=300;++i) {
            const double dt=(i%2) ? .07 : .13;
            Ok(KalmanFilter::Predict(dt,c,state));
            Ok(KalmanFilter::Correct({(i%2) ? .05 : -.05,0,1},{},c,state));
            Check((state.covariance-state.covariance.transpose()).norm()<1e-10,"symmetric covariance");
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> eigen(state.covariance);
            Check(eigen.info()==Eigen::Success && eigen.eigenvalues().minCoeff()>=-1e-10,"positive semidefinite covariance");
        }
        Check(std::abs(state.value(2))<.2,"stationary jitter does not become raw finite-difference speed");
        c.position_measurement_std_m=0;Check(!ValidKalmanConfig(c),"zero covariance rejected");
        c={};c.acceleration_std_mps2=std::numeric_limits<double>::infinity();Check(!ValidKalmanConfig(c),"infinite noise");
        std::cout<<"PASS Kalman analytic reference, timing, unknown/raw velocity, jitter and covariance\n";return 0;
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
