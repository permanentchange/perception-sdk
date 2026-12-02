#pragma once
#include <perception/bevfusion_det.hpp>
#include <Eigen/Dense>
#include <array>
#include <map>
#include <filesystem>
#include <stdexcept>

namespace perception::bevfusion_det {
using Mat4 = Eigen::Matrix4f;
struct Failure : std::runtime_error {
    ErrorCode code;
    Failure(ErrorCode c,const std::string& s):std::runtime_error(s),code(c){}
};
inline void Require(bool condition,const std::string& message,ErrorCode c=ErrorCode::InvalidArgument) {
    if(!condition) throw Failure(c,message);
}
Mat4 Transform(const RigidTransform&);
struct Camera {
    Mat4 cam2lidar=Mat4::Identity(), K=Mat4::Identity(), aug=Mat4::Identity(), lidar2img=Mat4::Identity();
    bool valid{false};
};
struct Voxels {
    std::vector<float> points,means;
    std::vector<std::int32_t> coors,counts;
};
Voxels Voxelize(const PointCloudView&);
void CheckSparseCapacity(const Voxels&);
// Returns normalized planar RGB, and image augmentation matrix.
std::vector<float> Preprocess(const ImageView&,Mat4& augmentation);
std::vector<float> Geometry(const std::array<Camera,5>&);
struct PoolPlan {std::vector<int> order,starts,ranks;};
PoolPlan MakePoolPlan(const std::vector<float>&,const std::vector<float>& mask);
std::vector<std::int64_t> Queries(const std::vector<float>&);
DetectionResult Decode(const std::map<std::string,std::vector<float>>&,const BEVFusionDetConfig&,const FrameHeader&);
void SaveNpy(const std::filesystem::path&,const void*,const std::vector<std::int64_t>&,const std::string&);
} // namespace perception::bevfusion_det
