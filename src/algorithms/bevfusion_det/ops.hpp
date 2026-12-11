#pragma once
#include <perception/bevfusion_det.hpp>
#include <Eigen/Dense>
#include <array>
#include "model_spec.hpp"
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
void RequireTensorShape(const std::vector<std::int64_t>& actual,
                        const std::vector<std::int64_t>& expected,const std::string& name);
// Shared CPU/GPU-entry metadata checks. Payload and numerical policies stay local.
std::array<std::size_t,5> ValidatePointInput(const PointCloudView&);
void ValidateImageInput(const ImageView&, unsigned width, unsigned height);
struct Camera {
    Mat4 cam2lidar=Mat4::Identity(), K=Mat4::Identity(), aug=Mat4::Identity(), lidar2img=Mat4::Identity();
    bool valid{false};
};
struct Voxels {
    std::vector<float> points,means;
    std::vector<std::int32_t> coors,counts;
};
// Private, instance-owned scratch. The flat lookup is reset every frame; no
// point-dependent data is cached between frames. Capacity grows on demand.
struct VoxelWorkspace {
    Voxels voxels;
    std::vector<int> keys,ids;
    std::vector<std::array<float,20>> sums;
};
Voxels Voxelize(const PointCloudView&,const ModelSpec&);
const Voxels& Voxelize(const PointCloudView&,VoxelWorkspace&,const ModelSpec&);
struct ResizeCoefficient {int start;std::vector<int> weights;};
struct PreprocessPlan {
    int output_height{},output_width{};
    std::array<float,3> mean{},stddev{};
    unsigned width{0},height{0};
    int crop_width{0},crop_height{0},left{0},top{0};
    Mat4 augmentation=Mat4::Identity();
    std::vector<ResizeCoefficient> horizontal,vertical;
};
struct ImageWorkspace {std::vector<unsigned char> horizontal,rgb;};
PreprocessPlan MakePreprocessPlan(unsigned width,unsigned height,const ModelSpec&);
// Writes one planar RGB slot (3*output_height*output_width floats); validates the current image.
void Preprocess(const ImageView&,const PreprocessPlan&,ImageWorkspace&,float*,std::size_t);
// CPU reference-only entry; production image processing runs on CUDA.
std::vector<float> Preprocess(const ImageView&,Mat4& augmentation,const ModelSpec&);
std::vector<float> Geometry(const std::vector<Camera>&,const ModelSpec&);
struct PoolPlan {std::vector<int> order,starts,ranks;};
PoolPlan MakePoolPlan(const std::vector<float>&,const std::vector<float>& mask,const ModelSpec&);
std::vector<std::int64_t> Queries(const std::vector<float>&,const ModelSpec&);
void Queries(const std::vector<float>&,std::vector<std::int64_t>&,const ModelSpec&);
DetectionResult Decode(const std::map<std::string,std::vector<float>>&,const BEVFusionDetConfig&,const FrameHeader&,const ModelSpec&);
void SaveNpy(const std::filesystem::path&,const void*,const std::vector<std::int64_t>&,const std::string&);
} // namespace perception::bevfusion_det
