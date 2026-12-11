#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace perception::bevfusion_det {
// Model-owned immutable parameters. No implicit legacy model defaults.
struct ModelSpec {
    std::array<float,6> point_range{},post_range{};
    std::array<float,3> voxel{},mean{},stddev{},dbound{};
    std::array<std::array<double,3>,3> pool_bounds{};
    std::array<float,3> pool_origin{},pool_step{};
    std::array<int,3> grid{},sparse_shape{},pool_grid{};
    std::array<int,2> image{},feature{},bev{},max_voxels{};
    std::array<int,5> sparse_dense{};
    std::array<float,2> pc_range{};
    int views{},camera_channels{},classes{},queries{},hidden{},lidar_channels{},max_points{},stride{},nms_kernel{};
    double crop_keep{};float score_threshold{};
    std::vector<float> frustum_x,frustum_y,frustum_depth;
    std::vector<std::string> class_names,slots;
    int Depth() const {return static_cast<int>(frustum_depth.size());}
    std::int64_t ImagePixels() const {return std::int64_t(image[0])*image[1];}
    std::int64_t FeaturePixels() const {return std::int64_t(feature[0])*feature[1];}
    std::int64_t BevPixels() const {return std::int64_t(bev[0])*bev[1];}
    std::int64_t PoolPixels() const {return std::int64_t(pool_grid[0])*pool_grid[1];}
};
void ValidateSpec(ModelSpec&);
struct TensorSpec {std::string dtype;std::vector<std::int64_t> shape;};
using Ports=std::map<std::string,TensorSpec>;
struct GraphSpec {Ports inputs,outputs;};
std::map<std::string,GraphSpec> ExpectedGraphs(const ModelSpec&);
} // namespace perception::bevfusion_det
