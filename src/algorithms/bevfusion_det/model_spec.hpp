#pragma once
#include <perception/bevfusion_det.hpp>

namespace perception::bevfusion_det {
// Derived geometry is private; authored contract values are public.
struct ModelSpec : BEVFusionDetModelSpec {
    std::array<float,3> pool_origin{},pool_step{};
    std::array<int,3> pool_grid{};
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
