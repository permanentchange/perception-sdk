#include <perception/centerpoint_voxel.hpp>
#include "algorithms/centerpoint_voxel/core.hpp"
#include <cmath>

namespace perception {
namespace {
class MockLidarDetector final : public ILidarDetector {
public:
    explicit MockLidarDetector(CenterPointVoxelConfig c):config_(std::move(c)) {
        model_.features={{"x",{}},{"y",{}},{"z",{}}};model_.max_points=300000;
    }
    Status Infer(const PointCloudView& cloud,DetectionResult& out) override {
        try {
            if(cloud.buffer.memory_type==MemoryType::CudaDevice) return {ErrorCode::UnsupportedFormat,"CPU-only mock cannot consume device input"};
            centerpoint::InputPlan plan;const auto s=centerpoint::ValidateCloud(cloud,config_,model_,plan);if(!s.ok())return s;
            DetectionResult next;next.header=cloud.header;
            if(cloud.point_count && config_.score_threshold.value_or(0)<=0.75f)
                next.objects.push_back({{{5,0,0.8f},4,2,1.6f,0},1,0.75f,Vector2f{0,0}});
            out=std::move(next);return {};
        } catch(const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"mock allocation failed"};}
          catch(const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
    }
    const ClassTable& object_classes() const noexcept override {return classes_;}
private:
    CenterPointVoxelConfig config_;centerpoint::Model model_;
    ClassTable classes_{{1,"car"},{2,"pedestrian"}};
};
}
Status LoadCenterPointVoxelConfig(const std::string&,CenterPointVoxelConfig&) {
    return {ErrorCode::NotSupported,"construct typed config for TEST-ONLY Mock"};
}
Status LoadCenterPointVoxelConfig(const std::string& path,CenterPointVoxelConfig& output,const std::string&) {return LoadCenterPointVoxelConfig(path,output);}
Status CreateCenterPointVoxel(const CenterPointVoxelConfig& c,std::unique_ptr<ILidarDetector>& out) {
    try {
        if(c.model.sparse_onnx!="mock://centerpoint_voxel" || c.device_id<0 || c.ego_frame_id.empty() ||
           (c.score_threshold && (!std::isfinite(*c.score_threshold) || *c.score_threshold<0 || *c.score_threshold>1)))
            return {ErrorCode::InvalidConfig,"mock requires mock://centerpoint_voxel and valid config"};
        auto next=std::make_unique<MockLidarDetector>(c);out=std::move(next);return {};
    } catch(const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"mock creation failed"};}
      catch(const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
}
} // namespace perception
