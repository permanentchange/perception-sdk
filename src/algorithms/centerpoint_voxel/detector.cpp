#include <perception/centerpoint_voxel.hpp>
#include "core.hpp"
#include "gpu.hpp"
#include "runtime.hpp"
#include "profiling.hpp"
#include <cmath>
#include <filesystem>
#include <new>

namespace perception {
namespace {
class CenterPointVoxelDetector final : public ILidarDetector {
public:
    CenterPointVoxelDetector(CenterPointVoxelConfig config,centerpoint::Model model)
        :config_(std::move(config)),model_(std::move(model)),runtime_(model_,config_.device_id) {}
    Status Infer(const PointCloudView& cloud,DetectionResult& result) override {
        profiling::InferenceScope profile("CenterPointVoxel");
        try {
            profiling::CpuStage cpu("input_validation");
            centerpoint::InputPlan plan;
            auto s=centerpoint::ValidateCloud(cloud,config_,model_,plan);if(!s.ok())return s;
            cpu.Stop();
            std::vector<centerpoint::Candidate> candidates;
            s=runtime_.Run(cloud,plan,candidates);if(!s.ok())return s;
            cpu.Next("nms_postprocess");
            s=centerpoint::Postprocess(model_,std::move(candidates),cloud.header,result);
            if(s.ok()) profile.Success();
            return s;
        } catch(const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"detection result allocation failed"};}
          catch(const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
          catch(...) {return {ErrorCode::InternalError,"unknown detector exception"};}
    }
    const ClassTable& object_classes() const noexcept override {return model_.public_classes;}
private:
    CenterPointVoxelConfig config_;
    centerpoint::Model model_;
    centerpoint::Runtime runtime_;
};
}
Status CreateCenterPointVoxel(const CenterPointVoxelConfig& config,std::unique_ptr<ILidarDetector>& instance) {
    try {
        if(config.device_id<0 || config.ego_frame_id.empty() || config.model_config_path.empty() ||
           (config.score_threshold && (!std::isfinite(*config.score_threshold) || *config.score_threshold<0 || *config.score_threshold>1)))
            return {ErrorCode::InvalidConfig,"invalid CenterPoint config"};
        centerpoint::Model model;
        auto s=centerpoint::LoadModel(config.model_config_path,model);if(!s.ok())return s;
        if(config.score_threshold)model.final_threshold=*config.score_threshold;
        if(!std::filesystem::is_regular_file(model.sparse_onnx) || !std::filesystem::is_regular_file(model.head_engine))
            return {ErrorCode::ModelLoadFailed,"sparse ONNX or TensorRT head engine missing"};
        auto next=std::make_unique<CenterPointVoxelDetector>(config,std::move(model));
        instance=std::move(next);return {};
    } catch(const centerpoint::CudaFailure& e) {return {e.code,e.what()};}
      catch(const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"CenterPoint initialization allocation failed"};}
      catch(const std::exception& e) {return {ErrorCode::ModelLoadFailed,e.what()};}
      catch(...) {return {ErrorCode::InternalError,"unknown CenterPoint initialization error"};}
}
} // namespace perception
