#include <perception/bevfusion_det.hpp>
namespace perception {
Status LoadBEVFusionDetConfig(const std::string&, BEVFusionDetConfig&) {
    return {ErrorCode::NotSupported,"BEVFusionDet real backend was not built"};
}
Status CreateBEVFusionDet(const BEVFusionDetConfig&, std::unique_ptr<IBEVFusionDet>&) {
    return {ErrorCode::NotSupported,"BEVFusionDet real backend was not built"};
}
}
