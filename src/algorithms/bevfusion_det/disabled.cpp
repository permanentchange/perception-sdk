#include <perception/bevfusion_det.hpp>
namespace perception {
Status LoadBEVFusionDetConfig(const std::string&, BEVFusionDetConfig&) {
    return {ErrorCode::NotSupported,"BEVFusionDet real backend was not built"};
}
Status LoadBEVFusionDetConfig(const std::string& path,BEVFusionDetConfig& output,const std::string&) {return LoadBEVFusionDetConfig(path,output);}
Status CreateBEVFusionDet(const BEVFusionDetConfig&, std::unique_ptr<IBEVFusionDet>&) {
    return {ErrorCode::NotSupported,"BEVFusionDet real backend was not built"};
}
}
