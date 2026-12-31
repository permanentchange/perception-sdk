#include <perception/grae_kf.hpp>
namespace perception {
Status LoadGRAEKFTrackerConfig(const std::string&,GRAEKFTrackerConfig&) {
    return {ErrorCode::NotSupported,"GRAEKFTracker backend is disabled"};
}
Status LoadGRAEKFTrackerConfig(const std::string& path,GRAEKFTrackerConfig& output,const std::string&) {return LoadGRAEKFTrackerConfig(path,output);}
Status CreateGRAEKFTracker(const GRAEKFTrackerConfig&,std::unique_ptr<IGRAEKFTracker>&) {
    return {ErrorCode::NotSupported,"GRAEKFTracker backend is disabled"};
}
} // namespace perception
