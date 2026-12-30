#include <perception/grae_kf.hpp>
namespace perception {
Status LoadGRAEKFTrackerConfig(const std::string&,GRAEKFTrackerConfig&) {
    return {ErrorCode::NotSupported,"GRAEKFTracker backend is disabled"};
}
Status CreateGRAEKFTracker(const GRAEKFTrackerConfig&,std::unique_ptr<IGRAEKFTracker>&) {
    return {ErrorCode::NotSupported,"GRAEKFTracker backend is disabled"};
}
} // namespace perception
