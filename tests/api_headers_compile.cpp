#include <perception/grae_kf.hpp>
#include <perception/centerpoint_grae_kf_tracker.hpp>
#include <perception/bevfusion_det_grae_kf_tracker.hpp>
#include <perception/centerpoint_grae_kf_cv_predictor.hpp>
#include <perception/bevfusion_det_grae_kf_cv_predictor.hpp>
#include <perception/cv_predictor.hpp>
#include <perception/centerpoint_grae_cv_predictor.hpp>
#include <perception/bevfusion_det_grae_cv_predictor.hpp>
#include <perception/bevfusion.hpp>
#include <perception/grae_3dmot.hpp>
#include <perception/centerpoint_voxel.hpp>
#include <perception/centerpoint_grae_tracker.hpp>
#include <perception/bevfusion_det_grae_tracker.hpp>
#include <type_traits>
using namespace perception;
static_assert(std::is_copy_constructible_v<Buffer>);
static_assert(std::has_virtual_destructor_v<IBEVFusion>);
static_assert(std::has_virtual_destructor_v<ITracker>);
static_assert(std::has_virtual_destructor_v<ILidarDetector>);
static_assert(std::has_virtual_destructor_v<ICenterPointGRAETracker>);
static_assert(std::has_virtual_destructor_v<IBEVFusionDetGRAETracker>);
static_assert(std::is_nothrow_move_assignable_v<DetectionTrackingResult>);
static_assert(kOccupancyFree==0 && kOccupancyUnknown==255);
// Compile-only consumer. Explicit factories; no registry or backend types.
Status Consume(ILidarDetector& detector,ITracker& tracker,const FrameBundle& frame) {
    DetectionResult detections;
    auto s=detector.Infer(frame.point_cloud,detections);
    if(!s.ok())return s;
    TrackingResult tracks;
    return tracker.Update(detections,frame.context,tracks);
}
Status Consume(ICenterPointGRAETracker& algorithm,const PointCloudView& cloud,const FrameContext& context) {
    DetectionTrackingResult result;
    return algorithm.Infer(cloud,context,result);
}
Status Consume(IBEVFusionDetGRAETracker& algorithm,const FrameBundle& frame) {
    DetectionTrackingResult result;
    return algorithm.Infer(frame,result);
}
