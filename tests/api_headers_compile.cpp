#include <perception/bevfusion.hpp>
#include <perception/grae_3dmot.hpp>
#include <perception/centerpoint_voxel.hpp>
#include <type_traits>
using namespace perception;
static_assert(std::is_copy_constructible_v<Buffer>);
static_assert(std::has_virtual_destructor_v<IBEVFusion>);
static_assert(std::has_virtual_destructor_v<ITracker>);
static_assert(std::has_virtual_destructor_v<ILidarDetector>);
static_assert(kOccupancyFree==0 && kOccupancyUnknown==255);
// Compile-only consumer. Explicit factories; no registry or backend types.
Status Consume(ILidarDetector& detector,ITracker& tracker,const FrameBundle& frame) {
    DetectionResult detections;
    auto s=detector.Infer(frame.point_cloud,detections);
    if(!s.ok())return s;
    TrackingResult tracks;
    return tracker.Update(detections,frame.context,tracks);
}
