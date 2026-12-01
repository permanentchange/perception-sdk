#include <perception/bevfusion.hpp>
#include <perception/grae_3dmot.hpp>

#include <memory>
#include <type_traits>

using namespace perception;

static_assert(std::is_copy_constructible_v<Buffer>);
static_assert(std::has_virtual_destructor_v<IBEVFusion>);
static_assert(std::has_virtual_destructor_v<ITracker>);
static_assert(kOccupancyFree == 0 && kOccupancyUnknown == 255);

// Compile-only consumer example. Factories will be defined at M3/M4.
Status Consume(const BEVFusionConfig& fusion_config,
               GRAETrackerConfig tracker_config,
               const FrameBundle& frame) {
    std::unique_ptr<IBEVFusion> fusion;
    auto status = CreateBEVFusion(fusion_config, fusion);
    if (!status.ok()) return status;

    tracker_config.object_classes = fusion->object_classes();
    std::unique_ptr<ITracker> tracker;
    status = CreateGRAETracker(tracker_config, tracker);
    if (!status.ok()) return status;

    BEVFusionResult result;
    status = fusion->Infer(frame, result);
    if (!status.ok()) return status;

    const BufferView labels = result.occupancy.labels.view();
    (void)labels;
    TrackingResult tracks;
    return tracker->Update(result.detection, frame.context, tracks);
}
