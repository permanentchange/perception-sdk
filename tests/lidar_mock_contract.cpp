#include <perception/centerpoint_voxel.hpp>
#include <perception/grae_3dmot.hpp>
#include "../examples/mock_fixture.hpp"
#include <iostream>
#define CHECK(x) do {if(!(x)){std::cerr<<__LINE__<<": "<<#x<<'\n';return 1;}}while(false)
int main() {
    using namespace perception;
    CenterPointVoxelConfig c;c.model_config_path="mock://centerpoint_voxel";
    std::unique_ptr<ILidarDetector> detector;
    CHECK(CreateCenterPointVoxel(c,detector).ok());
    CHECK(detector->object_classes().size()==2);
    auto* before=detector.get();auto bad=c;bad.model_config_path="actual.yaml";
    CHECK(!CreateCenterPointVoxel(bad,detector).ok() && detector.get()==before);
    CHECK(LoadCenterPointVoxelConfig("unused",c).code==ErrorCode::NotSupported);
    mock_fixture::Input storage;auto f=storage.frame(0,1);
    DetectionResult result;CHECK(detector->Infer(f.point_cloud,result).ok());
    CHECK(result.header.sequence_id==1 && result.objects.size()==1);
    auto broken=f.point_cloud;broken.header.frame_id="wrong";
    CHECK(!detector->Infer(broken,result).ok() && result.objects.size()==1);
    broken=f.point_cloud;broken.buffer.memory_type=MemoryType::CudaDevice;broken.buffer.device_id=0;
    CHECK(!detector->Infer(broken,result).ok());
    std::unique_ptr<ITracker> tracker;
    CHECK(CreateGRAETracker(mock_fixture::tracker_config(detector->object_classes()),tracker).ok());
    TrackingResult tracks;CHECK(tracker->Update(result,f.context,tracks).ok() && tracks.objects.size()==1);
    f=storage.frame(1,2,true);CHECK(detector->Infer(f.point_cloud,result).ok() && result.objects.empty());
    CHECK(tracker->Update(result,f.context,tracks).ok() && tracks.objects.empty());
    CHECK(detector->Infer(storage.frame(2,3).point_cloud,result).ok());detector.reset();
    CHECK(result.objects.size()==1); // result does not borrow the detector's storage
    std::cout<<"independent LiDAR mock contract passed\n";
}
