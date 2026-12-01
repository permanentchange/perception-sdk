#include "../examples/mock_fixture.hpp"
#include <iostream>
#include <limits>

#define CHECK(x) do { if (!(x)) { std::cerr << "line " << __LINE__ << ": " << #x << '\n'; return 1; } } while (false)
int main() {
    using namespace perception;
    auto c=mock_fixture::fusion_config();
    std::unique_ptr<IBEVFusion> fusion;
    CHECK(CreateBEVFusion(c,fusion).ok());
    auto* old=fusion.get();
    auto bad=c; bad.model_config_path="real.yaml";
    CHECK(!CreateBEVFusion(bad,fusion).ok() && fusion.get()==old);
    bad=c; bad.occupancy_memory_type=MemoryType::CudaDevice;
    CHECK(CreateBEVFusion(bad,fusion).code==ErrorCode::UnsupportedFormat && fusion.get()==old);
    CHECK(LoadBEVFusionConfig("unused.yaml",c).code==ErrorCode::UnsupportedFormat && c.model_config_path=="mock://bevfusion");
    CHECK(fusion->object_classes().size()==2 && fusion->occupancy_classes().size()==3);
    CHECK(fusion->required_camera_ids().front()=="front");
    mock_fixture::Input input;
    auto frame=input.frame(0,0);
    BEVFusionResult r;
    CHECK(fusion->Infer(frame,r).ok());
    CHECK(r.detection.objects.size()==1 && r.detection.header.timestamp_ns==0);
    CHECK(r.occupancy.header.sequence_id==0 && r.occupancy.header.frame_id=="ego");
    CHECK(r.occupancy.size_x==2 && r.occupancy.size_y==2 && r.occupancy.size_z==2);
    Buffer retained=r.occupancy.labels;
    auto view=retained.view();
    CHECK(view.size_bytes==8 && view.memory_type==MemoryType::Host);
    auto* p=static_cast<const std::uint8_t*>(view.data);
    CHECK(p[(1*2+1)*2+0]==1 && p[0]==kOccupancyUnknown && p[2]==kOccupancyFree);
    auto wrong=frame; wrong.images[0].camera_id="front";
    CHECK(!fusion->Infer(wrong,r).ok() && r.occupancy.labels.view().data==p);
    wrong=frame; wrong.point_cloud.point_count=std::numeric_limits<std::size_t>::max();
    CHECK(!fusion->Infer(wrong,r).ok() && r.detection.objects.size()==1);
    wrong=frame; wrong.point_cloud.buffer.memory_type=MemoryType::CudaDevice;
    CHECK(fusion->Infer(wrong,r).code==ErrorCode::UnsupportedFormat);
    wrong=frame; wrong.images[0].planes[0].buffer.size_bytes=11;
    CHECK(!fusion->Infer(wrong,r).ok());
    wrong=frame; wrong.images[0].timestamp_ns=1;
    CHECK(!fusion->Infer(wrong,r).ok());
    wrong.context.camera_alignments.push_back({"rear",{}});
    CHECK(fusion->Infer(wrong,r).ok());
    std::unique_ptr<ITracker> tracker;
    auto tc=mock_fixture::tracker_config(fusion->object_classes());
    CHECK(CreateGRAETracker(tc,tracker).ok());
    CHECK(LoadGRAETrackerConfig("unused.yaml",tc).code==ErrorCode::UnsupportedFormat && tc.object_classes.size()==2);
    TrackingResult tracks;
    CHECK(tracker->Update(r.detection,frame.context,tracks).ok() && tracks.objects.size()==1);
    const auto id=tracks.objects.front().track_id;
    auto f2=input.frame(100,1);
    CHECK(fusion->Infer(f2,r).ok() && tracker->Update(r.detection,f2.context,tracks).ok());
    CHECK(tracks.objects.front().track_id==id);
    CHECK(!tracker->Update(r.detection,f2.context,tracks).ok() && tracks.objects.front().track_id==id);
    auto f3=input.frame(200,2,true);
    CHECK(fusion->Infer(f3,r).ok() && r.detection.objects.empty());
    CHECK(tracker->Update(r.detection,f3.context,tracks).code==ErrorCode::InvalidState);
    CHECK(tracker->Reset().ok() && tracker->Update(r.detection,f3.context,tracks).ok() && tracks.objects.empty());
    auto f4=input.frame(300,3);
    CHECK(fusion->Infer(f4,r).ok());
    auto no_pose=f4.context; no_pose.ego_pose.reset();
    CHECK(!tracker->Update(r.detection,no_pose,tracks).ok() && tracks.objects.empty());
    CHECK(tracker->Reset().ok() && tracker->Update(r.detection,f4.context,tracks).ok());
    const auto new_id=tracks.objects.front().track_id;
    auto f5=input.frame(400,4,true); CHECK(fusion->Infer(f5,r).ok());
    CHECK(tracker->Update(r.detection,f5.context,tracks).ok() && tracks.objects.empty());
    auto f6=input.frame(500,5); CHECK(fusion->Infer(f6,r).ok());
    CHECK(tracker->Update(r.detection,f6.context,tracks).ok() && tracks.objects.front().track_id!=new_id);
    fusion.reset(); tracker.reset(); r={};
    CHECK(retained.view().data==p && p[6]==1);
    Buffer moved=std::move(retained); CHECK(!retained.view().data && moved.view().size_bytes==8);
    std::cout<<"mock contract passed (CPU synthetic data only)\n";
    return 0;
}
