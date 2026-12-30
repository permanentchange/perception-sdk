#include "../examples/mock_fixture.hpp"
#include <array>
#include <iostream>
#include <limits>
#include <set>

#define CHECK(x) do { if (!(x)) { std::cerr << "line " << __LINE__ << ": " << #x << '\n'; return 1; } } while (false)
int main() {
    using namespace perception;
    YuvColorInfo color;
    CHECK(color.matrix==YuvMatrix::Unspecified && color.range==YuvRange::Unspecified);
    auto c=mock_fixture::fusion_config();
    std::unique_ptr<IBEVFusion> fusion;
    CHECK(CreateBEVFusion(c,fusion).ok());
    auto* old=fusion.get();
    auto bad=c; bad.model_config_path="real.yaml";
    CHECK(!CreateBEVFusion(bad,fusion).ok() && fusion.get()==old);
    bad=c; bad.occupancy_memory_type=MemoryType::CudaDevice;
    CHECK(CreateBEVFusion(bad,fusion).code==ErrorCode::UnsupportedFormat && fusion.get()==old);
    CHECK(LoadBEVFusionConfig("unused.yaml",c).code==ErrorCode::UnsupportedFormat && c.model_config_path=="mock://bevfusion");
    CHECK(fusion->object_classes().size()==2 && fusion->occupancy_classes().size()==4);
    CHECK(fusion->required_camera_ids().front()=="front");
    mock_fixture::Input input;
    auto frame=input.frame(0,0);
    BEVFusionResult r;
    CHECK(fusion->Infer(frame,r).ok());
    CHECK(r.detection.objects.size()==1 && r.detection.header.timestamp_ns==0);
    CHECK(r.occupancy.header.sequence_id==0 && r.occupancy.header.frame_id=="ego");
    CHECK(r.occupancy.size_x==2 && r.occupancy.size_y==3 && r.occupancy.size_z==4);
    CHECK(fusion->object_classes()[1].name=="pedestrian" && fusion->occupancy_classes()[2].name=="road");
    Buffer retained=r.occupancy.labels;
    auto view=retained.view();
    CHECK(view.size_bytes==24 && view.memory_type==MemoryType::Host);
    auto* p=static_cast<const std::uint8_t*>(view.data);
    const auto& occ=r.occupancy;
    auto index=[&](std::size_t x, std::size_t y, std::size_t z) { return (x*occ.size_y+y)*occ.size_z+z; };
    CHECK(index(0,1,2)==6 && index(1,0,3)==15 && index(1,2,0)==20);
    for (std::size_t x=0;x<occ.size_x;++x)
        for (std::size_t y=0;y<occ.size_y;++y)
            for (std::size_t z=0;z<occ.size_z;++z) {
                const auto expected=(x==0 && y==1 && z==2)?kOccupancyFree:
                    (x==1 && y==0 && z==3)?1:(x==1 && y==2 && z==0)?2:kOccupancyUnknown;
                CHECK(p[index(x,y,z)]==expected);
            }
    CHECK(occ.origin.x+1.5f*occ.voxel_size.x==-1.25f);
    CHECK(occ.origin.y+0.5f*occ.voxel_size.y==-2.5f);
    CHECK(occ.origin.z+3.5f*occ.voxel_size.z==-0.125f);
    auto wrong=frame; wrong.images[0].camera_id="front";
    CHECK(!fusion->Infer(wrong,r).ok() && r.occupancy.labels.view().data==p);
    wrong=frame; wrong.point_cloud.point_count=std::numeric_limits<std::size_t>::max();
    CHECK(!fusion->Infer(wrong,r).ok() && r.detection.objects.size()==1);
    wrong=frame; wrong.point_cloud.fields.push_back({"Intensity",ScalarType::Float32,0});
    CHECK(fusion->Infer(wrong,r).code==ErrorCode::InvalidArgument);
    wrong=frame; wrong.point_cloud.fields[1].offset_bytes=2;
    CHECK(fusion->Infer(wrong,r).code==ErrorCode::InvalidArgument);
    wrong=frame; wrong.point_cloud.fields.push_back({"ring",ScalarType::UInt16,11});
    CHECK(fusion->Infer(wrong,r).code==ErrorCode::InvalidArgument);
    wrong=frame; wrong.point_cloud.fields[2].name="x";
    CHECK(fusion->Infer(wrong,r).code==ErrorCode::InvalidArgument);
    wrong=frame; wrong.point_cloud.fields[2].scalar_type=ScalarType::UInt32;
    CHECK(fusion->Infer(wrong,r).code==ErrorCode::UnsupportedFormat);
    wrong=frame; wrong.point_cloud.fields.pop_back();
    CHECK(fusion->Infer(wrong,r).code==ErrorCode::InvalidArgument);
    // Padded, reordered records with an extra scalar field are legal.
    std::array<float,5> padded{{0,0,5,0,0}};
    auto padded_frame=frame;
    padded_frame.point_cloud.buffer={padded.data(),sizeof(padded)};
    padded_frame.point_cloud.point_stride=sizeof(padded);
    padded_frame.point_cloud.fields={{"z",ScalarType::Float32,0},{"x",ScalarType::Float32,8},
        {"y",ScalarType::Float32,4},{"intensity_1",ScalarType::Float32,12}};
    CHECK(fusion->Infer(padded_frame,r).ok());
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
    CHECK(tracks.history.size()==1 && tracks.history[0].header.timestamp_ns==0 &&
          tracks.history[0].objects.front().track_id==id);
    CHECK(tracker->Update(r.detection,f2.context,tracks).code==ErrorCode::InvalidArgument);
    CHECK(tracks.header.timestamp_ns==100 && tracks.objects.front().track_id==id && tracks.history.size()==1);
    auto f3=input.frame(200,2);
    CHECK(fusion->Infer(f3,r).ok());
    auto no_pose=f3.context; no_pose.ego_pose.reset();
    CHECK(tracker->Update(r.detection,no_pose,tracks).code==ErrorCode::InvalidArgument);
    auto wrong_ref=f3.context; wrong_ref.ego_pose->reference_frame_id="other";
    CHECK(tracker->Update(r.detection,wrong_ref,tracks).code==ErrorCode::InvalidArgument);
    auto wrong_header=f3.context; ++wrong_header.header.sequence_id;
    CHECK(tracker->Update(r.detection,wrong_header,tracks).code==ErrorCode::InvalidArgument);
    auto wrong_detection=r.detection;
    auto extra=wrong_detection.objects.front(); extra.box.center.x=10;
    wrong_detection.objects.push_back(extra);
    extra.class_id=999; wrong_detection.objects.push_back(extra);
    CHECK(tracker->Update(wrong_detection,f3.context,tracks).code==ErrorCode::InvalidArgument);
    CHECK(tracks.header.timestamp_ns==100 && tracks.objects.size()==1 && tracks.objects.front().track_id==id);
    wrong_detection.objects.pop_back();
    CHECK(tracker->Update(wrong_detection,f3.context,tracks).ok());
    CHECK(tracks.objects.size()==2 && tracks.objects[0].track_id==id && tracks.objects[1].track_id==id+1);
    auto f4=input.frame(300,3,true); CHECK(fusion->Infer(f4,r).ok() && r.detection.objects.empty());
    CHECK(tracker->Update(r.detection,f4.context,tracks).ok() && tracks.objects.empty());
    auto f5=input.frame(400,4); CHECK(fusion->Infer(f5,r).ok());
    CHECK(tracker->Update(r.detection,f5.context,tracks).ok() && tracks.objects.front().track_id==id+2);
    CHECK(tracks.history.size()==4 && tracks.history.back().objects.empty());
    CHECK(tracker->Reset().ok());
    // Reset starts a new time/reference/ID scope; it does not reload metadata.
    auto new_context=f5.context;
    new_context.ego_pose->reference_frame_id="new_odom";
    CHECK(tracker->Update(r.detection,new_context,tracks).ok() && tracks.objects.front().track_id==id && tracks.history.empty());
    CHECK(tracker->object_classes().size()==2);

    // Non-contiguous IDs, a known unsupported class and invalid class tables.
    auto mapped=mock_fixture::tracker_config({{41,"car"},{-7,"pedestrian"},{99,"cone"}});
    std::unique_ptr<ITracker> other;
    CHECK(CreateGRAETracker(mapped,other).ok());
    const std::set<std::int32_t> supported(other->supported_class_ids().begin(),other->supported_class_ids().end());
    CHECK(supported.size()==2 && supported.count(41) && supported.count(-7) && !supported.count(99));
    auto* original_tracker=other.get();
    auto explicit_mapping=mapped;
    explicit_mapping.class_mapping.emplace();
    CHECK(CreateGRAETracker(explicit_mapping,other).code==ErrorCode::UnsupportedFormat && other.get()==original_tracker);
    auto tuned=mapped;tuned.history.duration_sec=-1;
    CHECK(CreateGRAETracker(tuned,other).code==ErrorCode::InvalidConfig && other.get()==original_tracker);
    tuned=mapped;tuned.association.distance_scale_m=2;
    CHECK(CreateGRAETracker(tuned,other).code==ErrorCode::NotSupported && other.get()==original_tracker);
    tuned=mapped;tuned.lifecycle.max_missed_frames=3;
    CHECK(CreateGRAETracker(tuned,other).code==ErrorCode::NotSupported && other.get()==original_tracker);
    auto bad_table=mapped; bad_table.object_classes.push_back({41,"truck"});
    CHECK(CreateGRAETracker(bad_table,other).code==ErrorCode::InvalidConfig && other.get()==original_tracker);
    bad_table=mapped; bad_table.object_classes.push_back({100,"car"});
    CHECK(CreateGRAETracker(bad_table,other).code==ErrorCode::InvalidConfig && other.get()==original_tracker);
    bad_table=mapped; bad_table.object_classes={{99,"cone"}};
    CHECK(CreateGRAETracker(bad_table,other).code==ErrorCode::InvalidConfig && other.get()==original_tracker);
    DetectionResult mapped_dets=r.detection;
    mapped_dets.objects.front().class_id=41;
    auto unsupported_det=mapped_dets.objects.front(); unsupported_det.class_id=99;
    mapped_dets.objects.push_back(unsupported_det);
    TrackingResult mapped_tracks;
    CHECK(other->Update(mapped_dets,f5.context,mapped_tracks).ok());
    CHECK(mapped_tracks.objects.size()==1 && mapped_tracks.objects.front().class_id==41);
    fusion.reset(); tracker.reset(); r={};
    CHECK(retained.view().data==p && p[6]==kOccupancyFree && p[15]==1 && p[20]==2);
    Buffer moved=std::move(retained); CHECK(!retained.view().data && moved.view().size_bytes==24);
    std::cout<<"mock contract passed (CPU synthetic data only)\n";
    return 0;
}
