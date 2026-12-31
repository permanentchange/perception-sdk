#include <perception/bevfusion_det.hpp>
#include <perception/centerpoint_voxel.hpp>
#include <iostream>
#include <cmath>
#include <limits>
#include <algorithm>
#define CHECK(x) do{if(!(x)){std::cerr<<__LINE__<<": "<<#x<<'\n';return 1;}}while(false)
int main(int argc,char** argv){
    using namespace perception;
    BEVFusionDetConfig c;CHECK(c.score_threshold==0.3f);c.model.graphs["camera"].file="keep";
    CHECK(!LoadBEVFusionDetConfig("/missing/bevfusion_det/config",c).ok()&&c.model.graphs["camera"].file=="keep");
    std::unique_ptr<IBEVFusionDet> detector;
    if(argc==1){CHECK(CreateBEVFusionDet(c,detector).code==ErrorCode::NotSupported);return 0;}
    CHECK(LoadBEVFusionDetConfig(argv[1],c).ok());CHECK(CreateBEVFusionDet(c,detector).ok());
    CHECK(!detector->object_classes().empty()&&!detector->required_camera_ids().empty());
    std::unique_ptr<ILidarDetector> centerpoint;
    if(argc>2){CenterPointVoxelConfig cp;CHECK(LoadCenterPointVoxelConfig(argv[2],cp).ok());cp.device_id=c.device_id;CHECK(CreateCenterPointVoxel(cp,centerpoint).ok());}
    auto* previous=detector.get();auto bad=c;bad.model.graphs["camera"].file="/missing/model.yaml";CHECK(!CreateBEVFusionDet(bad,detector).ok()&&detector.get()==previous);
    bad=c;bad.disabled_camera_ids={"unknown"};CHECK(CreateBEVFusionDet(bad,detector).code==ErrorCode::InvalidConfig&&detector.get()==previous);
    bad=c;bad.score_threshold=-0.01f;CHECK(CreateBEVFusionDet(bad,detector).code==ErrorCode::InvalidConfig&&detector.get()==previous);
    bad=c;bad.score_threshold=1.01f;CHECK(CreateBEVFusionDet(bad,detector).code==ErrorCode::InvalidConfig&&detector.get()==previous);
    bad=c;bad.score_threshold=std::numeric_limits<float>::quiet_NaN();
    CHECK(CreateBEVFusionDet(bad,detector).code==ErrorCode::InvalidConfig&&detector.get()==previous);
    bad=c;bad.score_threshold=std::numeric_limits<float>::infinity();
    CHECK(CreateBEVFusionDet(bad,detector).code==ErrorCode::InvalidConfig&&detector.get()==previous);
    bad=c;bad.T_ego_from_point_cloud.rotation={.7071067811865476,.7071067811865476,0,0};CHECK(CreateBEVFusionDet(bad,detector).code==ErrorCode::InvalidConfig);
    if(!c.disabled_camera_ids.empty()) {
        bad=c;auto id=c.disabled_camera_ids.front();
        bad.cameras.erase(std::remove_if(bad.cameras.begin(),bad.cameras.end(),[&](const auto& v){return v.camera_id==id;}),bad.cameras.end());
        BEVFusionDetCameraConfig disabled;disabled.camera_id=id;disabled.source.intrinsic.fill(std::numeric_limits<double>::quiet_NaN());bad.cameras.push_back(disabled);
        CHECK(CreateBEVFusionDet(bad,detector).ok()); // Disabled calibration contents must never be used.
    }
    DetectionResult result;result.header.frame_id="sentinel";result.objects.resize(1);FrameBundle f;
    auto status=detector->Infer(f,result);CHECK(status.code==ErrorCode::InvalidArgument&&result.header.frame_id=="sentinel"&&result.objects.size()==1);
    status=detector->Infer(f,result);CHECK(status.code==ErrorCode::InvalidArgument); // Validation failure does not poison instance.
    std::cout<<"BEVFusionDet public API, factory/output atomicity and failure recovery passed\n";return 0;
}
