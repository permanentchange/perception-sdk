#include <perception/bevfusion.hpp>
#include <perception/grae_3dmot.hpp>
#include <perception/centerpoint_voxel.hpp>
#include <iostream>
#define CHECK(x) do {if(!(x)){std::cerr<<__LINE__<<": "<<#x<<'\n';return 1;}}while(false)
int main() {
    using namespace perception;
    std::unique_ptr<IBEVFusion> f;std::unique_ptr<ITracker> t;
    BEVFusionConfig fc;fc.model_config_path="keep";
    GRAETrackerConfig tc;tc.model.spatial_engine_path="keep";
    CHECK(CreateBEVFusion(fc,f).code==ErrorCode::NotSupported && !f);
#ifdef PERCEPTION_TEST_GRAE_RUNTIME
    CHECK(CreateGRAETracker(tc,t).code==ErrorCode::InvalidConfig && !t);
#else
    CHECK(CreateGRAETracker(tc,t).code==ErrorCode::NotSupported && !t);
#endif
    CHECK(LoadBEVFusionConfig("anything",fc).code==ErrorCode::NotSupported && fc.model_config_path=="keep");
#ifdef PERCEPTION_TEST_GRAE_RUNTIME
    CHECK(LoadGRAETrackerConfig("anything",tc).code==ErrorCode::InvalidConfig && tc.model.spatial_engine_path=="keep");
#else
    CHECK(LoadGRAETrackerConfig("anything",tc).code==ErrorCode::NotSupported && tc.model.spatial_engine_path=="keep");
#endif
#ifdef PERCEPTION_TEST_NO_CENTERPOINT
    std::unique_ptr<ILidarDetector> d;CenterPointVoxelConfig dc;dc.model.sparse_onnx="keep";
    CHECK(CreateCenterPointVoxel(dc,d).code==ErrorCode::NotSupported && !d);
    CHECK(LoadCenterPointVoxelConfig("anything",dc).code==ErrorCode::NotSupported && dc.model.sparse_onnx=="keep");
#endif
    std::cout<<"production factory isolation passed; no synthetic fallback\n";
}
