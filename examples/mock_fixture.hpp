#pragma once
// [EXAMPLE ONLY] Synthetic input/config and mock:// URLs used for mock tests.
// NOT part of installed SDK, and NOT genuine BEVFusionDet assets.
#include <perception/bevfusion.hpp>
#include <perception/grae_3dmot.hpp>
#include <array>

namespace mock_fixture {
using namespace perception;
inline BEVFusionConfig fusion_config() {
    BEVFusionConfig c;
    c.model_config_path = "mock://bevfusion";
    for (const auto* id : {"front", "rear"}) {
        CameraCalibration camera;
        camera.camera_id=id; camera.image_width=2; camera.image_height=2;
        camera.fx=1; camera.fy=1; camera.cx=0.5; camera.cy=0.5;
        c.cameras.push_back(camera);
    }
    return c;
}
inline GRAETrackerConfig tracker_config(const ClassTable& classes) {
    GRAETrackerConfig c; c.model.spatial_engine_path="mock://grae_3dmot"; c.model.temporal_engine_path="mock://grae_3dmot"; c.object_classes=classes; return c;
}
struct Input {
    std::array<float,3> point{{5,0,0}};
    std::array<std::uint8_t,12> pixels{};
    FrameBundle frame(std::int64_t t, std::uint64_t sequence, bool empty=false) const {
        FrameBundle f;
        f.context.header={t,sequence,"ego"};
        f.context.ego_pose=EgoPose{t,"odom",{}};
        f.point_cloud={{point.data(),empty?0:sizeof(point)},empty?0u:1u,sizeof(point),
            {{"x",ScalarType::Float32,0},{"y",ScalarType::Float32,4},{"z",ScalarType::Float32,8}},f.context.header};
        for (const auto* id : {"rear", "front"}) {
            ImageView image; image.camera_id=id; image.timestamp_ns=t; image.width=2; image.height=2;
            image.planes={{{pixels.data(),pixels.size()},6}}; f.images.push_back(image);
        }
        return f;
    }
};
} // namespace mock_fixture
