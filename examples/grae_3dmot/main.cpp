// [SDK API] This example uses only installed public headers and the shared SDK.
#include <perception/grae_3dmot.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
// [EXAMPLE ONLY] Replace these constructed frames with synchronized application
// detections and measured EgoPose. The tracker itself runs real TensorRT.
void Require(const perception::Status& status) {
    if (!status.ok()) throw std::runtime_error(status.message);
}
} // namespace

int main(int argc,char** argv) {
    if (argc!=2) {std::cerr<<"Usage: grae_3dmot_demo deployment.yaml\n";return 2;}
    try {
        perception::GRAETrackerConfig config;
        Require(perception::LoadGRAETrackerConfig(argv[1],config));
        std::unique_ptr<perception::ITracker> tracker;
        Require(perception::CreateGRAETracker(config,tracker));
        if (tracker->supported_class_ids().empty()) throw std::runtime_error("No supported configured class for the example");
        const auto class_id=tracker->supported_class_ids().front();
        for (int i=0;i<3;++i) {
            perception::FrameContext context;
            context.header={1700000000000000000LL+i*500000000LL,static_cast<std::uint64_t>(i),config.ego_frame_id};
            const double yaw=i*.1,translation=i*.2;
            context.ego_pose=perception::EgoPose{context.header.timestamp_ns,"example_reference",
                {{translation,0,0},{std::cos(yaw/2),0,0,std::sin(yaw/2)}}};
            // Target moves in the fixed reference while the Ego also moves.
            const double reference_x=5+i*.1,reference_y=2;
            const float x=static_cast<float>(std::cos(yaw)*(reference_x-translation)+std::sin(yaw)*reference_y);
            const float y=static_cast<float>(-std::sin(yaw)*(reference_x-translation)+std::cos(yaw)*reference_y);
            perception::Detection detection{{{x,y,1},4,2,1.5f,static_cast<float>(-yaw)},class_id,.9f,std::nullopt};
            perception::DetectionResult detections{context.header,{detection}};
            perception::TrackingResult result;
            Require(tracker->Update(detections,context,result));
            // [APP INTEGRATION] Consume results only after successful Update.
            for (const auto& object:result.objects)
                std::cout<<"frame="<<i<<" ego="<<result.header.frame_id<<" id="<<object.track_id
                         <<" class="<<object.class_id<<" score="<<object.score
                         <<" center="<<object.box.center.x<<','<<object.box.center.y<<','<<object.box.center.z<<'\n';
        }
        Require(tracker->Reset());
        std::cout<<"Reset OK\n";
        return 0;
    } catch (const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
