// [SDK API] Independent public detector and tracker; no private backend headers.
// [EXAMPLE ONLY] PCD/sequence readers and JSONL writer are application helpers.
// [APP INTEGRATION] Supply real timestamps, sequence boundaries and EgoPose.
#include <perception/centerpoint_voxel.hpp>
#include <perception/grae_3dmot.hpp>
#include "../centerpoint_voxel/pcd_reader.hpp"
#include "../detection_tracking_support/support.hpp"
#include <iostream>

int main(int argc,char** argv) {
    if (argc<5) {
        std::cerr<<"Usage: centerpoint_grae_demo detector.yaml grae.yaml sequences.yaml output.jsonl --assume-ego [--static-ego] [--score-threshold value]\n";return 2;
    }
    using namespace perception;using namespace tracking_example;
    std::unique_ptr<Jsonl> output;std::string sequence_id,frame_id,operation="configuration";
    try {
        const auto options=ParseOptions(argc,argv,true);
        CenterPointVoxelConfig config;Require(LoadCenterPointVoxelConfig(argv[1],config),"Load detector config");
        if (options.score_threshold) config.score_threshold=options.score_threshold;
        GRAETrackerConfig tracker_config;Require(LoadGRAETrackerConfig(argv[2],tracker_config),"Load tracker config");
        if (config.ego_frame_id!=tracker_config.ego_frame_id) throw std::runtime_error("Detector and tracker Ego frame configuration differs");
        const auto sequences=LoadSequences(argv[3],config.ego_frame_id,true,options.static_ego);
        output=std::make_unique<Jsonl>(argv[4]);
        std::unique_ptr<ILidarDetector> detector;
        operation="CreateCenterPointVoxel";Require(CreateCenterPointVoxel(config,detector),operation.c_str());
        tracker_config.object_classes=detector->object_classes(); // business IDs/names from this actual model
        std::unique_ptr<ITracker> tracker;
        operation="CreateGRAETracker";Require(CreateGRAETracker(tracker_config,tracker),operation.c_str());
        output->Metadata("CenterPointVoxel",detector->object_classes(),tracker->supported_class_ids(),options,
                         config.score_threshold.value_or(0),argv[1],argv[2]);
        for (const auto& sequence:sequences) {
            sequence_id=sequence.id;frame_id.clear();
            operation="Reset";Require(tracker->Reset(),operation.c_str()); // separate sequence, engines retained
            for (const auto& frame:sequence.frames) {
                frame_id=frame.id;operation="ReadPcd";
                std::ifstream input(frame.pcd,std::ios::binary);
                if (!input) throw std::runtime_error("Cannot open PCD: "+frame.pcd.string());
                const auto points=example::ReadPcd(input);
                PointCloudView cloud;
                cloud.header=frame.context.header;cloud.buffer={points.data(),points.size()*sizeof(float)};
                cloud.point_count=points.size()/5;cloud.point_stride=5*sizeof(float);
                cloud.fields={{"x",ScalarType::Float32,0},{"y",ScalarType::Float32,4},{"z",ScalarType::Float32,8},
                              {"intensity",ScalarType::Float32,12},{"has_intensity",ScalarType::Float32,16}};
                DetectionResult detections;TrackingResult tracks;
                operation="Infer";Require(detector->Infer(cloud,detections),operation.c_str());
                CheckHeader(detections.header,frame.context.header);
                // Exactly one Update for each real frame. No warmup/repeat tracking.
                operation="Update";Require(tracker->Update(detections,frame.context,tracks),operation.c_str());
                operation="WriteResult";output->Result(sequence,frame,detections,tracks,options.static_ego);
            }
        }
        return 0;
    } catch (const std::exception& error) {
        if (output) output->Error(sequence_id,frame_id,operation,error.what());
        std::cerr<<"FAIL "<<operation<<" sequence="<<sequence_id<<" frame="<<frame_id<<": "<<error.what()<<'\n';
        return 1; // Do not consume stale detections or continue a failed GPU instance.
    }
}
