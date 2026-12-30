// [SDK API] Independent detector and tracker through the shared public SDK.
// [EXAMPLE ONLY] Sequence IO, preloading, measurement and output are application code.
// [APP INTEGRATION] Supply actual Ego PCD, timestamps, poses and class mapping.
#include <perception/centerpoint_voxel.hpp>
#include <perception/grae_3dmot.hpp>
#include "../benchmark.hpp"
#include "../centerpoint_voxel/pcd_reader.hpp"
#include "../detection_tracking_support/support.hpp"
#include <iostream>

int main(int argc,char** argv) {
    if (argc<6) {
        std::cerr<<"Usage: centerpoint_grae_demo (--batch|--benchmark) detector.yaml grae.yaml sequences.yaml output.jsonl "
                   "--assume-ego [--static-ego] [--iterations N] [--profile] [--score-threshold VALUE]\n";return 2;
    }
    using namespace perception;using namespace tracking_example;using namespace perception::example;
    std::unique_ptr<Jsonl> output;std::string sequence_id,frame_id,operation="configuration";
    try {
        SelectMode(argc,argv);
        const auto options=ParseOptions(argc,argv,true);
        if (options.warmup) throw std::runtime_error("Sensor tracking requires --warmup 0");
        CenterPointVoxelConfig config;Require(LoadCenterPointVoxelConfig(argv[1],config),"Load detector config");
        if (options.score_threshold) config.score_threshold=options.score_threshold;
        GRAETrackerConfig tracker_config;Require(LoadGRAETrackerConfig(argv[2],tracker_config),"Load tracker config");
        if (config.ego_frame_id!=tracker_config.ego_frame_id) throw std::runtime_error("Detector/tracker Ego frame differs");
        auto sequences=LoadSequences(argv[3],config.ego_frame_id,true,options.static_ego);
        if (options.benchmark && sequences.size()!=1) throw std::runtime_error("Benchmark requires one continuous sequence");
        if (options.iterations) {
            if (sequences.size()!=1 || static_cast<std::size_t>(options.iterations)>sequences.front().frames.size())
                throw std::runtime_error("--iterations exceeds one continuous sequence");
            sequences.front().frames.resize(options.iterations);
        }
        auto read=[](const Frame& frame) {
            std::ifstream input(frame.pcd,std::ios::binary);
            if (!input) throw std::runtime_error("Cannot open PCD: "+frame.pcd.string());
            return ReadPcd(input);
        };
        std::vector<std::vector<float>> loaded;
        if (options.benchmark) for (const auto& frame:sequences.front().frames) loaded.push_back(read(frame));
        output=std::make_unique<Jsonl>(argv[4]);
        RunInfo info;info.algorithm="CenterPointGRAE";info.device=config.device_id;
        for (const auto& sequence:sequences) info.iterations+=sequence.frames.size();
        std::unique_ptr<ILidarDetector> detector;auto start=BenchmarkClock::now();
        operation="CreateCenterPointVoxel";Require(CreateCenterPointVoxel(config,detector),operation.c_str());
        info.detector_initialization_ms=Elapsed(start);
        tracker_config.object_classes=detector->object_classes();
        std::unique_ptr<ITracker> tracker;start=BenchmarkClock::now();
        operation="CreateGRAETracker";Require(CreateGRAETracker(tracker_config,tracker),operation.c_str());
        info.tracker_initialization_ms=Elapsed(start);
        output->Metadata("CenterPointVoxel",detector->object_classes(),tracker->supported_class_ids(),options,
                         config.score_threshold.value_or(0),argv[1],argv[2],&info);
        ProfileScope profiling(options.profile);
        struct Row {std::size_t sequence,frame;DetectionResult detections;TrackingResult tracks;Measurement measurement;};
        std::vector<Row> rows;if (options.benchmark) rows.reserve(info.iterations);
        std::size_t iteration=0;
        for (std::size_t s=0;s<sequences.size();++s) {
            const auto& sequence=sequences[s];sequence_id=sequence.id;
            if (s) {operation="Reset";Require(tracker->Reset(),operation.c_str());}
            for (std::size_t i=0;i<sequence.frames.size();++i) {
                const auto& frame=sequence.frames[i];frame_id=frame.id;operation="ReadPcd";
                const auto storage=options.benchmark?std::vector<float>{}:read(frame);
                const auto& points=options.benchmark?loaded[i]:storage;
                PointCloudView cloud;cloud.header=frame.context.header;
                cloud.buffer={points.data(),points.size()*sizeof(float)};
                cloud.point_count=points.size()/5;cloud.point_stride=5*sizeof(float);
                cloud.fields={{"x",ScalarType::Float32,0},{"y",ScalarType::Float32,4},{"z",ScalarType::Float32,8},
                              {"intensity",ScalarType::Float32,12},{"has_intensity",ScalarType::Float32,16}};
                Row row;row.sequence=s;row.frame=i;operation="Infer/Update";
                row.measurement=MeasureCalls(*tracker,frame.context,row.detections,row.tracks,options.profile,
                                            [&](DetectionResult& result){return detector->Infer(cloud,result);});
                row.measurement.iteration=iteration++;row.measurement.input_points=cloud.point_count;
                if (options.benchmark) rows.push_back(std::move(row));
                else {operation="WriteResult";output->Result(sequence,frame,row.detections,row.tracks,options.static_ego,&row.measurement);}
            }
        }
        for (const auto& row:rows) {
            const auto& sequence=sequences[row.sequence];const auto& frame=sequence.frames[row.frame];
            sequence_id=sequence.id;frame_id=frame.id;operation="WriteResult";
            output->Result(sequence,frame,row.detections,row.tracks,options.static_ego,&row.measurement,true);
        }
        return 0;
    } catch (const std::exception& error) {
        if (output) output->Error(sequence_id,frame_id,operation,error.what());
        std::cerr<<"FAIL "<<operation<<" frame="<<frame_id<<": "<<error.what()<<'\n';return 1;
    }
}
