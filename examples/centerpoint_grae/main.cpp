// [SDK API] One public composition owns detection and GRAE tracking.
// [EXAMPLE ONLY] Sensor IO, sequence replay, timing and output remain here.
// [APP INTEGRATION] Supply synchronized inputs, Ego poses and class mapping.
#include <perception/centerpoint_grae_tracker.hpp>
#include <perception/centerpoint_grae_cv_predictor.hpp>
#include <perception/centerpoint_grae_kf_tracker.hpp>
#include <perception/centerpoint_grae_kf_cv_predictor.hpp>
#include "../benchmark.hpp"
#include "../pcd_reader.hpp"
#include "../detection_tracking_support/support.hpp"
#include <iostream>

namespace {
#ifdef PERCEPTION_DEMO_GRAE_KF
using TrackerConfig=perception::GRAEKFTrackerConfig;
using CombinedConfig=perception::CenterPointGRAEKFTrackerConfig;
[[maybe_unused]] constexpr auto LoadCombined=&perception::LoadCenterPointGRAEKFTrackerConfig;
using CombinedCVConfig=perception::CenterPointGRAEKFTrackerCVPredictorConfig;
[[maybe_unused]] constexpr auto LoadCombinedCV=&perception::LoadCenterPointGRAEKFTrackerCVPredictorConfig;
using Combined=perception::ICenterPointGRAEKFTracker;
using CombinedCV=perception::ICenterPointGRAEKFTrackerCVPredictor;
[[maybe_unused]] constexpr auto CreateCombined=&perception::CreateCenterPointGRAEKFTracker;
[[maybe_unused]] constexpr auto CreateCombinedCV=&perception::CreateCenterPointGRAEKFTrackerCVPredictor;
[[maybe_unused]] constexpr const char* kAlgorithm="CenterPointGRAEKF";
[[maybe_unused]] constexpr const char* kCVAlgorithm="CenterPointGRAEKFCVPredictor";
[[maybe_unused]] constexpr const char* kProfile="CenterPointGRAEKFTracker";
[[maybe_unused]] constexpr const char* kCVProfile="CenterPointGRAEKFTrackerCVPredictor";
#else
using TrackerConfig=perception::GRAETrackerConfig;
using CombinedConfig=perception::CenterPointGRAETrackerConfig;
[[maybe_unused]] constexpr auto LoadCombined=&perception::LoadCenterPointGRAETrackerConfig;
using CombinedCVConfig=perception::CenterPointGRAETrackerCVPredictorConfig;
[[maybe_unused]] constexpr auto LoadCombinedCV=&perception::LoadCenterPointGRAETrackerCVPredictorConfig;
using Combined=perception::ICenterPointGRAETracker;
using CombinedCV=perception::ICenterPointGRAETrackerCVPredictor;
[[maybe_unused]] constexpr auto CreateCombined=&perception::CreateCenterPointGRAETracker;
[[maybe_unused]] constexpr auto CreateCombinedCV=&perception::CreateCenterPointGRAETrackerCVPredictor;
[[maybe_unused]] constexpr const char* kAlgorithm="CenterPointGRAE";
[[maybe_unused]] constexpr const char* kCVAlgorithm="CenterPointGRAECVPredictor";
[[maybe_unused]] constexpr const char* kProfile="CenterPointGRAETracker";
[[maybe_unused]] constexpr const char* kCVProfile="CenterPointGRAETrackerCVPredictor";
#endif
} // namespace

int main(int argc,char** argv) {
    if (argc<5) {
        std::cerr<<"Usage: "<<argv[0]<<" (--batch|--benchmark) config.yaml sequences.yaml output.jsonl "
                   "--assume-ego [--static-ego] [--iterations N] [--profile] [--score-threshold VALUE]\n";return 2;
    }
    using namespace perception;using namespace tracking_example;using namespace perception::example;
    std::unique_ptr<Jsonl> output;std::string sequence_id,frame_id,operation="configuration";
    try {
        SelectMode(argc,argv);
        const auto options=ParseOptions(argc,argv,true);
        if (options.warmup) throw std::runtime_error("Sensor tracking requires --warmup 0");
#ifdef PERCEPTION_DEMO_CV_PREDICTOR
        CombinedCVConfig combined_config;Require(LoadCombinedCV(argv[1],combined_config),"Load composite config");
#else
        CombinedConfig combined_config;Require(LoadCombined(argv[1],combined_config),"Load composite config");
#endif
        auto& config=combined_config.detector;
        if (options.score_threshold) config.score_threshold=options.score_threshold;
        auto sequences=LoadSequences(argv[2],config.ego_frame_id,true,options.static_ego);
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
        output=std::make_unique<Jsonl>(argv[3]);
        RunInfo info;info.algorithm=kAlgorithm;info.device=config.device_id;
        for (const auto& sequence:sequences) info.iterations+=sequence.frames.size();
#ifdef PERCEPTION_DEMO_CV_PREDICTOR
        using Result=DetectionTrackingPredictionResult;
        std::unique_ptr<CombinedCV> algorithm;const auto start=BenchmarkClock::now();
        operation=std::string("Create")+kCVProfile;Require(CreateCombinedCV(combined_config,algorithm),operation.c_str());
        info.composite_api=std::string("I")+kCVProfile;info.algorithm=kCVAlgorithm;
        constexpr const char* profile_algorithm=kCVProfile;
#else
        using Result=DetectionTrackingResult;
        std::unique_ptr<Combined> algorithm;const auto start=BenchmarkClock::now();
        operation=std::string("Create")+kProfile;Require(CreateCombined(combined_config,algorithm),operation.c_str());
        info.composite_api=std::string("I")+kProfile;
        constexpr const char* profile_algorithm=kProfile;
#endif
        info.initialization_ms=Elapsed(start);
        auto publish=[&](const Sequence& sequence,const Frame& frame,const Result& result,
                         const Measurement& measurement,bool benchmark=false) {
#ifdef PERCEPTION_DEMO_CV_PREDICTOR
            output->Result(sequence,frame,result.detection,result.tracking,options.static_ego,&measurement,benchmark,&result.prediction);
#else
            output->Result(sequence,frame,result.detection,result.tracking,options.static_ego,&measurement,benchmark);
#endif
        };
        output->Metadata("CenterPointVoxel",algorithm->object_classes(),algorithm->supported_class_ids(),options,
                         config.score_threshold.value_or(config.model.final_threshold),argv[1],&info);
        ProfileScope profiling(options.profile);
        struct Row {std::size_t sequence,frame;Result result;Measurement measurement;};
        std::vector<Row> rows;if (options.benchmark) rows.reserve(info.iterations);
        std::size_t iteration=0;
        for (std::size_t s=0;s<sequences.size();++s) {
            const auto& sequence=sequences[s];sequence_id=sequence.id;
            if (s) {operation="Reset";Require(algorithm->Reset(),operation.c_str());}
            for (std::size_t i=0;i<sequence.frames.size();++i) {
                const auto& frame=sequence.frames[i];frame_id=frame.id;operation="ReadPcd";
                const auto storage=options.benchmark?std::vector<float>{}:read(frame);
                const auto& points=options.benchmark?loaded[i]:storage;
                PointCloudView cloud;cloud.header=frame.context.header;
                cloud.buffer={points.data(),points.size()*sizeof(float)};
                cloud.point_count=points.size()/5;cloud.point_stride=5*sizeof(float);
                cloud.fields={{"x",ScalarType::Float32,0},{"y",ScalarType::Float32,4},{"z",ScalarType::Float32,8},
                              {"intensity",ScalarType::Float32,12},{"has_intensity",ScalarType::Float32,16}};
                Row row;row.sequence=s;row.frame=i;operation="Infer";
                row.measurement=MeasureComposition(frame.context,row.result,options.profile,profile_algorithm,
                    [&](Result& result){return algorithm->Infer(cloud,frame.context,result);});
                row.measurement.iteration=iteration++;row.measurement.input_points=cloud.point_count;
                if (options.benchmark) rows.push_back(std::move(row));
                else {operation="WriteResult";publish(sequence,frame,row.result,row.measurement);}
            }
        }
        for (const auto& row:rows) {
            const auto& sequence=sequences[row.sequence];const auto& frame=sequence.frames[row.frame];
            sequence_id=sequence.id;frame_id=frame.id;operation="WriteResult";
            publish(sequence,frame,row.result,row.measurement,true);
        }
        return 0;
    } catch (const std::exception& error) {
        if (output) output->Error(sequence_id,frame_id,operation,error.what());
        std::cerr<<"FAIL "<<operation<<" frame="<<frame_id<<": "<<error.what()<<'\n';return 1;
    }
}
