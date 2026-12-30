// [SDK API] One public composition owns detection and GRAE tracking.
// [EXAMPLE ONLY] Sensor IO, sequence replay, timing and output remain here.
// [APP INTEGRATION] Supply synchronized inputs, Ego poses and class mapping.
#include <perception/bevfusion_det_grae_tracker.hpp>
#include <perception/bevfusion_det_grae_cv_predictor.hpp>
#include <perception/bevfusion_det_grae_kf_tracker.hpp>
#include <perception/bevfusion_det_grae_kf_cv_predictor.hpp>
#include "../benchmark.hpp"
#include "../bevfusion_det_support/prepared_frame.hpp"
#include "../detection_tracking_support/support.hpp"
#include <iostream>

namespace {
#ifdef PERCEPTION_DEMO_GRAE_KF
using TrackerConfig=perception::GRAEKFTrackerConfig;
[[maybe_unused]] constexpr auto LoadTrackerConfig=&perception::LoadGRAEKFTrackerConfig;
using CombinedConfig=perception::BEVFusionDetGRAEKFTrackerConfig;
using CombinedCVConfig=perception::BEVFusionDetGRAEKFTrackerCVPredictorConfig;
using Combined=perception::IBEVFusionDetGRAEKFTracker;
using CombinedCV=perception::IBEVFusionDetGRAEKFTrackerCVPredictor;
[[maybe_unused]] constexpr auto CreateCombined=&perception::CreateBEVFusionDetGRAEKFTracker;
[[maybe_unused]] constexpr auto CreateCombinedCV=&perception::CreateBEVFusionDetGRAEKFTrackerCVPredictor;
[[maybe_unused]] constexpr const char* kAlgorithm="BEVFusionDetGRAEKF";
[[maybe_unused]] constexpr const char* kCVAlgorithm="BEVFusionDetGRAEKFCVPredictor";
[[maybe_unused]] constexpr const char* kProfile="BEVFusionDetGRAEKFTracker";
[[maybe_unused]] constexpr const char* kCVProfile="BEVFusionDetGRAEKFTrackerCVPredictor";
#else
using TrackerConfig=perception::GRAETrackerConfig;
[[maybe_unused]] constexpr auto LoadTrackerConfig=&perception::LoadGRAETrackerConfig;
using CombinedConfig=perception::BEVFusionDetGRAETrackerConfig;
using CombinedCVConfig=perception::BEVFusionDetGRAETrackerCVPredictorConfig;
using Combined=perception::IBEVFusionDetGRAETracker;
using CombinedCV=perception::IBEVFusionDetGRAETrackerCVPredictor;
[[maybe_unused]] constexpr auto CreateCombined=&perception::CreateBEVFusionDetGRAETracker;
[[maybe_unused]] constexpr auto CreateCombinedCV=&perception::CreateBEVFusionDetGRAETrackerCVPredictor;
[[maybe_unused]] constexpr const char* kAlgorithm="BEVFusionDetGRAE";
[[maybe_unused]] constexpr const char* kCVAlgorithm="BEVFusionDetGRAECVPredictor";
[[maybe_unused]] constexpr const char* kProfile="BEVFusionDetGRAETracker";
[[maybe_unused]] constexpr const char* kCVProfile="BEVFusionDetGRAETrackerCVPredictor";
#endif
} // namespace

int main(int argc,char** argv) {
    if (argc<6) {
        std::cerr<<"Usage: "<<argv[0]<<" (--batch|--benchmark) detector.yaml grae.yaml sequences.yaml output.jsonl "
                   "[--static-ego] [--iterations N] [--profile] [--predictor-config CV.yaml] [--score-threshold VALUE]\n";return 2;
    }
    using namespace perception;using namespace tracking_example;using namespace perception::example;
    std::unique_ptr<Jsonl> output;std::string sequence_id,frame_id,operation="configuration";
    try {
        SelectMode(argc,argv);
        const auto options=ParseOptions(argc,argv,false);
        if (options.warmup) throw std::runtime_error("Sensor tracking requires --warmup 0");
        BEVFusionDetConfig config;Require(LoadBEVFusionDetConfig(argv[1],config),"Load detector config");
        if (options.score_threshold) config.score_threshold=*options.score_threshold;
        if (options.benchmark) config.diagnostic_directory.clear();
        TrackerConfig tracker_config;Require(LoadTrackerConfig(argv[2],tracker_config),"Load tracker config");
        if (config.ego_frame_id!=tracker_config.ego_frame_id) throw std::runtime_error("Detector/tracker Ego frame differs");
        auto sequences=LoadSequences(argv[3],config.ego_frame_id,false,options.static_ego);
        if (options.benchmark && sequences.size()!=1) throw std::runtime_error("Benchmark requires one continuous sequence");
        std::vector<std::vector<std::pair<std::string,std::filesystem::path>>> jobs;
        for (const auto& sequence:sequences) {
            jobs.push_back(bevfusion_example::LoadPreparedJobs(sequence.jobs));
            if (jobs.back().size()!=sequence.frames.size()) throw std::runtime_error("Jobs/metadata count differs");
            for (std::size_t i=0;i<sequence.frames.size();++i)
                if (jobs.back()[i].first!=sequence.frames[i].id) throw std::runtime_error("Jobs/metadata ID or order differs");
        }
        if (options.iterations) {
            if (sequences.size()!=1 || static_cast<std::size_t>(options.iterations)>sequences.front().frames.size())
                throw std::runtime_error("--iterations exceeds one continuous sequence");
            sequences.front().frames.resize(options.iterations);jobs.front().resize(options.iterations);
        }
        auto read=[&](std::size_t s,std::size_t i) {
            auto owned=bevfusion_example::LoadPreparedFrame(jobs[s][i].second,config);
            if (owned.timestamp_ns!=sequences[s].frames[i].context.header.timestamp_ns)
                throw std::runtime_error("Prepared sensor timestamp differs from sequence");
            return owned;
        };
        std::vector<bevfusion_example::OwnedFrame> loaded;
        std::vector<FrameBundle> views;
        if (options.benchmark) {
            loaded.reserve(sequences.front().frames.size());
            for (std::size_t i=0;i<sequences.front().frames.size();++i) loaded.push_back(read(0,i));
            views.reserve(loaded.size());
            for (std::size_t i=0;i<loaded.size();++i) {
                auto bundle=loaded[i].View(config,sequences.front().frames[i].context.header.sequence_id);
                bundle.context=sequences.front().frames[i].context;views.push_back(std::move(bundle));
            }
        }
        output=std::make_unique<Jsonl>(argv[4]);
        RunInfo info;info.algorithm=kAlgorithm;info.device=config.device_id;
        for (const auto& sequence:sequences) info.iterations+=sequence.frames.size();
#ifdef PERCEPTION_DEMO_CV_PREDICTOR
        CVPredictorConfig predictor_config;
        if (!options.predictor_config.empty()) Require(LoadCVPredictorConfig(options.predictor_config,predictor_config),"Load predictor config");
        using Result=DetectionTrackingPredictionResult;
        CombinedCVConfig combined_config{config,tracker_config,predictor_config};
        std::unique_ptr<CombinedCV> algorithm;const auto start=BenchmarkClock::now();
        operation=std::string("Create")+kCVProfile;Require(CreateCombinedCV(combined_config,algorithm),operation.c_str());
        info.composite_api=std::string("I")+kCVProfile;info.algorithm=kCVAlgorithm;
        constexpr const char* profile_algorithm=kCVProfile;
#else
        if (!options.predictor_config.empty()) throw std::runtime_error("Use the CV predictor demo for --predictor-config");
        using Result=DetectionTrackingResult;
        CombinedConfig combined_config{config,tracker_config};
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
        output->Metadata("BEVFusionDet",algorithm->object_classes(),algorithm->supported_class_ids(),options,
                         config.score_threshold,argv[1],argv[2],&info);
        ProfileScope profiling(options.profile);
        struct Row {std::size_t sequence,frame;Result result;Measurement measurement;};
        std::vector<Row> rows;if (options.benchmark) rows.reserve(info.iterations);
        std::size_t iteration=0;
        for (std::size_t s=0;s<sequences.size();++s) {
            const auto& sequence=sequences[s];sequence_id=sequence.id;
            if (s) {operation="Reset";Require(algorithm->Reset(),operation.c_str());}
            for (std::size_t i=0;i<sequence.frames.size();++i) {
                const auto& frame=sequence.frames[i];frame_id=frame.id;operation="LoadPreparedFrame";
                bevfusion_example::OwnedFrame owned;FrameBundle bundle;
                if (options.benchmark) bundle=views[i];
                else {owned=read(s,i);bundle=owned.View(config,frame.context.header.sequence_id);bundle.context=frame.context;}
                Row row;row.sequence=s;row.frame=i;operation="Infer";
                row.measurement=MeasureComposition(frame.context,row.result,options.profile,profile_algorithm,
                    [&](Result& result){return algorithm->Infer(bundle,result);});
                row.measurement.iteration=iteration++;row.measurement.input_points=bundle.point_cloud.point_count;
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
