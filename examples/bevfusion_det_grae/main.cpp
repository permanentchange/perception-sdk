// [SDK API] Detector and tracker communicate only via DetectionResult/FrameContext.
// [EXAMPLE ONLY] Reuse the existing prepared BIN/JPEG, FrameBundle and jobs readers.
// [APP INTEGRATION] Provide measured EgoPose or explicitly request static-Ego smoke mode.
#include <perception/bevfusion_det.hpp>
#include <perception/grae_3dmot.hpp>
#include "../bevfusion_det_support/prepared_frame.hpp"
#include "../detection_tracking_support/support.hpp"
#include <iostream>

int main(int argc,char** argv) {
    if (argc<5) {
        std::cerr<<"Usage: bevfusion_det_grae_demo detector.yaml grae.yaml sequences.yaml output.jsonl [--static-ego] [--score-threshold value]\n";return 2;
    }
    using namespace perception;using namespace tracking_example;
    std::unique_ptr<Jsonl> output;std::string sequence_id,frame_id,operation="configuration";
    try {
        const auto options=ParseOptions(argc,argv,false);
        BEVFusionDetConfig config;Require(LoadBEVFusionDetConfig(argv[1],config),"Load detector config");
        if (options.score_threshold) config.score_threshold=*options.score_threshold;
        GRAETrackerConfig tracker_config;Require(LoadGRAETrackerConfig(argv[2],tracker_config),"Load tracker config");
        if (config.ego_frame_id!=tracker_config.ego_frame_id) throw std::runtime_error("Detector and tracker Ego frame configuration differs");
        const auto sequences=LoadSequences(argv[3],config.ego_frame_id,false,options.static_ego);
        // Validate every job/metadata correspondence before initializing models.
        std::vector<std::vector<std::pair<std::string,std::filesystem::path>>> jobs;
        for (const auto& sequence:sequences) {
            jobs.push_back(bevfusion_example::LoadPreparedJobs(sequence.jobs));
            if (jobs.back().size()!=sequence.frames.size()) throw std::runtime_error("Jobs/metadata frame count differs");
            for (std::size_t i=0;i<sequence.frames.size();++i)
                if (jobs.back()[i].first!=sequence.frames[i].id) throw std::runtime_error("Jobs/metadata ID or order differs");
        }
        output=std::make_unique<Jsonl>(argv[4]);
        std::unique_ptr<IBEVFusionDet> detector;
        operation="CreateBEVFusionDet";Require(CreateBEVFusionDet(config,detector),operation.c_str());
        tracker_config.object_classes=detector->object_classes();
        std::unique_ptr<ITracker> tracker;
        operation="CreateGRAETracker";Require(CreateGRAETracker(tracker_config,tracker),operation.c_str());
        output->Metadata("BEVFusionDet",detector->object_classes(),tracker->supported_class_ids(),options,
                         config.score_threshold,argv[1],argv[2]);
        for (std::size_t s=0;s<sequences.size();++s) {
            const auto& sequence=sequences[s];sequence_id=sequence.id;frame_id.clear();
            operation="Reset";Require(tracker->Reset(),operation.c_str());
            for (std::size_t i=0;i<sequence.frames.size();++i) {
                const auto& frame=sequence.frames[i];frame_id=frame.id;operation="LoadPreparedFrame";
                const auto owned=bevfusion_example::LoadPreparedFrame(jobs[s][i].second,config);
                if (owned.timestamp_ns!=frame.context.header.timestamp_ns) throw std::runtime_error("Prepared sensor timestamp differs from sequence metadata");
                auto bundle=owned.View(config,frame.context.header.sequence_id);
                bundle.context=frame.context; // same verified timestamp/Ego header, plus required pose
                DetectionResult detections;TrackingResult tracks;
                operation="Infer";Require(detector->Infer(bundle,detections),operation.c_str());
                CheckHeader(detections.header,frame.context.header);
                operation="Update";Require(tracker->Update(detections,bundle.context,tracks),operation.c_str());
                operation="WriteResult";output->Result(sequence,frame,detections,tracks,options.static_ego);
            }
        }
        return 0;
    } catch (const std::exception& error) {
        if (output) output->Error(sequence_id,frame_id,operation,error.what());
        std::cerr<<"FAIL "<<operation<<" sequence="<<sequence_id<<" frame="<<frame_id<<": "<<error.what()<<'\n';return 1;
    }
}
