#pragma once
// [EXAMPLE ONLY] Sequence metadata and JSONL output; not installed SDK API.
#include <perception/grae_3dmot.hpp>
#include <perception/profiling.hpp>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>

namespace tracking_example {
struct Options {
    bool static_ego{false},assume_ego{false};
    bool benchmark{false},profile{false};
    int warmup{0},iterations{0};
    std::optional<float> score_threshold;
    std::string predictor_config;
};
// Call after removing the explicit --batch/--benchmark argument from argv.
Options ParseOptions(int argc,char** argv,bool centerpoint,int start=5);
void SelectMode(int& argc,char**& argv);
struct Frame {
    std::string id;
    std::filesystem::path pcd;
    perception::FrameContext context;
};
struct Sequence {
    std::string id;
    std::filesystem::path jobs; // existing BEVFusionDet jobs.yaml
    std::vector<Frame> frames;
};
std::vector<Sequence> LoadSequences(const std::filesystem::path&,const std::string& ego_frame,
                                  bool centerpoint,bool static_ego);
void Require(const perception::Status&,const char* operation);
void CheckHeader(const perception::FrameHeader&,const perception::FrameHeader&);
struct Measurement {
    double infer_ms{0},update_ms{0},predict_ms{0},pipeline_ms{0};
    bool composite{false};
    std::size_t iteration{0},input_points{0};
    perception::InferenceProfile detector_profile,tracker_profile,predictor_profile;
};
struct RunInfo {
    std::string algorithm;
    std::string composite_api;
    double initialization_ms{0},tracker_initialization_ms{0};
    int device{0},warmup{0};
    std::size_t iterations{0};
};
class ProfileScope {
public:
    explicit ProfileScope(bool enabled) {perception::SetInferenceProfilingEnabled(enabled);}
    ~ProfileScope() {perception::SetInferenceProfilingEnabled(false);}
};
Measurement MeasureCalls(perception::ITracker&,const perception::FrameContext&,
                         const perception::DetectionResult&,perception::TrackingResult&,bool profile,const char* profile_algorithm="GRAE3DMOT");
Measurement MeasureComposition(const perception::FrameContext&,perception::DetectionTrackingResult&,
                               bool profile,const char* profile_algorithm,
                               const std::function<perception::Status(perception::DetectionTrackingResult&)>&);
Measurement MeasureComposition(const perception::FrameContext&,perception::DetectionTrackingPredictionResult&,
                               bool profile,const char* profile_algorithm,
                               const std::function<perception::Status(perception::DetectionTrackingPredictionResult&)>&);
class Jsonl {
public:
    explicit Jsonl(const std::filesystem::path&);
    void Metadata(const std::string& backend,const perception::ClassTable&,
                  const std::vector<std::int32_t>& supported,const Options&,float threshold,
                  const std::string& detector_config,const std::string& tracker_config,const RunInfo* info=nullptr);
    void Result(const Sequence&,const Frame&,const perception::DetectionResult&,const perception::TrackingResult&,bool static_ego,
                const Measurement* measurement=nullptr,bool benchmark=false,
                const perception::PredictionResult* prediction=nullptr);
    void Error(const std::string& sequence,const std::string& frame,const std::string& operation,const std::string& message);
private:
    std::ofstream out_;
};
} // namespace tracking_example
