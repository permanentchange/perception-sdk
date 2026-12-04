#pragma once
// [EXAMPLE ONLY] Sequence metadata and JSONL output; not installed SDK API.
#include <perception/grae_3dmot.hpp>
#include <filesystem>
#include <fstream>
#include <optional>

namespace tracking_example {
struct Options {
    bool static_ego{false},assume_ego{false};
    std::optional<float> score_threshold;
};
Options ParseOptions(int argc,char** argv,bool centerpoint);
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
class Jsonl {
public:
    explicit Jsonl(const std::filesystem::path&);
    void Metadata(const std::string& backend,const perception::ClassTable&,
                  const std::vector<std::int32_t>& supported,const Options&,float threshold,
                  const std::string& detector_config,const std::string& tracker_config);
    void Result(const Sequence&,const Frame&,const perception::DetectionResult&,const perception::TrackingResult&,bool static_ego);
    void Error(const std::string& sequence,const std::string& frame,const std::string& operation,const std::string& message);
private:
    std::ofstream out_;
};
} // namespace tracking_example
