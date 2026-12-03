#pragma once
// Example-only host input loader for prepare_bevfusion_det_xtreme1.py output.
// It is not part of the installed Perception SDK or its public API.
#include <perception/bevfusion_det.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace bevfusion_example {

struct CameraFrame {
    std::string id;
    std::int64_t timestamp_ns{0};
    std::uint32_t width{0}, height{0};
    std::vector<std::uint8_t> rgb;
};

// Owns the storage; create borrowed FrameBundle views ONLY after loading.
// Keep this object alive and unchanged until Infer returns.
struct OwnedFrame {
    std::int64_t timestamp_ns{0};
    std::int64_t lidar_timestamp_ns{0};
    std::vector<float> xyzih;
    std::vector<CameraFrame> cameras;

    perception::FrameBundle View(const perception::BEVFusionDetConfig& config,
                                 std::uint64_t sequence) const;
};

OwnedFrame LoadPreparedFrame(const std::filesystem::path& frame_yaml,
                              const perception::BEVFusionDetConfig& config);

// (ID, absolute frame YAML path), preserving the order of jobs.yaml.
std::vector<std::pair<std::string, std::filesystem::path>>
LoadPreparedJobs(const std::filesystem::path& jobs_yaml);

void Require(const perception::Status& status, const char* operation);
void PrintDetections(const std::string& id, const perception::DetectionResult& result);

} // namespace bevfusion_example
