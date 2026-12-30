#pragma once
// [EXAMPLE ONLY] Raw-file YAML/PCD/BIN/JPEG input adapter, not installed SDK API.
// [SDK API] Types named perception:: come from <perception/...> headers.
// See examples/README.md for the exact API versus example boundary.
#include <perception/bevfusion_det.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace bevfusion_example {

// [EXAMPLE ONLY] Owns RGB image bytes; SDK ImageView only borrows them.
struct CameraFrame {
    std::string id;
    std::int64_t timestamp_ns{0};
    std::uint32_t width{0}, height{0};
    std::vector<std::uint8_t> rgb;
};

// [EXAMPLE ONLY] Storage owner for sensor bytes; NOT an SDK type.
// Keep the owner alive and unchanged until Infer returns.
struct OwnedFrame {
    std::int64_t timestamp_ns{0};
    std::uint64_t sequence_id{0};
    std::int64_t lidar_timestamp_ns{0};
    std::vector<float> xyzih;
    std::vector<CameraFrame> cameras;

    // [EXAMPLE ONLY] Adapter, NOT a FrameBundle/IBEVFusionDet member method.
    // Returns the public [SDK API] FrameBundle with borrowed pointers.
    perception::FrameBundle View(const perception::BEVFusionDetConfig& config,
                                 std::uint64_t sequence) const;
};

// [EXAMPLE ONLY / APP INTEGRATION] Disk loader, replace with live sensors.
OwnedFrame LoadPreparedFrame(const std::filesystem::path& frame_yaml,
                              const perception::BEVFusionDetConfig& config);

// [EXAMPLE ONLY] jobs.yaml list loader; NOT an SDK input contract.
std::vector<std::pair<std::string, std::filesystem::path>>
LoadPreparedJobs(const std::filesystem::path& jobs_yaml);

// [EXAMPLE ONLY] Convenience wrapper over public SDK Status.
void Require(const perception::Status& status, const char* operation);
// [EXAMPLE ONLY / APP INTEGRATION] Console writer, not an SDK publisher.
void PrintDetections(const std::string& id, const perception::DetectionResult& result);

} // namespace bevfusion_example
