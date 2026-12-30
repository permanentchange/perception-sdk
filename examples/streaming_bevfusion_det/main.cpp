// Streaming example: repeated, serial calls to the real BEVFusionDet engine.
// [SDK API]      Public config, FrameBundle, Status, factory and Infer.
// [EXAMPLE ONLY] YAML/PCD/BIN/JPEG/PNG source, CLI cycles, stop policy and console sink.
// [APP INTEGRATION] Replace file source/sink with real sensor/publisher adapters.
// There is no SDK stream scheduler, file reader, or automatic retry API here.
#include <perception/bevfusion_det.hpp> // [SDK API]
#include "prepared_frame.hpp"           // [EXAMPLE ONLY]

#include <charconv>
#include <csignal>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>

namespace {
// [EXAMPLE ONLY] Command-line loop control and process signal handling.
volatile std::sig_atomic_t stop_requested = 0;
void Stop(int) { stop_requested = 1; }

std::uint64_t Cycles(const char* input) {
    const std::string text(input);
    std::uint64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        value > 1000000)
        throw std::invalid_argument("--cycles must be in [0,1000000]");
    return value; // 0 = repeat forever; Ctrl-C stops between frames.
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3 && !(argc == 5 && std::string(argv[3]) == "--cycles")) {
        std::cerr << "Usage: streaming_bevfusion_det runtime.yaml jobs.yaml [--cycles N]\n"
                  << "       N=1 (default): each frame once; N=0: loop until SIGINT/SIGTERM\n";
        return 2;
    }
    try {
        const std::uint64_t cycles = argc == 5 ? Cycles(argv[4]) : 1;
        std::signal(SIGINT, Stop);
        std::signal(SIGTERM, Stop);

        // [SDK API] The SDK parses runtime.yaml and returns Status.
        // [EXAMPLE ONLY] Require translates Status into an exception for this CLI.
        perception::BEVFusionDetConfig config;
        bevfusion_example::Require(
            perception::LoadBEVFusionDetConfig(argv[1], config), "Load config");
        // [EXAMPLE ONLY] jobs.yaml is an offline frame list, NOT an SDK format.
        const auto jobs = bevfusion_example::LoadPreparedJobs(argv[2]);

        // [SDK API] Create once and reuse; do NOT recreate per frame.
        std::unique_ptr<perception::IBEVFusionDet> detector;
        bevfusion_example::Require(
            perception::CreateBEVFusionDet(config, detector), "Create detector");

        std::uint64_t sequence = 0;
        std::uint64_t succeeded = 0, dropped = 0, recreated = 0;
        for (std::uint64_t cycle = 0;
             !stop_requested && (cycles == 0 || cycle < cycles); ++cycle) {
            for (const auto& job : jobs) {
                if (stop_requested) break;
                if (sequence == std::numeric_limits<std::uint64_t>::max())
                    throw std::runtime_error("Sequence ID overflow");
                const auto current_sequence = sequence++;

                // [EXAMPLE ONLY / APP INTEGRATION] Replace LoadPreparedFrame
                // with a real synchronized sensor queue. Keep the backing
                // storage alive and unchanged until the SDK call returns.
                std::optional<bevfusion_example::OwnedFrame> owned;
                try {
                    owned.emplace(
                        bevfusion_example::LoadPreparedFrame(job.second, config));
                } catch (const std::exception& error) {
                    ++dropped;
                    std::cerr << "Read frame=" << job.first
                              << " error=" << error.what() << '\n';
                    continue;
                }
                // [EXAMPLE ONLY] OwnedFrame::View adapts the owned data to
                // a public [SDK API] FrameBundle (borrowed memory).
                const auto frame = owned->View(config, current_sequence);
                // [SDK API] Synchronous Infer returning Status and DetectionResult.
                perception::DetectionResult result;
                const auto status = detector->Infer(frame, result);
                if (status.ok()) {
                    // [EXAMPLE ONLY / APP INTEGRATION] Console printing
                    // stands in for your publisher; NOT a library API.
                    bevfusion_example::PrintDetections(job.first, result);
                    ++succeeded;
                    continue;
                }

                std::cerr << "Infer frame=" << job.first
                          << " code=" << static_cast<int>(status.code)
                          << " error=" << status.message << '\n';
                // [SDK API] ErrorCode values are public; the action of
                // dropping the bad frame is an [EXAMPLE ONLY] app policy.
                if (status.code == perception::ErrorCode::InvalidArgument ||
                    status.code == perception::ErrorCode::UnsupportedFormat) {
                    // Reject bad input; the instance remains usable.
                    ++dropped;
                    continue;
                }
                // [SDK API] InvalidState requires discarding this instance.
                // [EXAMPLE ONLY] This example tries to recreate and drops
                // the failed frame; your process supervisor chooses policy.
                if (status.code == perception::ErrorCode::InvalidState) {
                    // Never reuse a poisoned GPU execution context.
                    detector.reset();
                    bevfusion_example::Require(
                        perception::CreateBEVFusionDet(config, detector),
                        "Recreate after InvalidState");
                    ++recreated;
                    ++dropped; // Do not publish the failed frame.
                    continue;
                }
                if (status.code == perception::ErrorCode::DeviceLost)
                    std::cerr << "GPU device lost; process supervisor must recover\n";
                // DeviceLost and other GPU failures are not assumed locally
                // recoverable. Never publish the failed frame.
                return 1;
            }
        }
        std::cerr << "stream_summary succeeded=" << succeeded
                  << " dropped=" << dropped
                  << " recreated=" << recreated << '\n';
        return dropped ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << "streaming_bevfusion_det: " << error.what() << '\n';
        return 1;
    }
}
