// Streaming lifecycle example: serial real Infer calls on successive frames.
// Prepared YAML frames simulate an upstream sensor source; no SDK capture API.
#include <perception/bevfusion_det.hpp>
#include "prepared_frame.hpp"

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

        perception::BEVFusionDetConfig config;
        bevfusion_example::Require(
            perception::LoadBEVFusionDetConfig(argv[1], config), "Load config");
        const auto jobs = bevfusion_example::LoadPreparedJobs(argv[2]);

        // One detector for the entire stream; do NOT recreate it per frame.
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

                // Replace this example's file loader with a real synchronized
                // sensor dequeue. Keep the owner unchanged until Infer returns.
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
                const auto frame = owned->View(config, current_sequence);
                perception::DetectionResult result;
                const auto status = detector->Infer(frame, result);
                if (status.ok()) {
                    bevfusion_example::PrintDetections(job.first, result);
                    ++succeeded;
                    continue;
                }

                std::cerr << "Infer frame=" << job.first
                          << " code=" << static_cast<int>(status.code)
                          << " error=" << status.message << '\n';
                if (status.code == perception::ErrorCode::InvalidArgument ||
                    status.code == perception::ErrorCode::UnsupportedFormat) {
                    // Reject bad input; the instance remains usable.
                    ++dropped;
                    continue;
                }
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
