// Minimal installed-SDK consumer: one real V2 BEVFusionDet inference.
// [SDK API]      Public symbols declared in installed <perception/...> headers.
// [EXAMPLE ONLY] Helpers in "prepared_frame.hpp" are NOT SDK methods.
// [APP INTEGRATION] Replace file loading and printing in a real application.
#include <perception/bevfusion_det.hpp> // [SDK API]
#include "prepared_frame.hpp"           // [EXAMPLE ONLY]

#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: minimal_bevfusion_det runtime.yaml prepared.frame.yaml\n";
        return 2;
    }
    try {
        // [SDK API] Public config type and YAML config loader.
        // [EXAMPLE ONLY] Require converts the SDK-returned Status to a CLI exception.
        perception::BEVFusionDetConfig config;
        bevfusion_example::Require(
            perception::LoadBEVFusionDetConfig(argv[1], config), "Load config");

        // [SDK API] Create... initializes engines, calibration and GPU resources
        // once at startup (never once per frame).
        std::unique_ptr<perception::IBEVFusionDet> detector;
        bevfusion_example::Require(
            perception::CreateBEVFusionDet(config, detector), "Create detector");
        // [SDK API] Query this model's class IDs instead of hardcoding them.
        for (const auto& cls : detector->object_classes())
            std::cerr << "class_id=" << cls.id << " name=" << cls.name << '\n';

        // [EXAMPLE ONLY / APP INTEGRATION] Read raw PCD/JPEG/PNG or frozen BIN from disk.
        // Production should provide already synchronized sensor buffers.
        const auto owned = bevfusion_example::LoadPreparedFrame(argv[2], config);
        // [EXAMPLE ONLY] OwnedFrame::View is our adapter, NOT an SDK method.
        // [SDK API] The returned FrameBundle is a public borrowed-input type.
        const auto frame = owned.View(config, owned.sequence_id);
        // [SDK API] DetectionResult owns the successful inference output.
        perception::DetectionResult result;
        // [SDK API] This is the real synchronous inference call.
        // [EXAMPLE ONLY] Require checks its Status and throws on failure.
        bevfusion_example::Require(detector->Infer(frame, result), "Infer");

        // A successful return synchronizes GPU work. Result owns its detections;
        // the borrowed input buffers remain unchanged until Infer has returned.
        // [EXAMPLE ONLY] Derive a printable ID from the file name; this is
        // not an SDK method or a model input.
        auto id = std::filesystem::path(argv[2]).filename().string();
        const std::string suffix = ".frame.yaml";
        if (id.size() > suffix.size() &&
            id.compare(id.size() - suffix.size(), suffix.size(), suffix) == 0)
            id.resize(id.size() - suffix.size());
        // [EXAMPLE ONLY / APP INTEGRATION] Console output; replace with
        // application publishing. PrintDetections is NOT an SDK API.
        bevfusion_example::PrintDetections(id, result);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "minimal_bevfusion_det: " << error.what() << '\n';
        return 1;
    }
}
