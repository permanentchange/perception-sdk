// Minimal installed-SDK consumer: real BF1111 frame, one synchronous inference.
#include <perception/bevfusion_det.hpp>
#include "prepared_frame.hpp"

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
        perception::BEVFusionDetConfig config;
        bevfusion_example::Require(
            perception::LoadBEVFusionDetConfig(argv[1], config), "Load config");

        // Load engines, model metadata, calibration and CUDA resources once.
        std::unique_ptr<perception::IBEVFusionDet> detector;
        bevfusion_example::Require(
            perception::CreateBEVFusionDet(config, detector), "Create detector");
        for (const auto& cls : detector->object_classes())
            std::cerr << "class_id=" << cls.id << " name=" << cls.name << '\n';

        // This example loader reads prepared host RGB8/Float32 files. Applications
        // instead wrap their already synchronized sensor buffers as FrameBundle.
        const auto owned = bevfusion_example::LoadPreparedFrame(argv[2], config);
        const auto frame = owned.View(config, 0);
        perception::DetectionResult result;
        bevfusion_example::Require(detector->Infer(frame, result), "Infer");

        // A successful return synchronizes GPU work. Result owns its detections;
        // the borrowed input buffers remain unchanged until Infer has returned.
        auto id = std::filesystem::path(argv[2]).filename().string();
        const std::string suffix = ".frame.yaml";
        if (id.size() > suffix.size() &&
            id.compare(id.size() - suffix.size(), suffix.size(), suffix) == 0)
            id.resize(id.size() - suffix.size());
        bevfusion_example::PrintDetections(id, result);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "minimal_bevfusion_det: " << error.what() << '\n';
        return 1;
    }
}
