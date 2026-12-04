"""Example consumers must remain independent of private SDK implementations."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class InstalledConsumerExampleTest(unittest.TestCase):
    def read(self, path):
        return (ROOT / path).read_text(encoding="utf-8")

    def test_both_examples_require_installed_real_component(self):
        for name in ("minimal_bevfusion_det", "streaming_bevfusion_det"):
            with self.subTest(name=name):
                cmake = self.read(f"examples/{name}/CMakeLists.txt")
                self.assertIn(
                    "find_package(Perception 0.3.0 EXACT CONFIG REQUIRED COMPONENTS BEVFusionDet)",
                    cmake,
                )
                self.assertIn("Perception::perception", cmake)
                self.assertIn("../bevfusion_det_support/prepared_frame.cpp", cmake)
                self.assertNotIn("src/algorithms/", cmake)
                main = self.read(f"examples/{name}/main.cpp")
                self.assertIn("#include <perception/bevfusion_det.hpp>", main)
                self.assertIn("CreateBEVFusionDet(", main)
                self.assertIn("detector->Infer(", main)

    def test_grae_tracker_consumer_uses_shared_public_api(self):
        cmake = self.read("examples/grae_3dmot/CMakeLists.txt")
        self.assertIn("COMPONENTS GRAE3DMOT", cmake)
        self.assertIn("PRIVATE Perception::perception", cmake)
        for path in ("examples/grae_3dmot/main.cpp", "tests/grae_tracker_api.cpp"):
            source = self.read(path)
            self.assertIn("#include <perception/grae_3dmot.hpp>", source)
            for private in ("src/algorithms", "pipeline.hpp", "runtime.hpp", "NvInfer", "mock://"):
                self.assertNotIn(private, source)
        self.assertIn("Perception_GRAE3DMOT_FOUND", self.read("cmake/PerceptionConfig.cmake.in"))
        self.assertNotIn("TARGET_OBJECTS", cmake)

    def test_detector_tracker_composition_uses_public_interfaces(self):
        for backend, factory in (("centerpoint", "CreateCenterPointVoxel"), ("bevfusion_det", "CreateBEVFusionDet")):
            source = self.read(f"examples/{backend}_grae/main.cpp")
            self.assertIn(factory, source)
            self.assertIn("tracker_config.object_classes=detector->object_classes()", source)
            self.assertIn("detector->Infer(", source)
            self.assertIn("tracker->Update(", source)
            self.assertIn("tracker->Reset()", source)
            for private in ("pipeline.hpp", "NvInfer", "src/algorithms", "mock://"):
                self.assertNotIn(private, source)
        cmake = self.read("cmake/DetectionTrackingExamples.cmake")
        self.assertIn("Perception::perception", cmake)
        self.assertNotIn("TARGET_OBJECTS", cmake)
        self.assertIn("if(PERCEPTION_ENABLE_CENTERPOINT_VOXEL)", cmake)
        self.assertIn("if(PERCEPTION_ENABLE_BEVFUSION_DET)", cmake)

    def test_stream_reuses_detector_and_never_publishes_failure(self):
        main = self.read("examples/streaming_bevfusion_det/main.cpp")
        self.assertEqual(main.count("CreateBEVFusionDet("), 2)  # initial + InvalidState recovery
        self.assertIn("if (status.ok())", main)
        self.assertIn("ErrorCode::InvalidState", main)
        self.assertIn("ErrorCode::DeviceLost", main)
        self.assertIn("++dropped", main)
        self.assertIn("stop_requested", main)
        self.assertIn("LoadPreparedFrame", main)
        self.assertIn("owned->View(config, current_sequence)", main)
        self.assertLess(main.index("CreateBEVFusionDet(config, detector)"),
                        main.index("for (std::uint64_t cycle = 0"))

    def test_frame_loader_borrows_host_memory(self):
        source = self.read("examples/bevfusion_det_support/prepared_frame.cpp")
        self.assertIn("frame.point_cloud", source)
        self.assertIn("MemoryType::Host", source)
        self.assertIn("ScalarType::Float32", source)
        self.assertIn("PixelFormat::RGB8", source)
        self.assertIn("std::size_t(camera.width) * 3", source)
        self.assertIn("frame.context.header", source)

    def test_legacy_consumer_no_longer_targets_0_2(self):
        cmake = self.read("examples/bevfusion_det/CMakeLists.txt")
        self.assertIn("Perception 0.3.0 EXACT CONFIG REQUIRED", cmake)
        self.assertNotIn("Perception 0.2.0", cmake)

    def test_example_api_boundaries_are_documented(self):
        index = self.read("examples/README.md")
        for marker in ("[SDK API]", "[EXAMPLE ONLY]", "[APP INTEGRATION]"):
            with self.subTest(marker=marker):
                self.assertIn(marker, index)
        for symbol in ("LoadPreparedFrame", "OwnedFrame::View",
                       "Require", "PrintDetections", "FrameBundle",
                       "CreateBEVFusionDet", "CreateCenterPointVoxel"):
            self.assertIn(symbol, index)

        # Source files make the SDK versus application/example distinction
        # visible at the call sites, not just in separate documentation.
        paths = (
            "examples/minimal_bevfusion_det/main.cpp",
            "examples/streaming_bevfusion_det/main.cpp",
            "examples/minimal_centerpoint/main.cpp",
            "examples/bevfusion_det/main.cpp",
            "examples/centerpoint_voxel/main.cpp",
            "examples/centerpoint_voxel/pcd_batch.cpp",
        )
        for path in paths:
            with self.subTest(path=path):
                source = self.read(path)
                for marker in ("[SDK API]", "[EXAMPLE ONLY]", "[APP INTEGRATION]"):
                    self.assertIn(marker, source)

        for path in ("examples/minimal_bevfusion_det/README.md",
                     "examples/streaming_bevfusion_det/README.md",
                     "examples/minimal_centerpoint/README.md",
                     "examples/bevfusion_det_support/README.md"):
            with self.subTest(readme=path):
                contents = self.read(path)
                self.assertIn("[SDK API]", contents)
                self.assertIn("[EXAMPLE ONLY]", contents)

        support = self.read("examples/bevfusion_det_support/prepared_frame.hpp")
        self.assertIn("not installed SDK API", support)
        self.assertIn("[EXAMPLE ONLY]", support)
        sdk = self.read("include/perception/bevfusion_det.hpp")
        # The example-only helpers must never be mistaken for public symbols.
        for helper in ("OwnedFrame", "LoadPreparedFrame", "LoadPreparedJobs",
                       "PrintDetections", "Require("):
            self.assertNotIn(helper, sdk)

    def test_deb_consumer_verifies_real_inference_and_library_origin(self):
        script = self.read("tests/installed_bevfusion_det_consumer.py")
        for field in ('"--deb"', '"--prefix"', '"--prepared-dir"',
                      '"--model-config"', "dpkg-deb", "PerceptionConfig.cmake",
                      '"ldd"', '"--cycles", "2"', "verification.json"):
            self.assertIn(field, script)
        config = self.read("cmake/PerceptionConfig.cmake.in")
        self.assertIn("This package does not contain the real BEVFusionDet backend",
                      config)


if __name__ == "__main__":
    unittest.main()
