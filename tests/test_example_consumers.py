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
