"""Static module-boundary checks; no CUDA, TensorRT or model assets needed."""
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ArchitectureBoundaryTest(unittest.TestCase):
    def read(self, path: str) -> str:
        return (ROOT / path).read_text(encoding="utf-8")

    def test_common_gpu_resources_are_private_and_shared(self) -> None:
        common = self.read("src/common/cuda.hpp")
        for symbol in ("namespace perception::gpu", "CudaFailure", "DeviceScope",
                       "DeviceBytes", "PinnedBytes", "PERCEPTION_CUDA"):
            self.assertIn(symbol, common)
        center = self.read("src/algorithms/centerpoint_voxel/gpu.hpp")
        self.assertIn('#include "common/cuda.hpp"', center)
        self.assertIn("using ::perception::gpu::DeviceBytes", center)

    def test_scan_and_stable_compact_are_private_shared_primitives(self) -> None:
        scan = self.read("src/ops/cuda/scan.cu")
        compact = self.read("src/ops/cuda/stable_compact.cuh")
        self.assertIn("cub::DeviceScan::InclusiveSum", scan)
        self.assertIn("namespace perception::gpu::ops", compact)
        self.assertIn("StableCompactSlot", compact)
        for name in ("voxelize.cpp", "sparse_depth.cpp"):
            impl = self.read("src/algorithms/bevfusion_det/" + name)
            self.assertIn('#include "ops/cuda/scan.hpp"', impl)
            self.assertIn("gpu::ops::InclusiveSumI32(", impl)
            self.assertNotIn("pointops::Scan(", impl)
        for name in ("voxelize.cu", "sparse_depth.cu"):
            impl = self.read("src/algorithms/bevfusion_det/" + name)
            self.assertIn('#include "ops/cuda/stable_compact.cuh"', impl)
            self.assertIn("gpu::ops::StableCompactSlot(", impl)
        cmake = self.read("cmake/BEVFusionDet.cmake")
        self.assertIn("CudaOps.cmake", cmake)
        self.assertIn("$<TARGET_OBJECTS:perception_cuda_ops>", cmake)

    def test_algorithm_sources_do_not_include_other_algorithm_gpu_impl(self) -> None:
        root = ROOT / "src" / "algorithms" / "bevfusion_det"
        for path in root.iterdir():
            if path.suffix not in (".cpp", ".hpp", ".cu"):
                continue
            with self.subTest(path=path.name):
                contents = path.read_text(encoding="utf-8")
                self.assertNotIn("algorithms/centerpoint_voxel/", contents)
                self.assertNotIn("centerpoint::DeviceBytes", contents)
                self.assertNotIn("centerpoint::CudaFailure", contents)

    def test_tensor_engine_and_probe_are_separate_from_runtime(self) -> None:
        runtime = self.read("src/algorithms/bevfusion_det/runtime.cpp")
        self.assertNotIn("class Engine {", runtime)
        self.assertNotIn("int ProbeModules(", runtime)
        self.assertIn('#include "engine.hpp"', runtime)
        self.assertIn("int ProbeModules(", self.read("src/algorithms/bevfusion_det/module_probe.cpp"))
        cmake = self.read("cmake/BEVFusionDet.cmake")
        self.assertIn("src/algorithms/bevfusion_det/engine.cpp", cmake)
        self.assertIn("src/algorithms/bevfusion_det/module_probe.cpp", cmake)

    def test_grae_is_private_and_independent(self) -> None:
        for path in (ROOT / "src/algorithms/grae_3dmot").iterdir():
            if path.suffix not in (".hpp", ".cpp"):
                continue
            contents = path.read_text(encoding="utf-8")
            for other in ("centerpoint_voxel/", "bevfusion_det/", "src/mock/"):
                self.assertNotIn(other, contents)
        for path in (ROOT / "include/perception").rglob("*.hpp"):
            contents = path.read_text(encoding="utf-8")
            for vendor in ("NvInfer", "cuda_runtime", "yaml-cpp"):
                self.assertNotIn(vendor, contents)
        engine = self.read("src/algorithms/grae_3dmot/engine.cpp")
        for call in ("enqueueV3", "getProfileShape", "getTensorIOMode", "getTensorDataType"):
            self.assertIn(call, engine)
        self.assertIn('#include "common/cuda.hpp"', self.read("src/algorithms/grae_3dmot/engine.hpp"))
        cmake = self.read("cmake/GRAE3DMOT.cmake")
        self.assertIn("GpuRuntimeDependencies.cmake", cmake)
        for dependency in ("spconv", "protobuf", "Protobuf", "CenterPoint.cmake", "BEVFusionDet.cmake"):
            self.assertNotIn(dependency, cmake)
        common = self.read("cmake/GpuRuntimeDependencies.cmake")
        for dependency in ("spconv", "Protobuf", "enable_language(CUDA)"):
            self.assertNotIn(dependency, common)

    def test_grae_geometry_features_are_cpu_only(self) -> None:
        for name in ("geometry.hpp", "geometry.cpp", "features.hpp", "features.cpp"):
            contents = self.read("src/algorithms/grae_3dmot/" + name)
            for dependency in ("NvInfer", "cuda_runtime", "yaml-cpp", "Eigen", '"engine.hpp"'):
                self.assertNotIn(dependency, contents)
        for name in ("engine.hpp", "engine.cpp"):
            contents = self.read("src/algorithms/grae_3dmot/" + name)
            self.assertNotIn('"geometry.hpp"', contents)
            self.assertNotIn('"features.hpp"', contents)
            self.assertNotIn("DetectionResult", contents)
        root = self.read("CMakeLists.txt")
        self.assertIn("add_test(NAME grae_features", root)
        self.assertIn("$<TARGET_OBJECTS:grae_3dmot_cpu>", self.read("cmake/GRAE3DMOT.cmake"))

    def test_grae_tracking_logic_stays_outside_runtime(self) -> None:
        for name in ("assignment", "association", "track_manager"):
            for suffix in ("hpp", "cpp"):
                source = self.read(f"src/algorithms/grae_3dmot/{name}.{suffix}")
                for vendor in ("NvInfer", "cuda_runtime", "yaml-cpp", '"engine.hpp"', '"pipeline.hpp"'):
                    self.assertNotIn(vendor, source)
        for name in ("engine", "runtime"):
            for suffix in ("hpp", "cpp"):
                source = self.read(f"src/algorithms/grae_3dmot/{name}.{suffix}")
                for business in ("TrackManager", "ITracker", "TrackingResult", '"association.hpp"', '"track_manager.hpp"'):
                    self.assertNotIn(business, source)
        self.assertIn('"runtime.hpp"', self.read("src/algorithms/grae_3dmot/features.hpp"))
        self.assertIn("add_test(NAME grae_tracking ", self.read("CMakeLists.txt"))
        self.assertIn("src/algorithms/grae_3dmot/pipeline.cpp", self.read("cmake/GRAE3DMOT.cmake"))

    def test_single_backend_deb_is_not_centerpoint_only(self) -> None:
        root_cmake = self.read("CMakeLists.txt")
        deb_cmake = self.read("cmake/PerceptionDeb.cmake")
        for content in (root_cmake, deb_cmake):
            self.assertIn("NOT PERCEPTION_ENABLE_CENTERPOINT_VOXEL AND NOT PERCEPTION_ENABLE_BEVFUSION_DET", content)
        self.assertIn("include_guard(GLOBAL)", self.read("cmake/DebSpconvLink.cmake"))
        for script in ("install_orin.sh", "install_x86_64.sh"):
            text = self.read(script)
            self.assertIn('PERCEPTION_ENABLE_CENTERPOINT_VOXEL="${PERCEPTION_ENABLE_CENTERPOINT_VOXEL:-ON}"', text)
            self.assertIn('-DPERCEPTION_ENABLE_CENTERPOINT_VOXEL="$PERCEPTION_ENABLE_CENTERPOINT_VOXEL"', text)


if __name__ == "__main__":
    unittest.main()
