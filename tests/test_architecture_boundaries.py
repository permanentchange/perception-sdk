"""Module dependency and real CMake target checks; no GPU/model assets required."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"\n]+)[>"]', re.MULTILINE)
GPU = re.compile(r'NvInfer|cuda(?:_runtime|\.h)|yaml-cpp|spconv')


def dependencies(start):
    """Follow repository includes, regardless of relative versus src-root spelling."""
    pending, visited, imports = [start], set(), set()
    while pending:
        path = pending.pop().resolve()
        if path in visited:
            continue
        visited.add(path)
        for name in INCLUDE.findall(path.read_text(encoding="utf-8")):
            imports.add(name)
            for base in (path.parent, ROOT / "src", ROOT / "include", ROOT):
                candidate = base / name
                if candidate.is_file():
                    pending.append(candidate)
                    break
    return visited, imports


class ArchitectureBoundaryTest(unittest.TestCase):
    def test_public_headers_do_not_import_private_or_vendor_code(self):
        for path in (ROOT / "include/perception").rglob("*.hpp"):
            files, imports = dependencies(path)
            self.assertFalse(any(GPU.search(name) for name in imports), path)
            self.assertFalse(any(ROOT / "src" in file.parents for file in files), path)

    def test_algorithms_do_not_import_each_others_implementation(self):
        algorithms = ROOT / "src/algorithms"
        for module in algorithms.iterdir():
            if not module.is_dir():
                continue
            for path in module.rglob("*"):
                if path.suffix not in (".cpp", ".hpp", ".cu", ".cuh"):
                    continue
                files, _ = dependencies(path)
                for file in files:
                    if algorithms in file.parents:
                        self.assertIn(module, file.parents, (path, file))
                    self.assertNotIn(ROOT / "src/mock", file.parents, path)

    def test_shared_cuda_resources_and_primitives_remain_shared(self):
        for name in ("centerpoint_voxel/gpu.hpp", "bevfusion_det/engine.hpp"):
            files, _ = dependencies(ROOT / "src/algorithms" / name)
            self.assertIn(ROOT / "src/common/cuda.hpp", files)
        files, _ = dependencies(ROOT / "src/models/grae/engine.hpp")
        self.assertIn(ROOT / "src/common/cuda.hpp", files)
        for name in ("voxelize", "sparse_depth"):
            files, _ = dependencies(ROOT / f"src/algorithms/bevfusion_det/{name}.cpp")
            self.assertIn(ROOT / "src/ops/cuda/scan.hpp", files)
            files, _ = dependencies(ROOT / f"src/algorithms/bevfusion_det/{name}.cu")
            self.assertIn(ROOT / "src/ops/cuda/stable_compact.cuh", files)

    def test_camera_geometry_is_cpu_only_and_remap_is_bev_specific(self):
        files, imports = dependencies(ROOT / "src/ops/camera/undistortion.cpp")
        self.assertFalse(any(GPU.search(item) for item in imports))
        self.assertFalse(any("cuda" in file.name.lower() for file in files))
        preprocess = (ROOT / "cmake/BEVFusionDet.cmake").read_text()
        self.assertIn("src/algorithms/bevfusion_det/image_preprocess.cu", preprocess)
        root = (ROOT / "CMakeLists.txt").read_text()
        self.assertIn("PERCEPTION_ENABLE_BEVFUSION_DET", root)

    def test_cpu_modules_have_no_gpu_execution_dependency(self):
        modules = {"grae_3dmot": ("association", "track_manager"),
                   "bevfusion_det": ("ops", "static_plan"), "centerpoint_voxel": ("core",)}
        for module, names in modules.items():
            for name in names:
                for suffix in ("hpp", "cpp"):
                    path = ROOT / f"src/algorithms/{module}/{name}.{suffix}"
                    files, imports = dependencies(path)
                    self.assertFalse(any(GPU.search(item) for item in imports), path)
                    self.assertFalse(any(file.name in ("engine.hpp", "pipeline.hpp") for file in files), path)

    def test_grae_runtime_has_no_tracking_business_logic(self):
        for name in ("engine", "runtime"):
            for suffix in ("hpp", "cpp"):
                path = ROOT / f"src/models/grae/{name}.{suffix}"
                source = path.read_text()
                for business in ("TrackManager", "ITracker", "TrackingResult", "DetectionResult"):
                    self.assertNotRegex(source, r'\b' + business + r'\b')
                files, _ = dependencies(path)
                self.assertFalse(any(file.stem in ("association", "track_manager", "pipeline") for file in files))

    def test_examples_only_import_public_sdk_implementation(self):
        for path in (ROOT / "examples").rglob("*"):
            if path.suffix not in (".cpp", ".hpp"):
                continue
            files, imports = dependencies(path)
            self.assertFalse(any(ROOT / "src" in file.parents for file in files), path)
            self.assertFalse(any("NvInfer" in name or "spconv" in name for name in imports), path)

    def test_grae_family_model_has_no_tracker_policy_dependency(self):
        for path in (ROOT / "src/models/grae").rglob("*"):
            if path.suffix not in (".hpp", ".cpp"):
                continue
            files, _ = dependencies(path)
            self.assertFalse(any(ROOT / "src/algorithms" in file.parents for file in files), path)

    def test_grae_build_dependencies_exclude_detector_components(self):
        pending, seen = [ROOT / "cmake/GRAE3DMOT.cmake"], set()
        while pending:
            path = pending.pop().resolve()
            if path in seen:
                continue
            seen.add(path)
            source = path.read_text()
            self.assertNotRegex(source, r'(?i)spconv|protobuf|CenterPoint\.cmake|BEVFusionDet\.cmake')
            self.assertNotRegex(source, r'enable_language\s*\(\s*CUDA')
            for name in re.findall(r'include\(([^)]+)\)', source):
                name = name.strip('"').replace('${CMAKE_CURRENT_LIST_DIR}', str(path.parent))
                candidate = ROOT / name
                if candidate.is_file():
                    pending.append(candidate)

    @unittest.skipUnless(shutil.which("cmake"), "CMake unavailable")
    def test_production_cpu_targets_and_dependencies(self):
        # Inspect the generated target graph rather than matching CMake spelling
        # or requiring a test declaration to live in the root CMakeLists.txt.
        with tempfile.TemporaryDirectory() as directory:
            for mock in (False, True):
                build = Path(directory) / str(mock)
                query = build / ".cmake/api/v1/query"
                query.mkdir(parents=True)
                (query / "codemodel-v2").touch()
                command = ["cmake", "-S", str(ROOT), "-B", str(build),
                           "-DBUILD_TESTING=OFF", "-DPERCEPTION_BUILD_EXAMPLES=OFF",
                           "-DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF",
                           "-DPERCEPTION_ENABLE_BEVFUSION_DET=OFF", "-DPERCEPTION_ENABLE_GRAE_3DMOT=OFF", "-DPERCEPTION_ENABLE_GRAE_KF=OFF", "-DPERCEPTION_ENABLE_CV_PREDICTOR=OFF",
                           "-DPERCEPTION_BUILD_MOCK=" + ("ON" if mock else "OFF")]
                for package in ("CUDAToolkit", "Protobuf", "Python3", "JPEG", "Eigen3", "yaml-cpp"):
                    command.append(f"-DCMAKE_DISABLE_FIND_PACKAGE_{package}=ON")
                result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self.assertEqual(result.returncode, 0, result.stdout)
                reply = build / ".cmake/api/v1/reply"
                model = json.loads(next(reply.glob("codemodel-v2-*.json")).read_text())
                targets = {target["name"] for target in model["configurations"][0]["targets"]}
                expected = {"perception", "perception_profiling", "perception_sdk_version"}
                if mock:
                    expected.add("centerpoint_core")  # the Mock implementation actually uses it
                self.assertEqual(targets, expected)

    @unittest.skipUnless(shutil.which("cmake"), "CMake unavailable")
    def test_deb_rejects_packages_without_a_real_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            for mock in (False, True):
                result = subprocess.run(["cmake", "-S", str(ROOT), "-B", str(Path(directory) / str(mock)),
                    "-DPERCEPTION_ENABLE_CENTERPOINT_VOXEL=OFF", "-DPERCEPTION_ENABLE_BEVFUSION_DET=OFF",
                    "-DPERCEPTION_ENABLE_GRAE_3DMOT=OFF", "-DPERCEPTION_ENABLE_GRAE_KF=OFF", "-DPERCEPTION_ENABLE_CV_PREDICTOR=OFF", "-DPERCEPTION_ENABLE_DEB=ON",
                    "-DPERCEPTION_BUILD_MOCK=" + ("ON" if mock else "OFF")],
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("DEB packaging requires at least one real backend", result.stdout)


if __name__ == "__main__":
    unittest.main()
