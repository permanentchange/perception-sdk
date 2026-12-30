"""Exercise both installers with a CPU-only CMake fixture and fake SDK paths."""
from itertools import product
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SWITCHES = ("PERCEPTION_ENABLE_CENTERPOINT_VOXEL",
            "PERCEPTION_ENABLE_BEVFUSION_DET", "PERCEPTION_ENABLE_GRAE_3DMOT")
PLATFORMS = (("x86_64", "install_x86_64.sh", "89"),
             ("aarch64", "install_orin.sh", "87"))


def put(path, content="", executable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    if executable:
        path.chmod(0o755)


def fixture(root, arch, sparse, version=(10, 3)):
    source = root / "source"
    put(source / "CMakeLists.txt", '''cmake_minimum_required(VERSION 3.22)
project(InstallerFixture VERSION 0.3.0 LANGUAGES NONE)
file(WRITE "${CMAKE_BINARY_DIR}/fixture.txt" "CPU fixture only\\n")
install(FILES "${CMAKE_BINARY_DIR}/fixture.txt" DESTINATION share/installer-fixture)
if(PERCEPTION_ENABLE_DEB)
    set(CPACK_GENERATOR DEB)
    set(CPACK_PACKAGE_NAME perception-installer-fixture)
    set(CPACK_PACKAGE_CONTACT "CPU fixture only")
    set(CPACK_PACKAGING_INSTALL_PREFIX /usr)
    include(CPack)
endif()
''')
    for name in ("CenterPoint", "BEVFusionDet", "GRAE3DMOT", "GRAEKF"):
        put(source / "cmake" / (name + ".cmake"))
    cuda, trt, spconv, pb = (root / name for name in ("cuda", "trt", "spconv", "protobuf"))
    put(cuda / "include/cuda_runtime_api.h")
    put(trt / "include/NvInfer.h")
    put(trt / "include/NvInferVersion.h",
        f"#define NV_TENSORRT_MAJOR {version[0]}\n#define NV_TENSORRT_MINOR {version[1]}\n")
    put(trt / "lib/libnvinfer.so")
    if sparse:
        put(cuda / "bin/nvcc", "#!/bin/sh\necho 'fixture nvcc'\n", True)
        put(cuda / "include/cuda_runtime.h")
        put(trt / "lib/libnvinfer_plugin.so")
        for path in ("include/spconv/engine.hpp", "include/spconv/tensor.hpp",
                     "parser/onnx-parser.cpp", "parser/onnx-parser.hpp",
                     "parser/onnx/onnx-ml.proto", "parser/onnx/onnx-operators-ml.proto",
                     "lib/libspconv.so"):
            put(spconv / path)
        put(pb / "include/google/protobuf/stubs/common.h", "#define GOOGLE_PROTOBUF_VERSION 3021012\n")
        put(pb / "bin/protoc", "#!/bin/sh\necho 'libprotoc 3.21.12'\n", True)
        put(pb / "lib/libprotobuf.so")
    # Only uname is substituted, to exercise the platform selection on CPU CI.
    # The installer still invokes the actual host CMake/CPack.
    put(root / "bin/uname", f"#!/bin/sh\necho {arch}\n", True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("PERCEPTION_") and k not in ("BUILD_TESTING", "GPU_ARCH")}
    env.update(PERCEPTION_ENABLE_GRAE_KF="OFF", PERCEPTION_ENABLE_CV_PREDICTOR="OFF", HOME=str(root), PATH=str(root / "bin") + ":" + os.defpath,
               SDK_ROOT=str(source), CUDA_ROOT=str(cuda), TRT_ROOT=str(trt),
               TRT_INCLUDE=str(trt / "include"), TRT_LIB=str(trt / "lib"),
               SPCONV_ROOT=str(spconv), SPCONV_LIBRARY=str(spconv / "lib/libspconv.so"),
               PB_HEADERS=str(pb / "include"), PB_LIB=str(pb / "lib/libprotobuf.so"),
               PROTOC=str(pb / "bin/protoc"), BUILD_DIR=str(root / "build"),
               INSTALL_PREFIX=str(root / "install"), DIST_DIR=str(root / "dist"),
               DEB_REVISION="1", DEB_MAINTAINER="CPU fixture", JOBS="2")
    return env


def select(env, backends):
    env.update({key: "ON" if enabled else "OFF" for key, enabled in zip(SWITCHES, backends)})


def invoke(script, env, *args):
    return subprocess.run(["bash", str(ROOT / script), *args], env=env,
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def cache(path):
    return dict((line.split(":", 1)[0], line.split("=", 1)[1])
                for line in path.read_text().splitlines()
                if not line.startswith(("#", "//")) and ":" in line and "=" in line)


class InstallerTest(unittest.TestCase):
    def test_all_combinations_on_both_entrypoints(self):
        for arch, script, gpu in PLATFORMS:
            for backends in product((False, True), repeat=3):
                if not any(backends):
                    continue
                with self.subTest(platform=arch, backends=backends), tempfile.TemporaryDirectory() as d:
                    root = Path(d)
                    sparse = backends[0] or backends[1]
                    env = fixture(root, arch, sparse)
                    select(env, backends)
                    env.update(BUILD_TESTING="off", PERCEPTION_BUILD_EXAMPLES="off")
                    result = invoke(script, env, "--check-only")
                    self.assertEqual(result.returncode, 0, result.stdout)
                    for path in ("build", "install", "dist"):
                        self.assertFalse((root / path).exists())
                    result = invoke(script, env)
                    self.assertEqual(result.returncode, 0, result.stdout)
                    values = cache(root / "build/CMakeCache.txt")
                    for key, enabled in zip(SWITCHES, backends):
                        self.assertEqual(values[key], "ON" if enabled else "OFF")
                    for key in ("BUILD_TESTING", "PERCEPTION_BUILD_EXAMPLES", "PERCEPTION_ENABLE_DEB"):
                        self.assertEqual(values[key], "OFF")
                    for key in ("CMAKE_CUDA_COMPILER", "CMAKE_CUDA_ARCHITECTURES",
                                "SPCONV_LIBRARY", "Protobuf_PROTOC_EXECUTABLE",
                                "TENSORRT_PLUGIN_LIBRARY"):
                        self.assertEqual(key in values, sparse, key)
                    if sparse:
                        self.assertEqual(values["CMAKE_CUDA_ARCHITECTURES"], gpu)
                    self.assertEqual((root / "build/protobuf-include").exists(), sparse)
                    self.assertTrue((root / "install/share/installer-fixture/fixture.txt").is_file())
                    runtime = (root / "install/env.sh").read_text()
                    self.assertEqual(str(root / "spconv/lib") in runtime, sparse)
                    self.assertEqual(str(root / "protobuf/lib") in runtime, sparse)

    def test_default_selection_enables_all_real_algorithms(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            env = fixture(root, "x86_64", True)
            env.pop("PERCEPTION_ENABLE_CV_PREDICTOR")
            env.pop("PERCEPTION_ENABLE_GRAE_KF")
            result = invoke("install_x86_64.sh", env)
            self.assertEqual(result.returncode, 0, result.stdout)
            values = cache(root / "build/CMakeCache.txt")
            self.assertEqual([values[k] for k in SWITCHES], ["ON", "ON", "ON"])
            self.assertEqual(values["PERCEPTION_ENABLE_GRAE_KF"], "ON")
            self.assertEqual(values["PERCEPTION_ENABLE_CV_PREDICTOR"], "ON")
            self.assertEqual(values["BUILD_TESTING"], "ON")
            self.assertEqual(values["PERCEPTION_BUILD_EXAMPLES"], "ON")

    def test_kf_only_without_native_tracker_or_detector_dependencies(self):
        for arch, script, _ in PLATFORMS:
            with self.subTest(platform=arch), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                env = fixture(root, arch, False)
                select(env, (False, False, False))
                env.update(PERCEPTION_ENABLE_GRAE_KF="ON", BUILD_TESTING="OFF", PERCEPTION_BUILD_EXAMPLES="OFF")
                result = invoke(script, env)
                self.assertEqual(result.returncode, 0, result.stdout)
                values = cache(root / "build/CMakeCache.txt")
                self.assertEqual(values["PERCEPTION_ENABLE_GRAE_KF"], "ON")
                self.assertEqual(values["PERCEPTION_ENABLE_GRAE_3DMOT"], "OFF")
                for key in ("CMAKE_CUDA_COMPILER", "CMAKE_CUDA_ARCHITECTURES",
                            "SPCONV_LIBRARY", "Protobuf_PROTOC_EXECUTABLE", "TENSORRT_PLUGIN_LIBRARY"):
                    self.assertNotIn(key, values)
                runtime = (root / "install/env.sh").read_text()
                self.assertNotIn(str(root / "spconv/lib"), runtime)
                self.assertNotIn(str(root / "protobuf/lib"), runtime)

    def test_cv_only_installs_without_gpu_assets(self):
        for arch, script, _ in PLATFORMS:
            with self.subTest(platform=arch), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                env = fixture(root, arch, False)
                select(env, (False, False, False))
                env.update(PERCEPTION_ENABLE_CV_PREDICTOR="ON", BUILD_TESTING="OFF", PERCEPTION_BUILD_EXAMPLES="OFF")
                import shutil
                shutil.rmtree(root / "cuda")
                shutil.rmtree(root / "trt")
                result = invoke(script, env)
                self.assertEqual(result.returncode, 0, result.stdout)
                values = cache(root / "build/CMakeCache.txt")
                for key in ("CUDAToolkit_ROOT", "TENSORRT_INCLUDE_DIR", "TENSORRT_LIBRARY", "SPCONV_LIBRARY"):
                    self.assertNotIn(key, values)
                runtime = (root / "install/env.sh").read_text()
                self.assertNotIn(str(root / "cuda"), runtime)
                self.assertNotIn(str(root / "trt"), runtime)

    def test_tracker_only_package_stages_without_install(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            env = fixture(root, "x86_64", False)
            select(env, (False, False, True))
            env.update(BUILD_TESTING="OFF", PERCEPTION_BUILD_EXAMPLES="OFF")
            result = invoke("install_x86_64.sh", env, "--package")
            self.assertEqual(result.returncode, 0, result.stdout)
            values = cache(root / "build/CMakeCache.txt")
            self.assertEqual(values["PERCEPTION_ENABLE_DEB"], "ON")
            self.assertEqual(values["CMAKE_INSTALL_PREFIX"], "/usr")
            self.assertEqual(values["CMAKE_INSTALL_LIBDIR"], "lib/x86_64-linux-gnu")
            self.assertFalse((root / "install").exists())
            self.assertEqual(len(list((root / "dist").glob("*.deb"))), 1)

    def test_invalid_selections_and_missing_dependencies_fail_before_build(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            env = fixture(root, "x86_64", False)
            select(env, (False, False, False))
            result = invoke("install_x86_64.sh", env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("At least one real backend", result.stdout)
            env[SWITCHES[2]] = "invalid"
            result = invoke("install_x86_64.sh", env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(SWITCHES[2] + " must be ON or OFF", result.stdout)
            select(env, (True, False, True))
            result = invoke("install_x86_64.sh", env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(str(root / "cuda/bin/nvcc"), result.stdout)
            self.assertIn(str(root / "spconv/lib/libspconv.so"), result.stdout)
            self.assertFalse((root / "build").exists())

    def test_tensorrt_minimum_applies_to_bev_and_grae_not_centerpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            env = fixture(root, "x86_64", True, version=(8, 6))
            for backends in ((True, False, False), (False, True, False), (False, False, True)):
                with self.subTest(backends=backends):
                    select(env, backends)
                    result = invoke("install_x86_64.sh", env, "--check-only")
                    if backends[0]:
                        self.assertEqual(result.returncode, 0, result.stdout)
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("require TensorRT 10.3", result.stdout)
            self.assertFalse((root / "build").exists())


if __name__ == "__main__":
    unittest.main()
