#!/usr/bin/env python3
"""CPU-only ELF/CPack regression; synthetic libraries, never inference."""
import hashlib
from itertools import product
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

MODULES = Path(__file__).resolve().parents[1] / 'cmake'


def run(*args, cwd=None, env=None, check=True):
    result = subprocess.run(args, cwd=cwd, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if check and result.returncode:
        raise AssertionError(result.stdout)
    return result


class DebSpconvTest(unittest.TestCase):
    def exercise(self, soname, bad_link=False, backends=(True, False, False),
                 unexpected_dependency=False):
        sparse = backends[0] or backends[1]
        vendor_link = sparse or unexpected_dependency
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / 'source'
            src.mkdir()
            shutil.copytree(MODULES, src / 'cmake')
            vendor = root / 'vendor'
            spconv = vendor / 'libspconv.so'
            if vendor_link:
                vendor.mkdir()
                (vendor / 'vendor.c').write_text('int fixture_value(void) { return 42; }\n')
                flags = [] if soname is None else ['-Wl,-soname,' + soname]
                run('cc', '-shared', '-fPIC', *flags, str(vendor / 'vendor.c'), '-o', str(spconv))
                original_hash = hashlib.sha256(spconv.read_bytes()).hexdigest()
                (src / 'sdk.c').write_text('extern int fixture_value(void);\nint sdk_value(void) { return fixture_value(); }\n')
            else:
                (src / 'sdk.c').write_text('int sdk_value(void) { return 42; }\n')
            (src / 'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.22)
project(Perception VERSION 0.3.0 LANGUAGES C)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(PERCEPTION_BUILD_MOCK OFF)
set(PERCEPTION_DEB_REVISION 1)
set(PERCEPTION_DEB_MAINTAINER "Fixture only")
add_library(perception SHARED sdk.c)
set_target_properties(perception PROPERTIES VERSION 0.3.0 SOVERSION 0)
if(PERCEPTION_ENABLE_CENTERPOINT_VOXEL OR PERCEPTION_ENABLE_BEVFUSION_DET OR FORCE_UNEXPECTED_DEPENDENCY)
    include(cmake/DebSpconvLink.cmake)
    if(FORCE_BAD_LINK)
        target_link_libraries(perception PRIVATE "-Wl,${SPCONV_LIBRARY}")
    else()
        target_link_libraries(perception PRIVATE perception_deb_spconv)
    endif()
endif()
install(TARGETS perception EXPORT PerceptionTargets LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
set(package_dir ${CMAKE_INSTALL_LIBDIR}/cmake/Perception)
install(EXPORT PerceptionTargets NAMESPACE Perception:: DESTINATION ${package_dir})
configure_package_config_file(cmake/PerceptionConfig.cmake.in ${PROJECT_BINARY_DIR}/PerceptionConfig.cmake INSTALL_DESTINATION ${package_dir})
install(FILES ${PROJECT_BINARY_DIR}/PerceptionConfig.cmake DESTINATION ${package_dir})
include(cmake/PerceptionDeb.cmake)
''')
            arch = run('uname', '-m').stdout.strip()
            build = root / 'build'
            components = ('CenterPointVoxel', 'BEVFusionDet', 'GRAE3DMOT')
            switches = ('CENTERPOINT_VOXEL', 'BEVFUSION_DET', 'GRAE_3DMOT')
            args = ['-DPERCEPTION_ENABLE_' + key + '=' + ('ON' if enabled else 'OFF')
                    for key, enabled in zip(switches, backends)]
            if vendor_link:
                args.append('-DSPCONV_LIBRARY=' + str(spconv))
            result = run('cmake', '-S', str(src), '-B', str(build),
                         '-DCMAKE_INSTALL_PREFIX=/usr',
                         '-DCMAKE_INSTALL_LIBDIR=lib/' + arch + '-linux-gnu',
                         '-DFORCE_BAD_LINK=' + ('ON' if bad_link else 'OFF'),
                         '-DFORCE_UNEXPECTED_DEPENDENCY=' + ('ON' if unexpected_dependency else 'OFF'),
                         *args, check=False)
            if soname == 'unexpected.so':
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('Unsupported libspconv SONAME', result.stdout)
                return
            self.assertEqual(result.returncode, 0, result.stdout)
            if vendor_link and soname is None:
                self.assertIn('no SONAME', result.stdout)
            run('cmake', '--build', str(build))
            result = run('cpack', '--config', str(build / 'CPackConfig.cmake'),
                         '-B', str(root / 'dist'), '-V', check=False)
            if bad_link:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('Packaged SDK must have DT_NEEDED libspconv.so', result.stdout)
                self.assertFalse(list((root / 'dist').glob('*.deb')))
                return
            if unexpected_dependency:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('unexpected detector dependency', result.stdout)
                self.assertFalse(list((root / 'dist').glob('*.deb')))
                return
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn('Verified packaged SDK DT_NEEDED', result.stdout)
            if sparse:
                self.assertEqual(hashlib.sha256(spconv.read_bytes()).hexdigest(), original_hash)
            deb, = (root / 'dist').glob('*.deb')
            self.assertEqual(run('dpkg-deb', '-f', str(deb), 'Version').stdout.strip(), '0.3.0-1')
            depends = run('dpkg-deb', '-f', str(deb), 'Depends').stdout
            self.assertIn('libyaml-cpp0.7', depends)
            self.assertEqual('libprotobuf23' in depends, sparse)
            extract = root / 'extract'
            run('dpkg-deb', '-x', str(deb), str(extract))
            libdir = extract / 'usr' / 'lib' / (arch + '-linux-gnu')
            packaged = libdir / 'perception-sdk' / 'libspconv.so'
            if sparse:
                self.assertEqual(hashlib.sha256(packaged.read_bytes()).hexdigest(), original_hash)
                # Ensure the original library path cannot be used.
                shutil.rmtree(vendor)
            else:
                self.assertFalse(packaged.exists())
            env = {k: v for k, v in os.environ.items() if k not in ('LD_LIBRARY_PATH', 'LD_PRELOAD')}
            ldd = run('ldd', '-r', str(libdir / 'libperception.so'), env=env).stdout
            if sparse:
                self.assertIn(str(packaged), ldd)
            else:
                for dependency in ('libspconv', 'libprotobuf', 'libnvinfer_plugin'):
                    self.assertNotIn(dependency, ldd)
            self.assertNotIn('not found', ldd)
            self.assertNotIn('undefined symbol', ldd)
            self.assertNotIn(str(vendor), ldd)

            # Use the real installed package-config template, not a source-tree target.
            consumer = root / 'consumer'
            consumer.mkdir()
            (consumer / 'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.22)
project(Consumer LANGUAGES NONE)
find_package(Perception CONFIG REQUIRED COMPONENTS ${REQUESTED_COMPONENTS})
if(NOT TARGET Perception::perception)
    message(FATAL_ERROR "Missing installed SDK target")
endif()
''')
            command = ['cmake', '-S', str(consumer),
                       '-DPerception_DIR=' + str(libdir / 'cmake/Perception')]
            enabled = [name for name, on in zip(components, backends) if on]
            run(*command, '-B', str(root / 'consumer-enabled'),
                '-DREQUESTED_COMPONENTS=' + ';'.join(enabled))
            for name, on in zip(components, backends):
                if not on:
                    result = run(*command, '-B', str(root / ('consumer-' + name)),
                                 '-DREQUESTED_COMPONENTS=' + name, check=False)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('does not contain the real', result.stdout)

    def test_all_real_backend_combinations(self):
        for backends in product((False, True), repeat=3):
            if any(backends):
                with self.subTest(backends=backends):
                    self.exercise('libspconv.so', backends=backends)

    def test_tracker_only_rejects_detector_dependency(self):
        self.exercise('libspconv.so', backends=(False, False, True),
                      unexpected_dependency=True)

    def test_without_soname(self):
        self.exercise(None)

    def test_unexpected_soname_rejected(self):
        self.exercise('unexpected.so')

    def test_absolute_needed_rejected(self):
        self.exercise(None, bad_link=True)


if __name__ == '__main__':
    unittest.main()
