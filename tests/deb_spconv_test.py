#!/usr/bin/env python3
"""CPU-only ELF/CPack regression; synthetic libraries, never inference."""
import hashlib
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
    def exercise(self, soname, bad_link=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / 'source'
            src.mkdir()
            shutil.copytree(MODULES, src / 'cmake')
            vendor = root / 'vendor'
            vendor.mkdir()
            spconv = vendor / 'libspconv.so'
            (vendor / 'vendor.c').write_text('int fixture_value(void) { return 42; }\n')
            flags = [] if soname is None else ['-Wl,-soname,' + soname]
            run('cc', '-shared', '-fPIC', *flags, str(vendor / 'vendor.c'), '-o', str(spconv))
            original_hash = hashlib.sha256(spconv.read_bytes()).hexdigest()
            (src / 'sdk.c').write_text('extern int fixture_value(void);\nint sdk_value(void) { return fixture_value(); }\n')
            (src / 'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.22)
project(Perception VERSION 0.2.0 LANGUAGES C)
include(GNUInstallDirs)
set(PERCEPTION_ENABLE_CENTERPOINT_VOXEL ON)
set(PERCEPTION_BUILD_MOCK OFF)
set(PERCEPTION_DEB_REVISION 1)
set(PERCEPTION_DEB_MAINTAINER "Fixture only")
include(cmake/DebSpconvLink.cmake)
add_library(perception SHARED sdk.c)
set_target_properties(perception PROPERTIES VERSION 0.2.0 SOVERSION 0)
if(FORCE_BAD_LINK)
    target_link_libraries(perception PRIVATE "-Wl,${SPCONV_LIBRARY}")
else()
    target_link_libraries(perception PRIVATE perception_deb_spconv)
endif()
install(TARGETS perception LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
include(cmake/PerceptionDeb.cmake)
''')
            arch = run('uname', '-m').stdout.strip()
            build = root / 'build'
            result = run('cmake', '-S', str(src), '-B', str(build),
                         '-DCMAKE_INSTALL_PREFIX=/usr',
                         '-DCMAKE_INSTALL_LIBDIR=lib/' + arch + '-linux-gnu',
                         '-DSPCONV_LIBRARY=' + str(spconv),
                         '-DFORCE_BAD_LINK=' + ('ON' if bad_link else 'OFF'), check=False)
            if soname == 'unexpected.so':
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('Unsupported libspconv SONAME', result.stdout)
                return
            self.assertEqual(result.returncode, 0, result.stdout)
            if soname is None:
                self.assertIn('no SONAME', result.stdout)
            run('cmake', '--build', str(build))
            result = run('cpack', '--config', str(build / 'CPackConfig.cmake'),
                         '-B', str(root / 'dist'), '-V', check=False)
            if bad_link:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('Packaged SDK must have DT_NEEDED libspconv.so', result.stdout)
                self.assertFalse(list((root / 'dist').glob('*.deb')))
                return
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn('Verified packaged SDK DT_NEEDED', result.stdout)
            self.assertEqual(hashlib.sha256(spconv.read_bytes()).hexdigest(), original_hash)
            deb, = (root / 'dist').glob('*.deb')
            self.assertEqual(run('dpkg-deb', '-f', str(deb), 'Version').stdout.strip(), '0.2.0-1')
            extract = root / 'extract'
            run('dpkg-deb', '-x', str(deb), str(extract))
            libdir = extract / 'usr' / 'lib' / (arch + '-linux-gnu')
            packaged = libdir / 'perception-sdk' / 'libspconv.so'
            self.assertEqual(hashlib.sha256(packaged.read_bytes()).hexdigest(), original_hash)
            # Ensure the original library path cannot be used.
            shutil.rmtree(vendor)
            env = {k: v for k, v in os.environ.items() if k not in ('LD_LIBRARY_PATH', 'LD_PRELOAD')}
            ldd = run('ldd', '-r', str(libdir / 'libperception.so'), env=env).stdout
            self.assertIn(str(packaged), ldd)
            self.assertNotIn('not found', ldd)
            self.assertNotIn('undefined symbol', ldd)
            self.assertNotIn(str(vendor), ldd)

    def test_with_soname(self):
        self.exercise('libspconv.so')

    def test_without_soname(self):
        self.exercise(None)

    def test_unexpected_soname_rejected(self):
        self.exercise('unexpected.so')

    def test_absolute_needed_rejected(self):
        self.exercise(None, bad_link=True)


if __name__ == '__main__':
    unittest.main()
