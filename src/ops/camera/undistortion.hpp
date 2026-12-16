#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace perception::camera {

// OpenCV fisheye source camera. Intrinsic order is fx, fy, cx, cy.
struct FisheyeCalibration {
    std::uint32_t source_width{0};
    std::uint32_t source_height{0};
    std::array<double, 4> intrinsic{};
    std::array<double, 4> coefficients{};
};

// Model-facing rectified pinhole camera. Intrinsic order is fx, fy, cx, cy.
struct PinholeCalibration {
    std::uint32_t width{0};
    std::uint32_t height{0};
    std::array<double, 4> intrinsic{};
};

// Region in the full rectified image that the model preprocessing consumes.
struct ImageRegion {
    std::uint32_t left{0};
    std::uint32_t top{0};
    std::uint32_t width{0};
    std::uint32_t height{0};
};

// Immutable inverse map. map_x/map_y address the original fisheye image;
// output coordinates are local to the requested rectified ROI.
struct RemapPlan {
    std::uint32_t source_width{0};
    std::uint32_t source_height{0};
    std::uint32_t output_width{0};
    std::uint32_t output_height{0};
    std::uint32_t roi_left{0};
    std::uint32_t roi_top{0};
    std::array<std::uint8_t, 3> border_rgb{};
    std::vector<float> map_x;
    std::vector<float> map_y;
};

// Builds the same inverse fisheye projection used by
// cv::fisheye::initUndistortRectifyMap with R=identity and P=K_rectified.
// Coordinates are stored as Float32, as with CV_32FC1 maps.
RemapPlan BuildOpenCVFisheyeRemapPlan(
    const FisheyeCalibration& source,
    const PinholeCalibration& rectified,
    const ImageRegion& region,
    const std::array<std::uint8_t, 3>& border_rgb = {});

// OpenCV fisheye estimateNewCameraMatrixForUndistortRectify, identity R.
PinholeCalibration EstimateFisheyePinhole(const FisheyeCalibration&,std::uint32_t width,
                                          std::uint32_t height,double balance,double fov_scale);
std::array<double,2> FisheyeSourcePixel(const FisheyeCalibration&,const PinholeCalibration&,double x,double y);

// CPU reference for OpenCV INTER_LINEAR/BORDER_CONSTANT semantics. The
// interpolation fractions are quantized to OpenCV's 1/32 table and use the
// same 15-bit coefficient accumulation as the UInt8 remap path.
void RemapRGB8Reference(
    const std::uint8_t* source,
    std::size_t source_stride_bytes,
    const RemapPlan& plan,
    std::uint8_t* output,
    std::size_t output_stride_bytes);

}  // namespace perception::camera
