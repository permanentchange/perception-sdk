#include "ops/camera/undistortion.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)

namespace {
using perception::camera::FisheyeCalibration;
using perception::camera::ImageRegion;
using perception::camera::PinholeCalibration;
using perception::camera::RemapPlan;

bool Near(double a, double b, double tolerance = 1e-4) {
    return std::abs(a - b) <= tolerance;
}

template <class F>
void MustReject(F&& work) {
    bool rejected = false;
    try {
        work();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    CHECK(rejected);
}

void IdentityAndBorderReference() {
    RemapPlan identity;
    identity.source_width = 5;
    identity.source_height = 4;
    identity.output_width = 5;
    identity.output_height = 4;
    identity.border_rgb = {3, 5, 7};
    identity.map_x.resize(20);
    identity.map_y.resize(20);

    std::vector<std::uint8_t> source(4 * 19, 0);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 5; ++x) {
            for (int c = 0; c < 3; ++c) {
                source[static_cast<std::size_t>(y) * 19 + x * 3 + c] =
                    static_cast<std::uint8_t>(y * 31 + x * 7 + c);
            }
            const auto index = static_cast<std::size_t>(y) * 5 + x;
            identity.map_x[index] = static_cast<float>(x);
            identity.map_y[index] = static_cast<float>(y);
        }
    }

    std::vector<std::uint8_t> output(4 * 17, 0xee);
    perception::camera::RemapRGB8Reference(
        source.data(), 19, identity, output.data(), 17);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 5 * 3; ++x) {
            CHECK(output[static_cast<std::size_t>(y) * 17 + x] ==
                  source[static_cast<std::size_t>(y) * 19 + x]);
        }
    }

    RemapPlan boundary;
    boundary.source_width = 5;
    boundary.source_height = 1;
    boundary.output_width = 1;
    boundary.output_height = 1;
    boundary.border_rgb = {0, 0, 0};
    boundary.map_x = {-0.5f};
    boundary.map_y = {0.0f};
    std::vector<std::uint8_t> row{100, 100, 100, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<std::uint8_t> pixel(3);
    perception::camera::RemapRGB8Reference(
        row.data(), 15, boundary, pixel.data(), 3);
    CHECK(pixel[0] == 50 && pixel[1] == 50 && pixel[2] == 50);
}

void FisheyeMapAndValidation() {
    FisheyeCalibration source;
    source.source_width = 640;
    source.source_height = 360;
    source.intrinsic = {
        175.46810733666666, 174.34818774333333,
        319.2322813233333, 183.08219648};
    source.coefficients = {
        0.08312177, 0.00255294, -0.0186778, 0.00443242};

    PinholeCalibration rectified;
    rectified.width = 640;
    rectified.height = 360;
    rectified.intrinsic = {220.0, 220.0, 320.0, 180.0};

    const ImageRegion roi{300, 160, 40, 40};
    const auto plan = perception::camera::BuildOpenCVFisheyeRemapPlan(
        source, rectified, roi, {0, 0, 0});
    CHECK(plan.source_width == 640 && plan.source_height == 360);
    CHECK(plan.output_width == 40 && plan.output_height == 40);
    CHECK(plan.map_x.size() == 1600 && plan.map_y.size() == 1600);
    CHECK(Near(plan.map_x[20 * 40 + 20], source.intrinsic[2]));
    CHECK(Near(plan.map_y[20 * 40 + 20], source.intrinsic[3]));
    CHECK(plan.map_x[20 * 40 + 10] < source.intrinsic[2]);

    std::vector<std::uint8_t> constant(
        static_cast<std::size_t>(source.source_width) * source.source_height * 3,
        77);
    std::vector<std::uint8_t> rectified_roi(40 * 40 * 3);
    perception::camera::RemapRGB8Reference(
        constant.data(), source.source_width * 3, plan,
        rectified_roi.data(), 40 * 3);
    CHECK(rectified_roi[(20 * 40 + 20) * 3] == 77);

    auto invalid = source;
    invalid.intrinsic[0] = 0;
    MustReject([&] {
        (void)perception::camera::BuildOpenCVFisheyeRemapPlan(
            invalid, rectified, roi);
    });
    auto invalid_roi = roi;
    invalid_roi.left = 630;
    MustReject([&] {
        (void)perception::camera::BuildOpenCVFisheyeRemapPlan(
            source, rectified, invalid_roi);
    });
    invalid = source;
    invalid.coefficients[2] = std::numeric_limits<double>::quiet_NaN();
    MustReject([&] {
        (void)perception::camera::BuildOpenCVFisheyeRemapPlan(
            invalid, rectified, roi);
    });
}
}  // namespace

int main() {
    try {
        IdentityAndBorderReference();
        FisheyeMapAndValidation();
        std::cout << "PASS OpenCV fisheye inverse map, ROI, CPU remap, interpolation and validation\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
