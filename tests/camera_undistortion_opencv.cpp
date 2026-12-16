#include "ops/camera/undistortion.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)

int main() {
    try {
        perception::camera::FisheyeCalibration source;
        source.source_width = 640;
        source.source_height = 360;
        source.intrinsic = {
            175.46810733666666, 174.34818774333333,
            319.2322813233333, 183.08219648};
        source.coefficients = {
            0.08312177, 0.00255294, -0.0186778, 0.00443242};

        perception::camera::PinholeCalibration target;
        target.width = 640;
        target.height = 360;
        target.intrinsic = {220.0, 220.0, 320.0, 180.0};

        const perception::camera::ImageRegion roi{300, 160, 40, 40};
        const std::array<std::uint8_t, 3> border{11, 23, 37};
        const auto plan = perception::camera::BuildOpenCVFisheyeRemapPlan(
            source, target, roi, border);

        const cv::Matx33d k(
            source.intrinsic[0], 0.0, source.intrinsic[2],
            0.0, source.intrinsic[1], source.intrinsic[3],
            0.0, 0.0, 1.0);
        const cv::Vec4d d(
            source.coefficients[0], source.coefficients[1],
            source.coefficients[2], source.coefficients[3]);
        const cv::Matx33d knew(
            target.intrinsic[0], 0.0, target.intrinsic[2],
            0.0, target.intrinsic[1], target.intrinsic[3],
            0.0, 0.0, 1.0);
        // Check automatic K' estimation over balance and output sizes.
        for(double balance:{0.,.5,1.}) {
            cv::Mat estimated;
            cv::fisheye::estimateNewCameraMatrixForUndistortRectify(k,d,
                cv::Size(source.source_width,source.source_height),cv::Matx33d::eye(),estimated,
                balance,cv::Size(1280,720),1.1);
            auto actual=perception::camera::EstimateFisheyePinhole(source,1280,720,balance,1.1);
            for(int i=0;i<4;++i){
                const int row=i%2,col=i<2?row:2;
                CHECK(std::abs(actual.intrinsic[i]-estimated.at<double>(row,col))<1e-5);
            }
        }
        cv::Mat map_x, map_y;
        cv::fisheye::initUndistortRectifyMap(
            k, d, cv::Matx33d::eye(), knew,
            cv::Size(target.width, target.height), CV_32FC1, map_x, map_y);

        for (int y = 0; y < static_cast<int>(roi.height); ++y) {
            for (int x = 0; x < static_cast<int>(roi.width); ++x) {
                const auto index = static_cast<std::size_t>(y) * roi.width + x;
                CHECK(std::abs(plan.map_x[index] -
                               map_x.at<float>(static_cast<int>(roi.top) + y,
                                               static_cast<int>(roi.left) + x)) < 1e-4f);
                CHECK(std::abs(plan.map_y[index] -
                               map_y.at<float>(static_cast<int>(roi.top) + y,
                                               static_cast<int>(roi.left) + x)) < 1e-4f);
            }
        }

        cv::Mat image(source.source_height, source.source_width, CV_8UC3);
        for (int y = 0; y < image.rows; ++y) {
            for (int x = 0; x < image.cols; ++x) {
                auto& pixel = image.at<cv::Vec3b>(y, x);
                pixel[0] = static_cast<unsigned char>((x * 3 + y * 7) & 255);
                pixel[1] = static_cast<unsigned char>((x * 11 + y * 5) & 255);
                pixel[2] = static_cast<unsigned char>((x * 13 + y * 17) & 255);
            }
        }
        cv::Mat full;
        cv::remap(image, full, map_x, map_y, cv::INTER_LINEAR,
                  cv::BORDER_CONSTANT, cv::Scalar(border[0], border[1], border[2]));
        const cv::Mat expected = full(cv::Rect(
            static_cast<int>(roi.left), static_cast<int>(roi.top),
            static_cast<int>(roi.width), static_cast<int>(roi.height)));

        std::vector<std::uint8_t> actual(
            static_cast<std::size_t>(roi.width) * roi.height * 3);
        perception::camera::RemapRGB8Reference(
            image.ptr<std::uint8_t>(), image.step, plan,
            actual.data(), static_cast<std::size_t>(roi.width) * 3);

        int maximum_error = 0;
        for (int y = 0; y < expected.rows; ++y) {
            for (int x = 0; x < expected.cols; ++x) {
                const auto reference = expected.at<cv::Vec3b>(y, x);
                const auto index = (static_cast<std::size_t>(y) * roi.width + x) * 3;
                for (int c = 0; c < 3; ++c) {
                    maximum_error = std::max(
                        maximum_error,
                        std::abs(static_cast<int>(actual[index + c]) -
                                 static_cast<int>(reference[c])));
                }
            }
        }
        CHECK(maximum_error <= 1);
        std::cout << "PASS OpenCV fisheye map and INTER_LINEAR/BORDER_CONSTANT reference; max RGB error "
                  << maximum_error << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
