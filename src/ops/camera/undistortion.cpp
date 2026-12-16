#include "ops/camera/undistortion.hpp"

#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace perception::camera {
namespace {

void Check(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

int RoundToEven(float value) {
    const double scaled = static_cast<double>(value) * 32.0;
    const double lower = std::floor(scaled);
    const double fraction = scaled - lower;
    double rounded = lower;
    if (fraction > 0.5 ||
        (fraction == 0.5 && std::fmod(std::abs(lower), 2.0) == 1.0)) {
        rounded += 1.0;
    }
    return static_cast<int>(rounded);
}

int FloorDiv32(int value) {
    const int quotient = value / 32;
    return value % 32 < 0 ? quotient - 1 : quotient;
}

std::uint8_t Pixel(
    const std::uint8_t* source,
    std::size_t stride,
    int x,
    int y,
    int channel,
    std::uint32_t width,
    std::uint32_t height,
    const std::array<std::uint8_t, 3>& border) {
    if (x < 0 || y < 0 ||
        x >= static_cast<int>(width) ||
        y >= static_cast<int>(height)) {
        return border[static_cast<std::size_t>(channel)];
    }
    return source[static_cast<std::size_t>(y) * stride +
                  static_cast<std::size_t>(x) * 3 +
                  static_cast<std::size_t>(channel)];
}

void RemapPixel(
    const std::uint8_t* source,
    std::size_t source_stride,
    std::uint32_t source_width,
    std::uint32_t source_height,
    float map_x,
    float map_y,
    const std::array<std::uint8_t, 3>& border,
    std::uint8_t* output) {
    if (!std::isfinite(map_x) || !std::isfinite(map_y) ||
        map_x <= -1.0f || map_y <= -1.0f ||
        map_x >= static_cast<float>(source_width) ||
        map_y >= static_cast<float>(source_height)) {
        output[0] = border[0];
        output[1] = border[1];
        output[2] = border[2];
        return;
    }

    // OpenCV remap quantizes linear interpolation coordinates to 1/32 pixel.
    const int fixed_x = RoundToEven(map_x);
    const int fixed_y = RoundToEven(map_y);
    const int x0 = FloorDiv32(fixed_x);
    const int y0 = FloorDiv32(fixed_y);
    const int fx = fixed_x - x0 * 32;
    const int fy = fixed_y - y0 * 32;

    // INTER_REMAP_COEF_BITS is 15. For 1/32 fractions these integer
    // coefficients are exact multiples of 32 and sum to 32768.
    const int w00 = (32 - fx) * (32 - fy) * 32;
    const int w01 = fx * (32 - fy) * 32;
    const int w10 = (32 - fx) * fy * 32;
    const int w11 = fx * fy * 32;

    for (int channel = 0; channel < 3; ++channel) {
        const int p00 = Pixel(source, source_stride, x0, y0, channel,
                              source_width, source_height, border);
        const int p01 = Pixel(source, source_stride, x0 + 1, y0, channel,
                              source_width, source_height, border);
        const int p10 = Pixel(source, source_stride, x0, y0 + 1, channel,
                              source_width, source_height, border);
        const int p11 = Pixel(source, source_stride, x0 + 1, y0 + 1, channel,
                              source_width, source_height, border);
        const int sum = p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11;
        const int value = (sum + (1 << 14)) >> 15;
        output[channel] = static_cast<std::uint8_t>(
            value < 0 ? 0 : (value > 255 ? 255 : value));
    }
}

}  // namespace

std::array<double,2> FisheyeSourcePixel(const FisheyeCalibration& source,const PinholeCalibration& target,double x,double y) {
    const auto& sk=source.intrinsic;const auto& tk=target.intrinsic;const auto& k=source.coefficients;
    const double xn=(x-tk[2])/tk[0],yn=(y-tk[3])/tk[1],r=std::hypot(xn,yn);
    const double t=std::atan(r),t2=t*t,t4=t2*t2,t6=t4*t2,t8=t4*t4;
    const double scale=r>1e-12?t*(1+k[0]*t2+k[1]*t4+k[2]*t6+k[3]*t8)/r:1.0;
    return {sk[0]*xn*scale+sk[2],sk[1]*yn*scale+sk[3]};
}
PinholeCalibration EstimateFisheyePinhole(const FisheyeCalibration& source,std::uint32_t width,
                                          std::uint32_t height,double balance,double fov_scale) {
    Check(source.source_width&&source.source_height&&width&&height,"Invalid fisheye dimensions");
    Check(std::isfinite(balance)&&balance>=0&&balance<=1&&std::isfinite(fov_scale)&&fov_scale>0,"Invalid balance/fov_scale");
    const auto& k=source.coefficients;const auto& K=source.intrinsic;
    Check(K[0]>0&&K[1]>0,"Invalid fisheye focal lengths");
    const double w=source.source_width,h=source.source_height,aspect=K[0]/K[1];
    std::array<std::array<double,2>,4> points{{{w/2,0},{w,h/2},{w/2,h},{0,h/2}}};
    double cx=0,cy=0;
    for(auto& p:points) {
        const double x=(p[0]-K[2])/K[0],y=(p[1]-K[3])/K[1];
        const double td=std::min(std::hypot(x,y),std::acos(-1.)/2);
        double t=td,scale=1;
        if(td>1e-8) {
            bool converged=false;
            for(int i=0;i<10;++i) {
                const double t2=t*t,t4=t2*t2,t6=t4*t2,t8=t6*t2;
                const double delta=(t*(1+k[0]*t2+k[1]*t4+k[2]*t6+k[3]*t8)-td)/
                    (1+3*k[0]*t2+5*k[1]*t4+7*k[2]*t6+9*k[3]*t8);
                t-=delta;if(std::abs(delta)<1e-8){converged=true;break;}
            }
            Check(converged&&t>=0&&t<std::acos(-1.)/2,"Fisheye boundary cannot be rectified");
            scale=std::tan(t)/td;
        }
        p={x*scale,y*scale};cx+=p[0]/4;cy+=p[1]/4;
    }
    cy*=aspect;
    double xmin=points[0][0],xmax=xmin,ymin=points[0][1]*aspect,ymax=ymin;
    for(auto p:points){xmin=std::min(xmin,p[0]);xmax=std::max(xmax,p[0]);ymin=std::min(ymin,p[1]*aspect);ymax=std::max(ymax,p[1]*aspect);}
    const double fs[]={w*.5/(cx-xmin),w*.5/(xmax-cx),h*.5*aspect/(cy-ymin),h*.5*aspect/(ymax-cy)};
    const double focus=(balance*(*std::min_element(fs,fs+4))+(1-balance)*(*std::max_element(fs,fs+4)))/fov_scale;
    Check(std::isfinite(focus)&&focus>0,"Invalid estimated focal length");
    return {width,height,{focus*width/w,focus/aspect*height/h,
        (-cx*focus+w*.5)*width/w,(-cy*focus+h*.5*aspect)/aspect*height/h}};
}

RemapPlan BuildOpenCVFisheyeRemapPlan(
    const FisheyeCalibration& source,
    const PinholeCalibration& rectified,
    const ImageRegion& region,
    const std::array<std::uint8_t, 3>& border_rgb) {
    Check(source.source_width > 0 && source.source_height > 0 &&
              source.source_width <= 16384 && source.source_height <= 16384,
          "Invalid fisheye source dimensions");
    Check(rectified.width > 0 && rectified.height > 0 &&
              rectified.width <= 16384 && rectified.height <= 16384,
          "Invalid rectified image dimensions");
    Check(region.width > 0 && region.height > 0 &&
              static_cast<std::uint64_t>(region.left) + region.width <= rectified.width &&
              static_cast<std::uint64_t>(region.top) + region.height <= rectified.height,
          "Rectification ROI is outside the target image");

    const auto& sk = source.intrinsic;
    const auto& tk = rectified.intrinsic;
    Check(std::isfinite(sk[0]) && std::isfinite(sk[1]) &&
              std::isfinite(sk[2]) && std::isfinite(sk[3]) &&
              sk[0] > 0.0 && sk[1] > 0.0,
          "Invalid fisheye source intrinsic");
    Check(std::isfinite(tk[0]) && std::isfinite(tk[1]) &&
              std::isfinite(tk[2]) && std::isfinite(tk[3]) &&
              tk[0] > 0.0 && tk[1] > 0.0,
          "Invalid rectified pinhole intrinsic");
    for (const auto coefficient : source.coefficients) {
        Check(std::isfinite(coefficient), "Non-finite fisheye coefficient");
    }

    const std::size_t count =
        static_cast<std::size_t>(region.width) * region.height;
    Check(count <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
          "Rectification ROI is too large");

    RemapPlan plan;
    plan.source_width = source.source_width;
    plan.source_height = source.source_height;
    plan.output_width = region.width;
    plan.output_height = region.height;
    plan.roi_left = region.left;
    plan.roi_top = region.top;
    plan.border_rgb = border_rgb;
    plan.map_x.resize(count);
    plan.map_y.resize(count);

    const double k1 = source.coefficients[0];
    const double k2 = source.coefficients[1];
    const double k3 = source.coefficients[2];
    const double k4 = source.coefficients[3];
    const double source_fx = sk[0];
    const double source_fy = sk[1];
    const double source_cx = sk[2];
    const double source_cy = sk[3];
    const double target_fx = tk[0];
    const double target_fy = tk[1];
    const double target_cx = tk[2];
    const double target_cy = tk[3];

    for (std::uint32_t y = 0; y < region.height; ++y) {
        for (std::uint32_t x = 0; x < region.width; ++x) {
            const double xn =
                (static_cast<double>(region.left + x) - target_cx) / target_fx;
            const double yn =
                (static_cast<double>(region.top + y) - target_cy) / target_fy;
            const double radius = std::hypot(xn, yn);
            const double theta = std::atan(radius);
            const double theta2 = theta * theta;
            const double theta4 = theta2 * theta2;
            const double theta6 = theta4 * theta2;
            const double theta8 = theta4 * theta4;
            const double theta_distorted =
                theta * (1.0 + k1 * theta2 + k2 * theta4 +
                         k3 * theta6 + k4 * theta8);
            const double scale =
                radius > 1e-12 ? theta_distorted / radius : 1.0;
            const double source_x = source_fx * xn * scale + source_cx;
            const double source_y = source_fy * yn * scale + source_cy;

            const std::size_t index =
                static_cast<std::size_t>(y) * region.width + x;
            const float mx = static_cast<float>(source_x);
            const float my = static_cast<float>(source_y);
            plan.map_x[index] = std::isfinite(mx)
                                    ? mx
                                    : std::numeric_limits<float>::infinity();
            plan.map_y[index] = std::isfinite(my)
                                    ? my
                                    : std::numeric_limits<float>::infinity();
        }
    }
    return plan;
}

void RemapRGB8Reference(
    const std::uint8_t* source,
    std::size_t source_stride_bytes,
    const RemapPlan& plan,
    std::uint8_t* output,
    std::size_t output_stride_bytes) {
    Check(source != nullptr && output != nullptr,
          "Null image buffer in CPU remap");
    Check(plan.source_width > 0 && plan.source_height > 0 &&
              plan.output_width > 0 && plan.output_height > 0,
          "Invalid remap dimensions");
    Check(source_stride_bytes >= static_cast<std::size_t>(plan.source_width) * 3 &&
              output_stride_bytes >= static_cast<std::size_t>(plan.output_width) * 3,
          "Invalid remap row stride");
    const std::size_t count =
        static_cast<std::size_t>(plan.output_width) * plan.output_height;
    Check(plan.map_x.size() == count && plan.map_y.size() == count,
          "Remap map size mismatch");

    for (std::uint32_t y = 0; y < plan.output_height; ++y) {
        for (std::uint32_t x = 0; x < plan.output_width; ++x) {
            const std::size_t index =
                static_cast<std::size_t>(y) * plan.output_width + x;
            auto* pixel = output + static_cast<std::size_t>(y) *
                                       output_stride_bytes +
                          static_cast<std::size_t>(x) * 3;
            RemapPixel(source, source_stride_bytes, plan.source_width,
                       plan.source_height, plan.map_x[index],
                       plan.map_y[index], plan.border_rgb, pixel);
        }
    }
}

}  // namespace perception::camera
