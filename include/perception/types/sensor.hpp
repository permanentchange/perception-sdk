#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <perception/types/buffer.hpp>
#include <perception/types/geometry.hpp>

namespace perception {

enum class ScalarType : std::uint8_t {
    Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float32, Float64
};

struct PointField {
    std::string name;
    ScalarType scalar_type{ScalarType::Float32};
    std::size_t offset_bytes{0};
};

struct PointCloudView {
    BufferView buffer;
    std::size_t point_count{0};
    std::size_t point_stride{0};
    std::vector<PointField> fields;
    FrameHeader header;
};

enum class PixelFormat : std::uint8_t { RGB8, BGR8, NV12 };
enum class YuvMatrix : std::uint8_t { BT601, BT709, Unspecified };
enum class YuvRange : std::uint8_t { Limited, Full, Unspecified };

struct YuvColorInfo {
    YuvMatrix matrix{YuvMatrix::Unspecified};
    YuvRange range{YuvRange::Unspecified};
};

struct ImagePlane {
    BufferView buffer;
    std::size_t row_stride_bytes{0};
};

struct ImageView {
    std::string camera_id;
    std::int64_t timestamp_ns{0};
    std::uint32_t width{0};
    std::uint32_t height{0};
    PixelFormat pixel_format{PixelFormat::RGB8};
    std::vector<ImagePlane> planes;
    std::optional<YuvColorInfo> yuv_color;
};

// Rectified pinhole image; extrinsic maps optical coordinates to Ego.
struct CameraCalibration {
    std::string camera_id;
    std::uint32_t image_width{0};
    std::uint32_t image_height{0};
    double fx{0}, fy{0}, cx{0}, cy{0};
    RigidTransform T_ego_from_camera;
};

struct CameraAlignment {
    std::string camera_id;
    RigidTransform T_ego_ref_from_camera;
};

struct FrameContext {
    FrameHeader header;
    std::optional<EgoPose> ego_pose;
    std::vector<CameraAlignment> camera_alignments;
};

struct FrameBundle {
    FrameContext context;
    PointCloudView point_cloud;
    std::vector<ImageView> images;
};

}  // namespace perception
