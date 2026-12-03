// Minimal CenterPoint consumer: separate the API boundary from CLI helpers.
// [SDK API]      <perception/...>, config/factory, PointCloudView, Infer.
// [EXAMPLE ONLY] read_xyzih, parse_timestamp, require, make_cloud.
// [APP INTEGRATION] Replace BIN input/console output with real data pipeline.
#include <perception/centerpoint_voxel.hpp> // [SDK API]

#include <charconv>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {
constexpr std::size_t kFeatures = 5;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

// This example accepts only interleaved Float32 XYZIH, not arbitrary BIN/PCD.
// On the supported x86_64/aarch64 Linux targets, the file is little-endian.
// [EXAMPLE ONLY / APP INTEGRATION] File loader, not an SDK operation.
std::vector<float> read_xyzih(const char* path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error(std::string("Cannot open BIN: ") + path);
    const std::streamoff bytes = input.tellg();
    constexpr auto stride = kFeatures * sizeof(float);
    if (bytes < 0 || static_cast<std::uintmax_t>(bytes) % stride != 0)
        throw std::runtime_error("BIN must contain exactly 5 Float32 values per point (20 bytes)");
    const auto count = static_cast<std::uintmax_t>(bytes) / sizeof(float);
    std::vector<float> points;
    if (count > points.max_size() || bytes > std::numeric_limits<std::streamsize>::max())
        throw std::runtime_error("BIN is too large");
    points.resize(static_cast<std::size_t>(count));
    input.seekg(0);
    if (bytes > 0 && !input.read(reinterpret_cast<char*>(points.data()),
                                static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("Incomplete BIN read");
    return points;
}

std::int64_t parse_timestamp(const char* argument) {
    const std::string text(argument);
    std::int64_t timestamp = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), timestamp);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
        throw std::runtime_error("timestamp_ns must be a signed 64-bit decimal integer");
    return timestamp;
}

// [EXAMPLE ONLY] Convert public SDK Status to a CLI exception.
void require(const perception::Status& status, const char* operation) {
    if (!status.ok())
        throw std::runtime_error(std::string(operation) + ": code=" +
            std::to_string(static_cast<int>(status.code)) + " " + status.message);
}

// [EXAMPLE ONLY] Build a public [SDK API] PointCloudView borrowing points.
perception::PointCloudView make_cloud(const std::vector<float>& points,
                                      const std::string& ego_frame,
                                      std::int64_t timestamp_ns) {
    if (points.size() % kFeatures != 0)
        throw std::runtime_error("Point array must have a multiple of 5 elements");
    perception::PointCloudView cloud;
    cloud.buffer = {points.data(), points.size() * sizeof(float),
                    perception::MemoryType::Host, -1};
    cloud.point_count = points.size() / kFeatures;
    cloud.point_stride = kFeatures * sizeof(float);
    cloud.fields = {
        {"x", perception::ScalarType::Float32, 0},
        {"y", perception::ScalarType::Float32, 4},
        {"z", perception::ScalarType::Float32, 8},
        {"intensity", perception::ScalarType::Float32, 12},
        {"has_intensity", perception::ScalarType::Float32, 16}
    };
    // The name is a declaration, not a coordinate transformation.
    cloud.header = {timestamp_ns, 0, ego_frame};
    return cloud;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::cerr << "Usage: minimal_centerpoint deployment.yaml points.bin [timestamp_ns]\n"
                  << "BIN: little-endian Float32 [x,y,z,intensity,has_intensity], "
                  << "already prepared in the configured Ego frame.\n";
        return 2;
    }
    try {
        const auto timestamp = argc == 4 ? parse_timestamp(argv[3]) : std::int64_t{0};
        const auto points = read_xyzih(argv[2]);

        // [SDK API] Startup: parse deployment, then create one detector.
        perception::CenterPointVoxelConfig config;
        require(perception::LoadCenterPointVoxelConfig(argv[1], config), "Load config");
        std::unique_ptr<perception::ILidarDetector> detector;
        require(perception::CreateCenterPointVoxel(config, detector), "Create detector");
        for (const auto& cls : detector->object_classes())
            std::cout << "class_id=" << cls.id << " name=" << cls.name << '\n';

        // [EXAMPLE ONLY] make_cloud wraps borrowed storage; [SDK API]
        // detector->Infer is synchronous and returns Status.
        // In a streaming application, reuse detector and update the frame header.
        const auto cloud = make_cloud(points, config.ego_frame_id, timestamp);
        perception::DetectionResult result;
        require(detector->Infer(cloud, result), "Infer");

        // [SDK API] DetectionResult has the same public layout as BEVFusionDet.
        // [EXAMPLE ONLY / APP INTEGRATION] Console printing is our sink.
        std::cout << std::setprecision(9)
                  << "timestamp_ns=" << result.header.timestamp_ns
                  << " frame_id=" << result.header.frame_id
                  << " objects=" << result.objects.size() << '\n';
        for (const auto& object : result.objects) {
            const auto& box = object.box;
            std::cout << "class_id=" << object.class_id << " score=" << object.score
                      << " center_m=[" << box.center.x << ',' << box.center.y << ',' << box.center.z
                      << "] size_m=[" << box.length << ',' << box.width << ',' << box.height
                      << "] yaw_rad=" << box.yaw;
            if (object.velocity)
                std::cout << " velocity_mps=[" << object.velocity->x << ',' << object.velocity->y << ']';
            else
                std::cout << " velocity=unavailable";
            std::cout << '\n';
        }
        if (!std::cout) throw std::runtime_error("Failed to write results");
        return 0;
    } catch (const std::exception& error) {
        // This single-frame example stops on any error; the application owns recovery.
        std::cerr << error.what() << '\n';
        return 1;
    }
}
