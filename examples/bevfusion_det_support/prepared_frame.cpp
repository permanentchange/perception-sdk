// [EXAMPLE ONLY] File readers and borrowed-view adapter; NO inference logic.
#include "prepared_frame.hpp"
#include "../pcd_reader.hpp"
#include <cmath>

#include <yaml-cpp/yaml.h>
#include <jpeglib.h>
#include <png.h>

#include <algorithm>
#include <csetjmp>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace fs = std::filesystem;

namespace bevfusion_example {
namespace {

struct JpegError {
    jpeg_error_mgr base{};
    jmp_buf jump{};
    char message[JMSG_LENGTH_MAX]{};
};

void JpegFail(j_common_ptr info) {
    auto* error = reinterpret_cast<JpegError*>(info->err);
    info->err->format_message(info, error->message);
    longjmp(error->jump, 1);
}

fs::path Resolve(const fs::path& base, const std::string& name) {
    if (name.empty()) throw std::runtime_error("Empty prepared input path");
    const fs::path path(name);
    return fs::absolute(path.is_absolute() ? path : base / path);
}

CameraFrame ReadJpeg(const std::string& id, const fs::path& path,
                     std::int64_t timestamp_ns) {
    FILE* file = std::fopen(path.string().c_str(), "rb");
    if (!file) throw std::runtime_error("Cannot open JPEG: " + path.string());

    jpeg_decompress_struct decoder{};
    JpegError error{};
    decoder.err = jpeg_std_error(&error.base);
    error.base.error_exit = JpegFail;

    CameraFrame image;
    image.id = id;
    image.timestamp_ns = timestamp_ns;
    if (setjmp(error.jump)) {
        jpeg_destroy_decompress(&decoder);
        std::fclose(file);
        throw std::runtime_error(std::string("JPEG decode error: ") + error.message);
    }
    jpeg_create_decompress(&decoder);
    jpeg_stdio_src(&decoder, file);
    jpeg_read_header(&decoder, TRUE);
    decoder.out_color_space = JCS_RGB;
    jpeg_start_decompress(&decoder);
    image.width = decoder.output_width;
    image.height = decoder.output_height;
    if (!image.width || !image.height || image.width > 16384 ||
        image.height > 16384 || decoder.output_components != 3) {
        jpeg_destroy_decompress(&decoder);
        std::fclose(file);
        throw std::runtime_error("Unexpected RGB JPEG dimensions: " + path.string());
    }
    const auto row_bytes = std::size_t(image.width) * 3;
    image.rgb.resize(row_bytes * image.height);
    while (decoder.output_scanline < image.height) {
        JSAMPROW row = image.rgb.data() +
                       std::size_t(decoder.output_scanline) * row_bytes;
        jpeg_read_scanlines(&decoder, &row, 1);
    }
    jpeg_finish_decompress(&decoder);
    jpeg_destroy_decompress(&decoder);
    std::fclose(file);
    return image;
}

CameraFrame ReadImage(const std::string& id,const fs::path& path,std::int64_t timestamp_ns){
    auto extension=path.extension().string();
    std::transform(extension.begin(),extension.end(),extension.begin(),[](unsigned char c){return std::tolower(c);});
    if(extension!=".png")return ReadJpeg(id,path,timestamp_ns);
    png_image decoder{};decoder.version=PNG_IMAGE_VERSION;
    if(!png_image_begin_read_from_file(&decoder,path.string().c_str()))
        throw std::runtime_error("Cannot read PNG: "+path.string());
    CameraFrame image;image.id=id;image.timestamp_ns=timestamp_ns;
    if(!decoder.width||!decoder.height||decoder.width>16384||decoder.height>16384){png_image_free(&decoder);throw std::runtime_error("Invalid PNG dimensions");}
    decoder.format=PNG_FORMAT_RGBA;image.width=decoder.width;image.height=decoder.height;
    std::vector<unsigned char> rgba;
    try {rgba.resize(PNG_IMAGE_SIZE(decoder));image.rgb.resize(std::size_t(image.width)*image.height*3);}
    catch(...){png_image_free(&decoder);throw;}
    if(!png_image_finish_read(&decoder,nullptr,rgba.data(),0,nullptr)){
        const std::string why=decoder.message;png_image_free(&decoder);throw std::runtime_error("PNG decode failed: "+why);
    }
    // Match color image loading: discard alpha, do not composite RGB onto black.
    for(std::size_t i=0;i<image.rgb.size()/3;++i)for(int c=0;c<3;++c)image.rgb[i*3+c]=rgba[i*4+c];
    png_image_free(&decoder);return image;
}

std::vector<float> ReadPoints(const fs::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("Cannot open points: " + path.string());
    auto extension=path.extension().string();
    std::transform(extension.begin(),extension.end(),extension.begin(),[](unsigned char c){return std::tolower(c);});
    if(extension==".pcd") {
        input.seekg(0);
        auto points=perception::example::ReadPcd(input,true);
        std::size_t kept=0;
        for(std::size_t i=0;i<points.size();i+=5) {
            if(!std::isfinite(points[i])||!std::isfinite(points[i+1])||!std::isfinite(points[i+2]))continue;
            if(!std::isfinite(points[i+3])||(points[i+4]!=0.0f&&points[i+4]!=1.0f))
                throw std::runtime_error("Invalid PCD intensity/has_intensity: "+path.string());
            for(std::size_t k=0;k<5;++k)points[kept+k]=points[i+k];
            kept+=5;
        }
        if(kept==0)throw std::runtime_error("PCD has no finite XYZ points: "+path.string());
        const auto dropped=(points.size()-kept)/5;
        if(dropped)std::cerr<<"PCD "<<path<<": skipped "<<dropped<<" non-finite XYZ points\n";
        points.resize(kept);return points;
    }
    if(extension!=".bin")throw std::runtime_error("Expected PCD or explicit XYZIH BIN: "+path.string());
    const auto bytes = input.tellg();
    // The prepared format is interleaved little-endian Float32 XYZIH (20 bytes).
    if (bytes <= 0 || bytes > 200000000 || bytes % 20 != 0)
        throw std::runtime_error("Expected nonempty Float32 [N,5] points: " +
                                 path.string());
    std::vector<float> points(std::size_t(bytes) / sizeof(float));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(points.data()),
                    static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("Truncated points: " + path.string());
    return points;
}

} // namespace

OwnedFrame LoadPreparedFrame(const fs::path& frame_yaml,
                              const perception::BEVFusionDetConfig& config) {
    const auto data = YAML::LoadFile(frame_yaml.string());
    if (!data.IsMap() || !data["timestamp_ns"] || !data["points"] ||
        !data["images"].IsSequence())
        throw std::runtime_error("Invalid prepared frame YAML: " + frame_yaml.string());

    OwnedFrame frame;
    frame.timestamp_ns = data["timestamp_ns"].as<std::int64_t>();
    frame.sequence_id = data["sequence_id"] ? data["sequence_id"].as<std::uint64_t>() : 0;
    frame.lidar_timestamp_ns = data["lidar_timestamp_ns"]
        ? data["lidar_timestamp_ns"].as<std::int64_t>() : frame.timestamp_ns;
    const auto root = fs::absolute(frame_yaml).parent_path();
    frame.xyzih = ReadPoints(Resolve(root, data["points"].as<std::string>()));

    std::set<std::string> seen;
    for (const auto& camera : data["images"]) {
        const auto id = camera["id"].as<std::string>();
        if (!seen.insert(id).second)
            throw std::runtime_error("Duplicate camera ID in frame: " + id);
        if (std::find(config.disabled_camera_ids.begin(),
                      config.disabled_camera_ids.end(), id) !=
            config.disabled_camera_ids.end())
            continue;
        const auto timestamp = camera["timestamp_ns"]
            ? camera["timestamp_ns"].as<std::int64_t>() : frame.timestamp_ns;
        auto image=ReadImage(id, Resolve(root, camera["file"].as<std::string>()), timestamp);
        const auto configured=std::find_if(config.cameras.begin(),config.cameras.end(),[&](const auto& c){return c.camera_id==id;});
        if(configured==config.cameras.end()||image.width!=configured->source.width||image.height!=configured->source.height)
            throw std::runtime_error("Image source dimensions/slot differ from runtime: "+id);
        frame.cameras.push_back(std::move(image));
    }
    return frame;
}

// [EXAMPLE ONLY] Constructs the public [SDK API] FrameBundle from
// borrowed host addresses; this does not transfer ownership or copy pixels.
perception::FrameBundle OwnedFrame::View(
    const perception::BEVFusionDetConfig& config, std::uint64_t sequence) const {
    using namespace perception;
    FrameBundle frame;
    frame.context.header = {timestamp_ns, sequence, config.ego_frame_id};
    auto& cloud = frame.point_cloud;
    cloud.header = {lidar_timestamp_ns, sequence, config.point_cloud_frame_id};
    cloud.buffer = {xyzih.data(), xyzih.size() * sizeof(float),
                    MemoryType::Host, -1};
    cloud.point_count = xyzih.size() / 5;
    cloud.point_stride = 5 * sizeof(float);
    cloud.fields = {
        {"x", ScalarType::Float32, 0},
        {"y", ScalarType::Float32, 4},
        {"z", ScalarType::Float32, 8},
        {"intensity", ScalarType::Float32, 12},
        {"has_intensity", ScalarType::Float32, 16}
    };
    frame.images.reserve(cameras.size());
    for (const auto& camera : cameras) {
        ImageView image;
        image.camera_id = camera.id;
        image.timestamp_ns = camera.timestamp_ns;
        image.width = camera.width;
        image.height = camera.height;
        image.pixel_format = PixelFormat::RGB8;
        image.planes.push_back({
            {camera.rgb.data(), camera.rgb.size(), MemoryType::Host, -1},
            std::size_t(camera.width) * 3
        });
        frame.images.push_back(std::move(image));
    }
    return frame;
}

std::vector<std::pair<std::string, fs::path>>
LoadPreparedJobs(const fs::path& jobs_yaml) {
    const auto data = YAML::LoadFile(jobs_yaml.string());
    if (!data.IsSequence() || data.size() == 0)
        throw std::runtime_error("Expected nonempty prepared jobs sequence");
    std::set<std::string> seen;
    std::vector<std::pair<std::string, fs::path>> jobs;
    jobs.reserve(data.size());
    const auto root = fs::absolute(jobs_yaml).parent_path();
    for (const auto& job : data) {
        const auto id = job["id"].as<std::string>();
        if (id.empty() || !seen.insert(id).second)
            throw std::runtime_error("Empty or duplicate frame ID in jobs");
        jobs.emplace_back(id, Resolve(root, job["frame"].as<std::string>()));
    }
    return jobs;
}

void Require(const perception::Status& status, const char* operation) {
    if (!status.ok())
        throw std::runtime_error(std::string(operation) + ": code=" +
            std::to_string(static_cast<int>(status.code)) + " " + status.message);
}

void PrintDetections(const std::string& id,
                     const perception::DetectionResult& result) {
    std::cout << "frame=" << id
              << " timestamp_ns=" << result.header.timestamp_ns
              << " sequence_id=" << result.header.sequence_id
              << " detections=" << result.objects.size() << '\n';
    std::cout << std::setprecision(8);
    for (const auto& detection : result.objects) {
        const auto& box = detection.box;
        std::cout << "  class_id=" << detection.class_id
                  << " score=" << detection.score
                  << " center_m=" << box.center.x << ',' << box.center.y
                  << ',' << box.center.z
                  << " size_m=" << box.length << ',' << box.width
                  << ',' << box.height
                  << " yaw_rad=" << box.yaw;
        if (detection.velocity)
            std::cout << " velocity=" << detection.velocity->x
                      << ',' << detection.velocity->y;
        else
            std::cout << " velocity=unavailable";
        std::cout << '\n';
    }
    if (!std::cout) throw std::runtime_error("Failed to write detections");
}

} // namespace bevfusion_example
