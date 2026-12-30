#include "../examples/bevfusion_det_support/prepared_frame.hpp"
#include <yaml-cpp/yaml.h>
#include <cstdio>
#include <jpeglib.h>
#include <png.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
namespace fs=std::filesystem;
void Check(bool ok) {if (!ok) throw std::runtime_error("prepared-frame contract failed");}
struct Fixture {
    fs::path root=fs::temp_directory_path()/(
        "prepared-frame-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Fixture() {Check(fs::create_directory(root));}
    ~Fixture() {std::error_code ignored;fs::remove_all(root,ignored);}
};
void WriteJpeg(const fs::path& path) {
    FILE* file=std::fopen(path.string().c_str(),"wb");Check(file);
    jpeg_compress_struct encoder{};jpeg_error_mgr error{};
    encoder.err=jpeg_std_error(&error);jpeg_create_compress(&encoder);jpeg_stdio_dest(&encoder,file);
    encoder.image_width=2;encoder.image_height=1;encoder.input_components=3;encoder.in_color_space=JCS_RGB;
    jpeg_set_defaults(&encoder);jpeg_start_compress(&encoder,TRUE);
    unsigned char pixels[]={120,120,120,120,120,120};JSAMPROW row=pixels;
    jpeg_write_scanlines(&encoder,&row,1);jpeg_finish_compress(&encoder);
    jpeg_destroy_compress(&encoder);std::fclose(file);
}
}
int main() {
    try {
        using namespace perception;
        using namespace bevfusion_example;
        Fixture fixture;WriteJpeg(fixture.root/"camera.jpg");
        const float point[]={1,2,3,4,1};
        {std::ofstream file(fixture.root/"points.bin",std::ios::binary);file.write(reinterpret_cast<const char*>(point),sizeof(point));Check(file.good());}
        BEVFusionDetConfig config;config.ego_frame_id="vehicle";config.point_cloud_frame_id="lidar";
        config.disabled_camera_ids={"disabled"};
        BEVFusionDetCameraConfig camera;camera.camera_id="camera_image_0";camera.source.width=2;camera.source.height=1;
        config.cameras.push_back(camera);
        const auto path=fixture.root/"frame.yaml";
        const auto write=[&](bool separate) {
            std::ofstream file(path);
            file<<"timestamp_ns: 1700000000000000100\npoints: points.bin\n";
            if (separate) file<<"lidar_timestamp_ns: 1700000000000000090\n";
            file<<"images:\n- {id: disabled, file: missing.jpg}\n- id: camera_image_0\n  file: camera.jpg\n";
            if (separate) file<<"  timestamp_ns: 1700000000000000080\n";
            Check(file.good());
        };
        write(true);auto owned=LoadPreparedFrame(path,config);
        auto moved=std::move(owned);const auto view=moved.View(config,17);
        Check(view.context.header.timestamp_ns==1700000000000000100LL && view.context.header.sequence_id==17 && view.context.header.frame_id=="vehicle");
        Check(view.point_cloud.header.timestamp_ns==1700000000000000090LL && view.point_cloud.header.sequence_id==17 && view.point_cloud.header.frame_id=="lidar");
        Check(view.point_cloud.buffer.data==moved.xyzih.data() && view.point_cloud.point_count==1 && view.point_cloud.point_stride==20 && moved.xyzih[3]==4);
        Check(view.images.size()==1 && view.images[0].timestamp_ns==1700000000000000080LL && view.images[0].pixel_format==PixelFormat::RGB8);
        Check(view.images[0].planes[0].buffer.data==moved.cameras[0].rgb.data() && view.images[0].planes[0].buffer.size_bytes==6 && view.images[0].planes[0].row_stride_bytes==6);
        {png_image png{};png.version=PNG_IMAGE_VERSION;png.width=2;png.height=1;png.format=PNG_FORMAT_RGBA;
         const unsigned char pixels[]={1,2,3,0,4,5,6,128};Check(png_image_write_to_file(&png,(fixture.root/"camera.png").string().c_str(),0,pixels,0,nullptr));}
        {std::ofstream file(path);file<<"timestamp_ns: 0\npoints: points.bin\nimages:\n- {id: camera_image_0, file: camera.png}\n";}
        const auto png=LoadPreparedFrame(path,config);Check(png.cameras[0].rgb==std::vector<unsigned char>({1,2,3,4,5,6}));
        write(false);const auto legacy=LoadPreparedFrame(path,config).timestamp_ns;
        const auto old=LoadPreparedFrame(path,config);const auto old_view=old.View(config,0);
        Check(old_view.point_cloud.header.timestamp_ns==legacy && old_view.images[0].timestamp_ns==legacy);
        {std::ofstream jobs(fixture.root/"jobs.yaml");jobs<<"- {id: a, frame: frame.yaml, phase: test, warmup: 1, repeat: 2}\n";}
        const auto jobs=LoadPreparedJobs(fixture.root/"jobs.yaml");
        Check(jobs.size()==1 && jobs[0].first=="a" && jobs[0].second==path);
        {std::ofstream pcd(fixture.root/"points.pcd");pcd<<"VERSION 0.7\nFIELDS x y z intensity has_intensity ring\nSIZE 4 4 4 4 1 2\nTYPE F F F F U U\nWIDTH 3\nHEIGHT 1\nPOINTS 3\nDATA ascii\n1 2 3 4 1 7\nnan nan nan 0 0 8\n5 6 7 8 1 9\n";}
        {std::ofstream file(path);file<<"timestamp_ns: 1700000000000000100\nsequence_id: 23\npoints: points.pcd\nimages: []\n";}
        const auto raw=LoadPreparedFrame(path,config);
        Check(raw.xyzih==std::vector<float>({1,2,3,4,1,5,6,7,8,1})&&raw.sequence_id==23);
        for(const auto* attributes:{"nan 1","4 2"}) {
            {std::ofstream pcd(fixture.root/"points.pcd");pcd<<"FIELDS x y z intensity has_intensity\nSIZE 4 4 4 4 1\nTYPE F F F F U\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA ascii\n1 2 3 "<<attributes<<"\n";}
            bool rejected=false;try{(void)LoadPreparedFrame(path,config);}catch(const std::runtime_error&){rejected=true;}Check(rejected);
        }
        std::cout<<"PASS shared raw-file reader: independent/legacy times, disabled cameras, relative paths and borrowed storage\n";
        return 0;
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
