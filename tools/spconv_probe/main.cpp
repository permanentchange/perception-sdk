// Offline parser/load probe only. It neither implements nor calls model Infer.
#include <cuda_runtime_api.h>
#include <onnx-parser.hpp>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <stdexcept>

static void Check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: spconv_model_probe model.onnx NEW-report.json device\n";
        return 2;
    }
    cudaStream_t stream = nullptr;
    try {
        std::ifstream existing(argv[2]);
        if (existing.good()) throw std::runtime_error("Refusing to overwrite report");
        Check(cudaSetDevice(std::stoi(argv[3])));
        Check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        auto engine = spconv::load_engine_from_onnx(argv[1], spconv::Precision::Float16,
                                                   false, false, false, 10000, stream);
        if (!engine) throw std::runtime_error("libspconv loader returned null");
        Check(cudaStreamSynchronize(stream));
        std::ofstream report(argv[2]);
        report << "{\"loaded\":true,\"executed\":false,\"numerically_validated\":false,"
               << "\"inputs\":" << engine->num_input() << ",\"outputs\":" << engine->num_output()
               << ",\"device\":" << argv[3] << ",\"note\":\"Parser and engine load only; no forward\",\"loaded_libraries\":[";
        std::ifstream maps("/proc/self/maps");
        std::string line;
        bool first=true;
        std::string previous;
        while (std::getline(maps,line)) {
            const auto start=line.find('/');
            if (start==std::string::npos || (line.find("libspconv.so")==std::string::npos && line.find("libcudart.so")==std::string::npos)) continue;
            const auto path=line.substr(start);
            if (path==previous) continue;
            previous=path;
            if (!first) report << ',';
            first=false;
            report << std::quoted(path);
        }
        report << "]}\n";
        if (!report) throw std::runtime_error("Could not write probe report");
        engine.reset();
        Check(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        if (stream) cudaStreamDestroy(stream);
        return 1;
    }
}
