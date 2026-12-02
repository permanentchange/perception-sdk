#include <perception/version.hpp>

#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "Usage: perception-sdk-version [--version]\n";
        return 0;
    }
    if (argc != 1 && !(argc == 2 && std::string_view(argv[1]) == "--version")) {
        std::cerr << "Usage: perception-sdk-version [--version]\n";
        return 2;
    }
    std::cout << perception::GetBuildInfo();
    return 0;
}
