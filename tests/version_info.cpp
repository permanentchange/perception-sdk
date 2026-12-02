#include <perception/version.hpp>

#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const std::string_view info(perception::GetBuildInfo());
    if (std::string_view(perception::GetVersion()) != argv[1] ||
        info.find(argv[1]) == std::string_view::npos ||
        info.find(argv[2]) == std::string_view::npos ||
        info.find("Git commit:") == std::string_view::npos ||
        info.find("libspconv SHA256:") == std::string_view::npos) {
        std::cerr << info;
        return 1;
    }
    return 0;
}
