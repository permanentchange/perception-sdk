#include "../examples/centerpoint_voxel/pcd_reader.hpp"
#include <iostream>

using perception::example::ReadPcd;
namespace {
void check(bool ok) {if(!ok) throw std::runtime_error("PCD test assertion failed");}
std::string header(const std::string& fields,const std::string& size,const std::string& type,const std::string& format) {
    return "VERSION 0.7\nFIELDS "+fields+"\nSIZE "+size+"\nTYPE "+type+"\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA "+format+"\n";
}
std::vector<float> read(const std::string& text) {std::istringstream in(text);return ReadPcd(in);}
void reject(const std::string& text) {
    bool failed=false; try{(void)read(text);}catch(const std::exception&){failed=true;}check(failed);
}
void put_float(std::string& bytes,float value) {
    std::uint32_t bits=0;std::memcpy(&bits,&value,4);
    for(unsigned k=0;k<4;++k) bytes.push_back(static_cast<char>((bits>>(8*k))&255));
}
}
int main() {
    try {
        const auto xyz=header("x y z","4 4 4","F F F","ascii");
        check(read(xyz+"1 2 3\n")==std::vector<float>({1,2,3,0,0}));
        check(read(header("x y z intensity","4 4 4 4","F F F F","ascii")+"1 2 3 42\n")==std::vector<float>({1,2,3,42,1}));
        const auto mixed=header("x y z intensity has_intensity","4 4 4 1 1","F F F U U","ascii");
        check(read(mixed+"1 2 3 255 0\n")==std::vector<float>({1,2,3,255,0}));
        check(read(header("z x intensity y has_intensity","4 4 1 4 1","F F U F U","ascii")+"3 1 7 2 1\n")==std::vector<float>({1,2,3,7,1}));
        std::string data;put_float(data,1);put_float(data,2);put_float(data,3);
        const auto binary=header("x y z","4 4 4","F F F","binary");
        check(read(binary+data)==std::vector<float>({1,2,3,0,0}));
        const auto binary_mixed=header("x y z intensity has_intensity","4 4 4 1 1","F F F U U","binary");
        data.push_back(static_cast<char>(200));data.push_back(1);
        check(read(binary_mixed+data)==std::vector<float>({1,2,3,200,1}));
        reject(xyz+"1 2");reject(xyz+"1 2 3 4");reject(xyz+"1 a 3");reject(mixed+"1 2 3 256 0");
        reject(binary+data);reject(binary_mixed+data.substr(0,13));
        reject(header("x x z","4 4 4","F F F","ascii")+"1 2 3");
        reject(header("x y z","4 4 4","F F F","binary_compressed"));
        reject("FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nWIDTH 2\nHEIGHT 1\nPOINTS 1\nDATA ascii\n1 2 3\n");
        std::cout<<"PCD reader contracts passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
