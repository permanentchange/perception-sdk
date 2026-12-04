#include "../examples/result_json.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
    using namespace perception;
    using namespace perception::example;
    try {
        if (Quote("a\"\\\n\t\x01")!="\"a\\\"\\\\\\u000a\\u0009\\u0001\"")
            throw std::runtime_error("JSON escaping changed");
        DetectionResult result;
        result.objects.push_back({{{1,2,3},4,5,6,0},-42,.5f,std::nullopt});
        std::ostringstream output;
        WriteDetections(output,result);
        const std::string expected="[{\"class_id\":-42,\"score\":0.5,\"box\":[1,2,3,4,5,6,0],\"velocity\":null}]";
        if (output.str()!=expected) throw std::runtime_error("detection JSON layout changed");
        result.objects[0].score=std::numeric_limits<float>::quiet_NaN();
        result.objects[0].velocity=Vector2f{std::numeric_limits<float>::infinity(),2};
        std::ostringstream batch,ordinary,raw;
        WriteDetections(batch,result,true);WriteDetections(ordinary,result);
        raw<<result.objects[0].score;
        if (batch.str().find("\"score\":null")==std::string::npos ||
            batch.str().find("\"velocity\":[null,2]")==std::string::npos ||
            ordinary.str().find("\"score\":"+raw.str())==std::string::npos)
            throw std::runtime_error("batch null/ordinary numeric policy changed");
        std::cout<<"PASS JSON escaping, field order, signed IDs, velocity and Batch nonfinite policy\n";
        return 0;
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
