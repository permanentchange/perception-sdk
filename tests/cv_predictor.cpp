#include <perception/cv_predictor.hpp>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace perception;
namespace {
void Check(bool condition,const char* message) {if (!condition) throw std::runtime_error(message);}
TrackingResult Input() {
    TrackingResult input;input.header={1000000000,7,"ego"};
    input.objects.push_back({1,{{1,2,3},4,2,1,0},0,.9f,Vector2f{2,-1}});
    input.objects.push_back({2,{{0,0,0},1,1,1,0},0,.8f,Vector2f{0,0}});
    input.objects.push_back({3,{{0,0,0},1,1,1,0},0,.8f,{}});
    return input;
}
}
int main() {
    try {
        std::unique_ptr<ICVPredictor> predictor;
        Check(CreateCVPredictor({},predictor).ok(),"create");
        auto input=Input();PredictionResult out;
        Check(predictor->PrepareOutput(input.header,4,out).ok(),"prepare");
        const auto* objects=out.objects.data();const auto* points=out.objects[0].points.data();
        Check(predictor->Predict(input,out).ok(),"predict");
        Check(out.objects.data()==objects && out.objects[0].points.data()==points,"prepared storage reused");
        Check(out.objects.size()==3 && out.objects[0].points.size()==60,"60 samples");
        const auto& last=out.objects[0].points.back();
        Check(last.timestamp_ns==7000000000 && last.position.x==13 && last.position.y==-4 && last.position.z==3,"CV endpoint");
        Check(out.objects[1].points.size()==60 && out.objects[1].points.back().position.x==0,"known zero");
        Check(out.objects[2].points.empty(),"unknown is not stationary");
        input.objects[0].velocity->x=std::numeric_limits<float>::quiet_NaN();
        Check(predictor->Predict(input,out).code==ErrorCode::InvalidArgument && out.objects[0].points.back().position.x==13,"failure output preserved");
        input=Input();input.header.timestamp_ns=std::numeric_limits<std::int64_t>::max();
        Check(predictor->Predict(input,out).code==ErrorCode::InvalidArgument && out.header.timestamp_ns==1000000000,"timestamp overflow");
        auto* original=predictor.get();
        for (const auto& config:{CVPredictorConfig{-1,10},CVPredictorConfig{6,0},CVPredictorConfig{.01,1},CVPredictorConfig{6,1e20}})
            Check(CreateCVPredictor(config,predictor).code==ErrorCode::InvalidConfig && predictor.get()==original,"bad config preserves instance");
        Check(CreateCVPredictor({0,10},predictor).ok(),"disabled future");
        Check(predictor->Predict(Input(),out).ok() && out.objects[0].points.empty(),"zero horizon");
        Check(CreateCVPredictor({1,3},predictor).ok(),"fractional sampling");
        Check(predictor->Predict(Input(),out).ok() && out.objects[0].points.size()==3 &&
              out.objects[0].points.back().timestamp_ns==1999999999,"integer ns sampling");
        std::cout<<"PASS CV sampling, prepared output, unknown/zero velocity and failures\n";return 0;
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
