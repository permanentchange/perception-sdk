// [SDK API] Independent real CPU predictor; no detector, tracker or GPU required.
#include <perception/cv_predictor.hpp>
#include <iostream>
int main() {
    using namespace perception;
    std::unique_ptr<ICVPredictor> predictor;
    auto status=CreateCVPredictor({},predictor);
    if (!status.ok()) {std::cerr<<status.message<<'\n';return 1;}
    TrackingResult tracks;tracks.header={0,1,"ego"};
    tracks.objects.push_back({1,{{0,0,1},4,2,1,0},0,.9f,Vector2f{1,0}});
    PredictionResult future;status=predictor->Predict(tracks,future);
    if (!status.ok()) {std::cerr<<status.message<<'\n';return 1;}
    if (future.objects.size()!=1 || future.objects[0].points.size()!=60 ||
        future.objects[0].points.back().position.x!=6) return 1;
    std::cout<<"60 future samples, final x=6 m\n";
    return 0;
}
