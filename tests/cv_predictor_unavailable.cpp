#include <perception/cv_predictor.hpp>
int main() {
    perception::CVPredictorConfig config;config.horizon_sec=3;
    std::unique_ptr<perception::ICVPredictor> predictor;
    if (perception::CreateCVPredictor(config,predictor).code!=perception::ErrorCode::NotSupported || predictor) return 1;
    if (perception::LoadCVPredictorConfig("unused.yaml",config).code!=perception::ErrorCode::NotSupported || config.horizon_sec!=3) return 1;
    return 0;
}
