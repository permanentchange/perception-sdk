#pragma once
#include <perception/export.hpp>
#include <perception/status.hpp>
#include <perception/types/results.hpp>
#include <cstddef>
#include <memory>
#include <string>

namespace perception {
struct CVPredictorConfig {
    double horizon_sec{6.0};
    double rate_hz{10.0};
};

// Stateless CPU prediction in the fixed current Ego basis. Serial use only.
class PERCEPTION_API ICVPredictor {
public:
    virtual ~ICVPredictor() = default;
    // Current objects only; history is ignored. Unknown velocity gives no points.
    // Failure preserves output. Plain Predict does not require PrepareOutput.
    [[nodiscard]] virtual Status Predict(const TrackingResult&, PredictionResult&) = 0;
    // Prepare a temporary result before a stateful upstream call. Checks timestamp
    // range and reserves max_objects slots and their future points. On matching
    // header and valid input within these capacities, Predict does not allocate.
    // A prepared result is scratch storage, not a successful prediction.
    [[nodiscard]] virtual Status PrepareOutput(const FrameHeader&, std::size_t max_objects,
                                               PredictionResult&) = 0;
protected:
    ICVPredictor() = default;
    ICVPredictor(const ICVPredictor&) = delete;
    ICVPredictor& operator=(const ICVPredictor&) = delete;
};
[[nodiscard]] PERCEPTION_API Status LoadCVPredictorConfig(const std::string&, CVPredictorConfig&);
[[nodiscard]] PERCEPTION_API Status CreateCVPredictor(const CVPredictorConfig&, std::unique_ptr<ICVPredictor>&);
[[nodiscard]] PERCEPTION_API Status LoadCVPredictorConfig(const std::string&, CVPredictorConfig&, const std::string& section);
} // namespace perception
