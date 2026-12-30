#include <perception/cv_predictor.hpp>
#include "profiling.hpp"
#ifdef PERCEPTION_HAS_CV_PREDICTOR
#include <yaml-cpp/yaml.h>
#endif
#include <cmath>
#include <limits>
#include <new>
#include <set>
#include <stdexcept>
#include <type_traits>

namespace perception {
#ifdef PERCEPTION_HAS_CV_PREDICTOR
namespace {
struct Sampling {std::int64_t horizon,step;std::size_t count;};
Status SamplingFor(const CVPredictorConfig& c,Sampling& out) {
    const auto max=static_cast<long double>(std::numeric_limits<std::int64_t>::max());
    const long double horizon=static_cast<long double>(c.horizon_sec)*1e9L;
    const long double step=1e9L/static_cast<long double>(c.rate_hz);
    if (!std::isfinite(c.horizon_sec) || c.horizon_sec<0 || !std::isfinite(c.rate_hz) || c.rate_hz<=0 ||
        std::round(horizon)>max || std::round(step)>max || std::round(step)<1)
        return {ErrorCode::InvalidConfig,"Invalid CV horizon_sec/rate_hz or nanosecond range"};
    out.horizon=static_cast<std::int64_t>(std::round(horizon));
    out.step=static_cast<std::int64_t>(std::round(step));
    const auto count=out.horizon/out.step;
    if ((c.horizon_sec>0 && count==0) || static_cast<std::uint64_t>(count)>std::numeric_limits<std::size_t>::max())
        return {ErrorCode::InvalidConfig,"Positive CV horizon must contain at least one sample"};
    out.count=static_cast<std::size_t>(count);
    return {};
}
Status HeaderOK(const FrameHeader& h,const Sampling& s) {
    if (h.frame_id.empty() || h.timestamp_ns>std::numeric_limits<std::int64_t>::max()-s.horizon)
        return {ErrorCode::InvalidArgument,"Empty prediction frame or future timestamp overflow"};
    return {};
}
bool SameHeader(const FrameHeader& a,const FrameHeader& b) noexcept {
    return a.timestamp_ns==b.timestamp_ns && a.sequence_id==b.sequence_id && a.frame_id==b.frame_id;
}
class CVPredictor final : public ICVPredictor {
public:
    explicit CVPredictor(Sampling sampling) : sampling_(sampling) {}
    Status PrepareOutput(const FrameHeader& h,std::size_t max_objects,PredictionResult& output) override {
        try {
            auto status=HeaderOK(h,sampling_);if (!status.ok()) return status;
            PredictionResult next;next.header=h;next.objects.resize(max_objects);
            for (auto& object:next.objects) object.points.reserve(sampling_.count);
            output=std::move(next);return {};
        } catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"CV output allocation failed"};}
          catch (const std::length_error&) {return {ErrorCode::OutOfMemory,"CV output capacity exceeded"};}
    }
    Status Predict(const TrackingResult& input,PredictionResult& output) override {
        profiling::InferenceScope profile("CVPredictor");
        try {
            auto status=HeaderOK(input.header,sampling_);if (!status.ok()) return status;
            // Validate every object before modifying even prepared output. Quadratic
            // duplicate checking uses no workspace/allocation after tracker commit.
            for (std::size_t i=0;i<input.objects.size();++i) {
                const auto& o=input.objects[i];const auto& b=o.box;
                if (!o.track_id || !std::isfinite(b.center.x) || !std::isfinite(b.center.y) || !std::isfinite(b.center.z) ||
                    !std::isfinite(b.length) || !std::isfinite(b.width) || !std::isfinite(b.height) ||
                    b.length<=0 || b.width<=0 || b.height<=0 || !std::isfinite(b.yaw) ||
                    b.yaw < -3.14159265358979323846f || b.yaw >= 3.14159265358979323846f || !std::isfinite(o.score) ||
                    (o.velocity && (!std::isfinite(o.velocity->x) || !std::isfinite(o.velocity->y))))
                    return {ErrorCode::InvalidArgument,"Invalid CV tracked object"};
                for (std::size_t j=0;j<i;++j) if (input.objects[j].track_id==o.track_id)
                    return {ErrorCode::InvalidArgument,"Duplicate CV track ID"};
            }
            bool prepared=SameHeader(input.header,output.header) && output.objects.size()>=input.objects.size();
            if (prepared) for (std::size_t i=0;i<input.objects.size();++i)
                if (output.objects[i].points.capacity()<sampling_.count) {prepared=false;break;}
            PredictionResult scratch;
            if (!prepared) {
                status=PrepareOutput(input.header,input.objects.size(),scratch);
                if (!status.ok()) return status;
            }
            auto& next=prepared ? output : scratch;
            {profiling::CpuStage stage("extrapolation");
                next.objects.resize(input.objects.size());
                for (std::size_t i=0;i<input.objects.size();++i) {
                    const auto& object=input.objects[i];auto& prediction=next.objects[i];
                    prediction.track_id=object.track_id;
                    prediction.points.resize(object.velocity ? sampling_.count : 0);
                    for (std::size_t k=0;k<prediction.points.size();++k) {
                        const auto offset=static_cast<std::int64_t>(k+1)*sampling_.step;
                        const double dt=static_cast<double>(offset)*1e-9;
                        const auto& p=object.box.center;const auto& v=*object.velocity;
                        prediction.points[k]={input.header.timestamp_ns+offset,
                            {p.x+static_cast<double>(v.x)*dt,p.y+static_cast<double>(v.y)*dt,p.z}};
                    }
                }
            }
            static_assert(std::is_nothrow_move_assignable_v<PredictionResult>);
            if (!prepared) output=std::move(scratch);
            profile.Success();return {};
        } catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"CV prediction allocation failed"};}
          catch (const std::length_error&) {return {ErrorCode::OutOfMemory,"CV prediction capacity exceeded"};}
          catch (const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
    }
private:
    Sampling sampling_;
};
} // namespace
Status LoadCVPredictorConfig(const std::string& path,CVPredictorConfig& output) {
    try {
        const auto root=YAML::LoadFile(path);std::set<std::string> keys;
        if (!root.IsMap()) return {ErrorCode::InvalidConfig,"Expected CV YAML map"};
        for (const auto& item:root) {
            const auto key=item.first.as<std::string>();
            if ((key!="schema_version" && key!="kind" && key!="horizon_sec" && key!="rate_hz") || !keys.insert(key).second)
                return {ErrorCode::InvalidConfig,"Unknown/duplicate CV key: "+key};
        }
        if (root["schema_version"].as<int>()!=1 || root["kind"].as<std::string>()!="cv_predictor")
            return {ErrorCode::InvalidConfig,"Expected cv_predictor schema_version 1"};
        CVPredictorConfig candidate;
        if (root["horizon_sec"]) candidate.horizon_sec=root["horizon_sec"].as<double>();
        if (root["rate_hz"]) candidate.rate_hz=root["rate_hz"].as<double>();
        Sampling sampling{};auto status=SamplingFor(candidate,sampling);if (!status.ok()) return status;
        output=candidate;return {};
    } catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"CV config allocation failed"};}
      catch (const std::exception& e) {return {ErrorCode::InvalidConfig,e.what()};}
}
Status CreateCVPredictor(const CVPredictorConfig& config,std::unique_ptr<ICVPredictor>& output) {
    try {
        Sampling sampling{};auto status=SamplingFor(config,sampling);if (!status.ok()) return status;
        auto candidate=std::make_unique<CVPredictor>(sampling);output=std::move(candidate);return {};
    } catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"CV predictor allocation failed"};}
}
#else
Status LoadCVPredictorConfig(const std::string&,CVPredictorConfig&) {
    return {ErrorCode::NotSupported,"CVPredictor backend is disabled"};
}
Status CreateCVPredictor(const CVPredictorConfig&,std::unique_ptr<ICVPredictor>&) {
    return {ErrorCode::NotSupported,"CVPredictor backend is disabled"};
}
#endif
} // namespace perception
