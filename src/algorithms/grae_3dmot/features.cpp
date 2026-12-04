#include "features.hpp"
#include "config.hpp"
#include <cmath>
#include <limits>

namespace perception::grae {
namespace {
float Float(double value) {
    Require(std::isfinite(value) && std::abs(value) <= std::numeric_limits<float>::max(),
            "GRAE feature cannot be represented as finite FP32", ErrorCode::InvalidArgument);
    return static_cast<float>(value);
}
Tensor Zeros(std::initializer_list<std::int64_t> shape) {
    std::size_t size = 1;
    for (auto d : shape) size *= static_cast<std::size_t>(d);
    return {shape,std::vector<float>(size,0)};
}
void AtCurrentTime(const ObjectGeometry& g, const FrameHeader& h) {
    ValidateGeometry(g);
    Require(g.header.frame_id == h.frame_id && g.header.timestamp_ns == h.timestamp_ns && g.header.sequence_id == h.sequence_id,
            "Geometry/prediction must use current reference frame/header", ErrorCode::InvalidArgument);
}
std::array<double,10> GeometryValues(const ObjectGeometry& g) {
    return {g.center.x,g.center.y,g.center.z,g.rotation.w,g.rotation.x,g.rotation.y,g.rotation.z,
            g.size_wlh.x,g.size_wlh.y,g.size_wlh.z};
}
std::array<float,12> TemporalValues(const ObjectGeometry& g, std::int64_t current_time) {
    std::array<float,12> values{};
    const auto geometry = GeometryValues(g);
    for (std::size_t k = 0; k < geometry.size(); ++k) values[k] = Float(geometry[k]);
    values[10] = g.score;
    // Both timestamps are validated nonnegative, observation<=current. Subtract
    // int64 nanoseconds first; never round absolute epoch times to float.
    values[11] = Float(static_cast<double>(current_time-g.observation_time_ns)*1e-9);
    return values;
}
template<class F> Status Guard(F work) {
    try { work(); return {}; }
    catch (const Failure& e) { return {e.code,e.what()}; }
    catch (const std::bad_alloc&) { return {ErrorCode::OutOfMemory,"GRAE feature allocation failed"}; }
    catch (const std::exception& e) { return {ErrorCode::InternalError,e.what()}; }
}
void Success(const Status& status) { if (!status.ok()) throw Failure(status.code,status.message); }
} // namespace
Status BuildFeatures(const GeometryFrame& frame, const std::vector<TrackSnapshot>& tracks, Features& output) {
    return Guard([&] {
        Require(!frame.header.frame_id.empty() && frame.header.timestamp_ns >= 0,
                "Invalid feature reference header", ErrorCode::InvalidArgument);
        Require(frame.objects.size() <= 128 && tracks.size() <= 256,
                "GRAE feature capacity exceeded (N<=128, M<=256)", ErrorCode::InvalidArgument);
        for (const auto& object : frame.objects) AtCurrentTime(object,frame.header);
        for (const auto& track : tracks) {
            AtCurrentTime(track.predicted,frame.header);
            for (auto value : track.motion_feature)
                Require(std::isfinite(value), "Non-finite historical Motion Feature", ErrorCode::InvalidArgument);
        }
        const int n = static_cast<int>(frame.objects.size()), m = static_cast<int>(tracks.size());
        Features next;
        next.spatial = {n,Zeros({n,18}),Zeros({n,n,19}),Zeros({n,n})};
        // Zero axes are logical tensors only; Runtime never submits them to TRT.
        next.history = {m,Zeros({n,m,12}),Zeros({m,n}),Zeros({m,128})};
        for (int i = 0; i < n; ++i) {
            const auto& a = frame.objects[i];
            const auto a_values = GeometryValues(a);
            const auto row = static_cast<std::size_t>(i)*18;
            for (std::size_t k = 0; k < 10; ++k) next.spatial.coordinate_info.values[row+k] = Float(a_values[k]);
            next.spatial.coordinate_info.values[row+10] = a.score;
            next.spatial.coordinate_info.values[row+11+a.model_class_index] = 1;
            for (int j = 0; j < n; ++j) {
                const auto& b = frame.objects[j];
                const auto b_values = GeometryValues(b);
                const auto pair = static_cast<std::size_t>(i)*n+j;
                for (std::size_t k = 0; k < 10; ++k)
                    next.spatial.spatial_info.values[pair*19+k] = Float(a_values[k]-b_values[k]);
                next.spatial.spatial_info.values[pair*19+10] = b.score; // score_j, NOT a score difference
                next.spatial.spatial_info.values[pair*19+11+a.model_class_index] += 1;
                next.spatial.spatial_info.values[pair*19+11+b.model_class_index] -= 1;
                const auto distance = Float(std::sqrt(std::hypot(a.center.x-b.center.x,a.center.y-b.center.y,a.center.z-b.center.z)));
                next.spatial.spatial_dist.values[pair] = distance;
                next.spatial.spatial_info.values[pair*19+18] = distance;
            }
        }
        if (m == 0) { output = std::move(next); return; } // first frame: Spatial only
        // Build the two 12D temporary FP32 arrays before subtracting, as upstream.
        std::vector<std::array<float,12>> detection_info, track_info;
        for (const auto& object : frame.objects) detection_info.push_back(TemporalValues(object,frame.header.timestamp_ns));
        for (const auto& track : tracks) track_info.push_back(TemporalValues(track.predicted,frame.header.timestamp_ns));
        for (int j = 0; j < m; ++j) {
            for (std::size_t k = 0; k < 128; ++k) next.history.tracked_feature.values[static_cast<std::size_t>(j)*128+k] = tracks[j].motion_feature[k];
            for (int i = 0; i < n; ++i) {
                const auto pair = (static_cast<std::size_t>(i)*m+j)*12;
                for (std::size_t k = 0; k < 12; ++k)
                    next.history.temporal_info.values[pair+k] = Float(double(detection_info[i][k])-track_info[j][k]);
                const auto& a = frame.objects[i].center;
                const auto& b = tracks[j].predicted.center;
                next.history.temporal_dist.values[static_cast<std::size_t>(j)*n+i] = Float(std::sqrt(std::hypot(a.x-b.x,a.y-b.y)));
            }
        }
        output = std::move(next);
    });
}
Status PrepareInputs(const DetectionResult& detections, const FrameContext& context, const GRAETrackerConfig& config,
                     const std::vector<TrackSnapshot>& tracks, PreparedInput& output) {
    return Guard([&] {
        Require(tracks.size() <= 256, "GRAE M exceeds 256", ErrorCode::InvalidArgument);
        PreparedInput next;
        Success(DetectionsToReference(detections,context,config,next.detections));
        ClassMapping mapping;
        Success(BuildClassMapping(config.object_classes,mapping));
        for (const auto& track : tracks) {
            const auto found = mapping.find(track.predicted.class_id);
            Require(found != mapping.end() && found->second >= 0 && found->second == track.predicted.model_class_index,
                    "History snapshot SDK/model class mapping mismatch", ErrorCode::InvalidArgument);
        }
        Success(BuildFeatures(next.detections,tracks,next.features));
        output = std::move(next);
    });
}
} // namespace perception::grae
