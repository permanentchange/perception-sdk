#include "features.hpp"
#include "config.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace perception::grae {
namespace {
float Float(double value) {
    // Construct diagnostics only on the exceptional path (this is called
    // for every pairwise feature element).
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
        throw Failure(ErrorCode::InvalidArgument,"GRAE feature cannot be represented as finite FP32");
    return static_cast<float>(value);
}
void ResizeTensor(Tensor& tensor, std::initializer_list<std::int64_t> shape) {
    std::size_t size = 1;
    for (auto d : shape) size *= static_cast<std::size_t>(d);
    tensor.shape.assign(shape);
    // Existing storage is reused. Every active value is overwritten below;
    // only the one-hot subranges need explicit clearing.
    tensor.values.resize(size);
}
void AtCurrentTime(const ObjectGeometry& g, const FrameHeader& h) {
    ValidateGeometry(g);
    Require(g.header.frame_id == h.frame_id && g.header.timestamp_ns == h.timestamp_ns && g.header.sequence_id == h.sequence_id,
            "Geometry/prediction must use current reference frame/header", ErrorCode::InvalidArgument);
}
std::array<double,kGeometryDimension> GeometryValues(const ObjectGeometry& g) {
    return {g.center.x,g.center.y,g.center.z,g.rotation.w,g.rotation.x,g.rotation.y,g.rotation.z,
            g.size_wlh.x,g.size_wlh.y,g.size_wlh.z};
}
std::array<float,kTemporalDimension> TemporalValues(const ObjectGeometry& g, std::int64_t current_time) {
    std::array<float,kTemporalDimension> values{};
    const auto geometry = GeometryValues(g);
    for (std::size_t k = 0; k < geometry.size(); ++k) values[k] = Float(geometry[k]);
    values[kGeometryDimension] = g.score;
    // Both timestamps are validated nonnegative, observation<=current. Subtract
    // int64 nanoseconds first; never round absolute epoch times to float.
    values[kGeometryDimension+1] = Float(static_cast<double>(current_time-g.observation_time_ns)*1e-9);
    return values;
}
template<class F> Status Guard(F work) {
    try { work(); return {}; }
    catch (const Failure& e) { return {e.code,e.what()}; }
    catch (const std::bad_alloc&) { return {ErrorCode::OutOfMemory,"GRAE feature allocation failed"}; }
    catch (const std::exception& e) { return {ErrorCode::InternalError,e.what()}; }
}
void Success(const Status& status) { if (!status.ok()) throw Failure(status.code,status.message); }
void FillFeatures(const GeometryFrame& frame, const std::vector<TrackSnapshot>& tracks,
                  Features& next, FeatureWorkspace& workspace, Limits limits) {
    Require(!frame.header.frame_id.empty() && frame.header.timestamp_ns >= 0,
            "Invalid feature reference header", ErrorCode::InvalidArgument);
    Require(ValidLimits(limits) && frame.objects.size() <= static_cast<std::size_t>(limits.n) && tracks.size() <= static_cast<std::size_t>(limits.m),
            "GRAE feature capacity exceeds actual profile", ErrorCode::InvalidArgument);
    for (const auto& object : frame.objects) AtCurrentTime(object,frame.header);
    for (const auto& track : tracks) {
        AtCurrentTime(track.predicted,frame.header);
        for (auto value : track.motion_feature)
            if (!std::isfinite(value))
                throw Failure(ErrorCode::InvalidArgument,"Non-finite historical Motion Feature");
    }
    const int n = static_cast<int>(frame.objects.size()), m = static_cast<int>(tracks.size());
    next.spatial.n=n;
    ResizeTensor(next.spatial.coordinate_info,{n,kCoordinateDimension});
    ResizeTensor(next.spatial.spatial_info,{n,n,kSpatialDimension});
    ResizeTensor(next.spatial.spatial_dist,{n,n});
    // Zero axes are logical tensors only; Runtime never submits them to TRT.
    next.history.m=m;
    ResizeTensor(next.history.temporal_info,{n,m,kTemporalDimension});
    ResizeTensor(next.history.temporal_dist,{m,n});
    ResizeTensor(next.history.tracked_feature,{m,kFeatureDimension});
    auto& geometry_values=workspace.geometry_values;
    geometry_values.clear();
    geometry_values.reserve(n);
    for (const auto& object : frame.objects) geometry_values.push_back(GeometryValues(object));
    for (int i = 0; i < n; ++i) {
        const auto& a = frame.objects[i];
        const auto& a_values = geometry_values[i];
        const auto row = static_cast<std::size_t>(i)*kCoordinateDimension;
        for (std::size_t k = 0; k < kGeometryDimension; ++k) next.spatial.coordinate_info.values[row+k] = Float(a_values[k]);
        next.spatial.coordinate_info.values[row+kGeometryDimension] = a.score;
        std::fill_n(next.spatial.coordinate_info.values.begin()+row+kGeometryDimension+1,kClassCount,0.f);
        next.spatial.coordinate_info.values[row+kGeometryDimension+1+a.model_class_index] = 1;
        for (int j = 0; j < n; ++j) {
            const auto& b = frame.objects[j];
            const auto& b_values = geometry_values[j];
            const auto pair = static_cast<std::size_t>(i)*n+j;
            const auto spatial_row = pair*kSpatialDimension;
            for (std::size_t k = 0; k < kGeometryDimension; ++k)
                next.spatial.spatial_info.values[spatial_row+k] = Float(a_values[k]-b_values[k]);
            next.spatial.spatial_info.values[spatial_row+kGeometryDimension] = b.score; // score_j, NOT a score difference
            std::fill_n(next.spatial.spatial_info.values.begin()+spatial_row+kGeometryDimension+1,kClassCount,0.f);
            next.spatial.spatial_info.values[spatial_row+kGeometryDimension+1+a.model_class_index] += 1;
            next.spatial.spatial_info.values[spatial_row+kGeometryDimension+1+b.model_class_index] -= 1;
            const auto distance = Float(std::sqrt(std::hypot(a.center.x-b.center.x,a.center.y-b.center.y,a.center.z-b.center.z)));
            next.spatial.spatial_dist.values[pair] = distance;
            next.spatial.spatial_info.values[spatial_row+kSpatialDimension-1] = distance;
        }
    }
    auto& detection_info=workspace.detection_info;
    auto& track_info=workspace.track_info;
    detection_info.clear();
    track_info.clear();
    if (m == 0) return; // first frame: Spatial only
    // Build the two 12D temporary FP32 arrays before subtracting, as upstream.
    detection_info.reserve(n);
    track_info.reserve(m);
    for (const auto& object : frame.objects) detection_info.push_back(TemporalValues(object,frame.header.timestamp_ns));
    for (const auto& track : tracks) track_info.push_back(TemporalValues(track.predicted,frame.header.timestamp_ns));
    for (int j = 0; j < m; ++j) {
        const auto& motion=tracks[j].motion_feature;
        std::copy(motion.begin(),motion.end(),next.history.tracked_feature.values.begin()+static_cast<std::size_t>(j)*kFeatureDimension);
    }
    // The much larger 12D tensor is [N,M,12]; write its rows contiguously.
    // The distance tensor retains its distinct [M,N] port layout.
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < m; ++j) {
            const auto pair = (static_cast<std::size_t>(i)*m+j)*kTemporalDimension;
            for (std::size_t k = 0; k < kTemporalDimension; ++k)
                next.history.temporal_info.values[pair+k] = Float(double(detection_info[i][k])-track_info[j][k]);
            const auto& a = frame.objects[i].center;
            const auto& b = tracks[j].predicted.center;
            next.history.temporal_dist.values[static_cast<std::size_t>(j)*n+i] = Float(std::sqrt(std::hypot(a.x-b.x,a.y-b.y)));
        }
    }
}
} // namespace
Status BuildFeatures(const GeometryFrame& frame, const std::vector<TrackSnapshot>& tracks, Features& output, Limits limits) {
    return Guard([&] {
        Features next;
        FeatureWorkspace workspace;
        FillFeatures(frame,tracks,next,workspace,limits);
        output = std::move(next);
    });
}
Status PrepareInputsScratch(GeometryFrame geometry, const ClassMapping& mapping,
                            const std::vector<TrackSnapshot>& tracks, PreparedInput& scratch,
                            FeatureWorkspace& workspace, Limits limits) {
    return Guard([&] {
        const auto check_class = [&](const ObjectGeometry& object) {
            const auto found = mapping.find(object.class_id);
            Require(found != mapping.end() && found->second >= 0 && found->second == object.model_class_index,
                    "Geometry SDK/model class mapping mismatch", ErrorCode::InvalidArgument);
        };
        for (const auto& object : geometry.objects) check_class(object);
        for (const auto& track : tracks) check_class(track.predicted);
        FillFeatures(geometry,tracks,scratch.features,workspace,limits);
        scratch.detections = std::move(geometry);
    });
}
Status PrepareInputs(GeometryFrame geometry, const ClassMapping& mapping,
                     const std::vector<TrackSnapshot>& tracks, PreparedInput& output, Limits limits) {
    return Guard([&] {
        PreparedInput next;
        FeatureWorkspace workspace;
        Success(PrepareInputsScratch(std::move(geometry),mapping,tracks,next,workspace,limits));
        output = std::move(next);
    });
}
Status PrepareInputs(const DetectionResult& detections, const FrameContext& context, const GRAETrackerConfig& config,
                     const std::vector<TrackSnapshot>& tracks, PreparedInput& output, Limits limits) {
    return Guard([&] {
        Require(ValidLimits(limits) && tracks.size() <= static_cast<std::size_t>(limits.m), "GRAE history exceeds actual profile", ErrorCode::InvalidArgument);
        ClassMapping mapping;
        Success(BuildClassMapping(config.object_classes,mapping,config.class_mapping));
        GeometryFrame geometry;
        Success(DetectionsToReference(detections,context,config.ego_frame_id,mapping,geometry));
        Success(PrepareInputs(std::move(geometry),mapping,tracks,output,limits));
    });
}
} // namespace perception::grae
