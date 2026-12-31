#include <perception/bevfusion.hpp>
#include <perception/grae_3dmot.hpp>
#include "common/tracking_history.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace perception {
namespace {

Status error(ErrorCode code, const char* message) { return {code, message}; }
Status invalid(const char* message) { return error(ErrorCode::InvalidArgument, message); }
Status config_error(const char* message) { return error(ErrorCode::InvalidConfig, message); }
Status unsupported(const char* message) { return error(ErrorCode::UnsupportedFormat, message); }

template<class F> Status guard(F&& f) {
    try { return f(); }
    catch (const std::bad_alloc&) { return error(ErrorCode::OutOfMemory, "mock allocation failed"); }
    catch (const std::exception&) { return error(ErrorCode::InternalError, "mock internal error"); }
    catch (...) { return error(ErrorCode::InternalError, "mock unknown error"); }
}
bool finite(double x) { return std::isfinite(x); }
bool valid_transform(const RigidTransform& t) {
    const auto& p = t.translation;
    const auto& q = t.rotation;
    const double n = q.w*q.w + q.x*q.x + q.y*q.y + q.z*q.z;
    return finite(p.x) && finite(p.y) && finite(p.z) && finite(n) && std::abs(n-1.0) <= 1e-6;
}
bool same_header(const FrameHeader& a, const FrameHeader& b) {
    return a.timestamp_ns == b.timestamp_ns && a.sequence_id == b.sequence_id && a.frame_id == b.frame_id;
}
bool multiply(std::size_t a, std::size_t b, std::size_t& out) {
    if (b && a > std::numeric_limits<std::size_t>::max()/b) return false;
    out = a*b; return true;
}
std::size_t scalar_bytes(ScalarType t) {
    switch (t) {
    case ScalarType::Int8: case ScalarType::UInt8: return 1;
    case ScalarType::Int16: case ScalarType::UInt16: return 2;
    case ScalarType::Int32: case ScalarType::UInt32: case ScalarType::Float32: return 4;
    case ScalarType::Int64: case ScalarType::UInt64: case ScalarType::Float64: return 8;
    }
    return 0;
}
Status host_buffer(const BufferView& b, std::size_t required) {
    if (b.memory_type != MemoryType::Host && b.memory_type != MemoryType::HostPinned)
        return unsupported("mock accepts CPU buffers only");
    if (b.device_id != -1 || b.size_bytes < required || (b.size_bytes && !b.data))
        return invalid("invalid host buffer");
    return {};
}
Status cloud_ok(const PointCloudView& cloud, const FrameHeader& header) {
    if (!same_header(cloud.header, header)) return invalid("point cloud header mismatch");
    std::size_t bytes = 0;
    if (!cloud.point_stride || !multiply(cloud.point_count, cloud.point_stride, bytes))
        return invalid("invalid point count/stride");
    std::set<std::string> fields;
    for (std::size_t i = 0; i < cloud.fields.size(); ++i) {
        const auto& f = cloud.fields[i];
        const auto width = scalar_bytes(f.scalar_type);
        const auto lower = [](char c) { return c >= 'a' && c <= 'z'; };
        const bool valid_name = !f.name.empty() && lower(f.name.front()) &&
            std::all_of(f.name.begin(), f.name.end(), [&](char c) {
                return lower(c) || (c >= '0' && c <= '9') || c == '_';
            });
        if (!valid_name || !fields.insert(f.name).second || !width ||
            f.offset_bytes > cloud.point_stride || width > cloud.point_stride-f.offset_bytes)
            return invalid("invalid point field");
        if ((f.name == "x" || f.name == "y" || f.name == "z") && f.scalar_type != ScalarType::Float32)
            return unsupported("XYZ must be Float32");
        // Earlier fields have already been validated, so both ends are bounded.
        for (std::size_t j = 0; j < i; ++j) {
            const auto& other = cloud.fields[j];
            if (f.offset_bytes < other.offset_bytes + scalar_bytes(other.scalar_type) &&
                other.offset_bytes < f.offset_bytes + width)
                return invalid("overlapping point fields");
        }
    }
    if (!fields.count("x") || !fields.count("y") || !fields.count("z")) return invalid("missing XYZ");
    return host_buffer(cloud.buffer, bytes);
}
bool calibration_ok(const CameraCalibration& c) {
    return !c.camera_id.empty() && c.image_width && c.image_height && finite(c.fx) && finite(c.fy) &&
        c.fx > 0 && c.fy > 0 && finite(c.cx) && finite(c.cy) && valid_transform(c.T_ego_from_camera);
}
Status images_ok(const FrameBundle& frame, const BEVFusionConfig& config) {
    if (frame.images.size() != config.cameras.size()) return invalid("camera count mismatch");
    std::set<std::string> ids, alignments;
    for (const auto& a : frame.context.camera_alignments) {
        if (!valid_transform(a.T_ego_ref_from_camera) || !alignments.insert(a.camera_id).second)
            return invalid("invalid camera alignment");
    }
    for (const auto& image : frame.images) {
        if (!ids.insert(image.camera_id).second) return invalid("duplicate camera ID");
        const auto c = std::find_if(config.cameras.begin(), config.cameras.end(), [&](const auto& x) {
            return x.camera_id == image.camera_id;
        });
        if (c == config.cameras.end() || image.width != c->image_width || image.height != c->image_height)
            return invalid("camera ID or dimensions mismatch");
        if (image.timestamp_ns != frame.context.header.timestamp_ns && !alignments.count(image.camera_id))
            return invalid("mock requires equal camera timestamp or alignment");
        if (image.pixel_format != PixelFormat::RGB8 && image.pixel_format != PixelFormat::BGR8)
            return unsupported("mock supports RGB8/BGR8 only");
        std::size_t row = 0, preceding = 0;
        if (image.planes.size() != 1 || !multiply(image.width, 3, row)) return invalid("invalid image planes");
        const auto& p = image.planes.front();
        if (p.row_stride_bytes < row || !multiply(image.height-1, p.row_stride_bytes, preceding) ||
            preceding > std::numeric_limits<std::size_t>::max()-row) return invalid("invalid image stride");
        auto s = host_buffer(p.buffer, preceding+row);
        if (!s.ok()) return s;
    }
    for (const auto& id : alignments) if (!ids.count(id)) return invalid("unknown alignment camera");
    return {};
}
bool pose_ok(const FrameContext& c) {
    return c.ego_pose && c.ego_pose->timestamp_ns == c.header.timestamp_ns &&
        !c.ego_pose->reference_frame_id.empty() && valid_transform(c.ego_pose->T_reference_from_ego);
}
bool box_ok(const Box3D& b) {
    return finite(b.center.x) && finite(b.center.y) && finite(b.center.z) && finite(b.length) &&
        finite(b.width) && finite(b.height) && b.length > 0 && b.width > 0 && b.height > 0 &&
        finite(b.yaw) && b.yaw >= -3.14159265358979323846f && b.yaw < 3.14159265358979323846f;
}
bool classes_ok(const ClassTable& table) {
    std::set<std::int32_t> ids;
    std::set<std::string> names;
    if (table.empty()) return false;
    for (const auto& c : table)
        if (c.name.empty() || !ids.insert(c.id).second || !names.insert(c.name).second) return false;
    return true;
}

class MockFusion final : public IBEVFusion {
public:
    explicit MockFusion(BEVFusionConfig config) : config_(std::move(config)) {
        for (const auto& c : config_.cameras) cameras_.push_back(c.camera_id);
    }
    Status Infer(const FrameBundle& frame, BEVFusionResult& result) override {
        return guard([&]() -> Status {
            const auto& h = frame.context.header;
            if (h.frame_id != config_.ego_frame_id) return invalid("expected Ego frame");
            if (frame.context.ego_pose && !pose_ok(frame.context)) return invalid("invalid Ego pose");
            auto s = cloud_ok(frame.point_cloud, h); if (!s.ok()) return s;
            s = images_ok(frame, config_); if (!s.ok()) return s;
            // Deliberately synthetic; never infer obstacles from sensor bytes.
            BEVFusionResult next;
            next.detection.header = h;
            if (frame.point_cloud.point_count) {
                next.detection.objects.push_back({{{5,0,0.8f},4,2,1.6f,0},1,0.75f,Vector2f{0,0}});
            }
            auto labels = std::make_shared<const std::vector<std::uint8_t>>(
                std::initializer_list<std::uint8_t>{
                    255,255,255,255, 255,255,0,255, 255,255,255,255,
                    255,255,255,1,   255,255,255,255, 2,255,255,255});
            next.occupancy = {h, {-2,-3,-1}, {0.5f,1,0.25f}, 2,3,4,
                Buffer(std::shared_ptr<const void>(labels, labels->data()), labels->size())};
            result = std::move(next);
            return {};
        });
    }
    const ClassTable& object_classes() const noexcept override { return objects_; }
    const ClassTable& occupancy_classes() const noexcept override { return occupancy_; }
    const std::vector<std::string>& required_camera_ids() const noexcept override { return cameras_; }
private:
    BEVFusionConfig config_;
    const ClassTable objects_{{1,"car"},{2,"pedestrian"}};
    const ClassTable occupancy_{{0,"Free"},{1,"car"},{2,"road"},{255,"Unknown"}};
    std::vector<std::string> cameras_;
};

class MockTracker final : public ITracker {
public:
    explicit MockTracker(GRAETrackerConfig config) : config_(std::move(config)), history_(config_.history.duration_sec) {
        for (const auto& c : config_.object_classes)
            if (c.name == "car" || c.name == "pedestrian") supported_.push_back(c.id);
    }
    Status Update(const DetectionResult& detections, const FrameContext& context, TrackingResult& result) override {
        if (failed_) return error(ErrorCode::InvalidState, "Reset required for invalid tracker state");
        return guard([&]() -> Status {
            const auto& h = context.header;
            if (h.frame_id != config_.ego_frame_id || !same_header(h,detections.header) || !pose_ok(context))
                return invalid("invalid tracking header or pose");
            if (last_time_ && (h.timestamp_ns <= *last_time_ || context.ego_pose->reference_frame_id != reference_))
                return invalid("non-increasing time or reference changed");
            TrackingResult next; next.header = h;
            auto next_id = next_id_;
            std::vector<bool> used(previous_.size(), false);
            for (const auto& d : detections.objects) {
                const auto known = std::any_of(config_.object_classes.begin(), config_.object_classes.end(),
                    [&](const auto& c) { return c.id == d.class_id; });
                if (!known || !box_ok(d.box) || !finite(d.score) || d.score < 0 || d.score > 1 ||
                    (d.velocity && (!finite(d.velocity->x) || !finite(d.velocity->y)))) return invalid("invalid detection");
                if (std::find(supported_.begin(), supported_.end(), d.class_id) == supported_.end()) continue;
                // Test fixture only: exact centre/class matches on consecutive frames.
                std::uint64_t id = 0;
                for (std::size_t i=0; i<previous_.size(); ++i) {
                    const auto& p = previous_[i];
                    if (!used[i] && p.class_id == d.class_id && p.box.center.x == d.box.center.x &&
                        p.box.center.y == d.box.center.y && p.box.center.z == d.box.center.z) {
                        id = p.track_id; used[i] = true; break;
                    }
                }
                if (!id) {
                    if (next_id == std::numeric_limits<std::uint64_t>::max()) {
                        failed_ = true;
                        return error(ErrorCode::InvalidState, "mock ID exhausted; Reset required");
                    }
                    id = next_id++;
                }
                next.objects.push_back({id,d.box,d.class_id,d.score,d.velocity});
            }
            auto history=history_.Prepare(next,*context.ego_pose);
            auto previous = next.objects;
            auto reference = context.ego_pose->reference_frame_id;
            // Commit only after every potentially allocating operation succeeds.
            static_assert(std::is_nothrow_move_assignable_v<decltype(previous_)>);
            static_assert(std::is_nothrow_move_assignable_v<decltype(reference_)>);
            static_assert(std::is_nothrow_move_assignable_v<TrackingResult>);
            history_.Commit(history);
            previous_ = std::move(previous); reference_ = std::move(reference);
            next_id_ = next_id; last_time_ = h.timestamp_ns;
            result = std::move(next);
            return {};
        });
    }
    Status Reset() override {
        history_.Reset(); previous_.clear(); reference_.clear(); last_time_.reset(); next_id_=1; failed_=false; return {};
    }
    const ClassTable& object_classes() const noexcept override { return config_.object_classes; }
    const std::vector<std::int32_t>& supported_class_ids() const noexcept override { return supported_; }
private:
    GRAETrackerConfig config_;
    std::vector<std::int32_t> supported_;
    std::vector<TrackedObject> previous_;
    detail::TrackingHistory history_;
    std::optional<std::int64_t> last_time_;
    std::string reference_;
    std::uint64_t next_id_{1};
    bool failed_{false};
};

} // namespace

Status LoadBEVFusionConfig(const std::string&, BEVFusionConfig&) {
    return unsupported("TEST-ONLY mock: construct typed config; YAML loader not implemented");
}
Status LoadGRAETrackerConfig(const std::string&, GRAETrackerConfig&) {
    return unsupported("TEST-ONLY mock: construct typed config; YAML loader not implemented");
}
Status LoadGRAETrackerConfig(const std::string& path,GRAETrackerConfig& output,const std::string&) {return LoadGRAETrackerConfig(path,output);}
Status CreateBEVFusion(const BEVFusionConfig& c, std::unique_ptr<IBEVFusion>& instance) {
    return guard([&]() -> Status {
        if (c.model_config_path != "mock://bevfusion" || c.device_id < 0 || c.ego_frame_id.empty() || c.cameras.empty())
            return config_error("TEST-ONLY mock requires mock://bevfusion, device and cameras");
        if (c.occupancy_memory_type != MemoryType::Host) return unsupported("mock OCC output is Host only");
        std::set<std::string> ids;
        for (const auto& camera : c.cameras)
            if (!calibration_ok(camera) || !ids.insert(camera.camera_id).second) return config_error("invalid camera calibration");
        instance = std::make_unique<MockFusion>(c); return {};
    });
}
Status CreateGRAETracker(const GRAETrackerConfig& c, std::unique_ptr<ITracker>& instance) {
    return guard([&]() -> Status {
        if (c.model.spatial_engine_path != "mock://grae_3dmot" || c.model.temporal_engine_path != "mock://grae_3dmot" || c.device_id < 0 || c.ego_frame_id.empty() || !classes_ok(c.object_classes))
            return config_error("TEST-ONLY mock requires mock://grae_3dmot and valid class table");
        if (c.class_mapping) return unsupported("TEST-ONLY mock does not implement GRAE class_mapping");
        const GRAETrackerConfig defaults;
        const auto& a=c.association;const auto& d=defaults.association;
        const auto& l=c.lifecycle;const auto& e=defaults.lifecycle;
        if (!detail::ValidHistoryDuration(c.history.duration_sec)) return config_error("Invalid history.duration_sec");
        if (a.high_score_threshold!=d.high_score_threshold ||
            a.high_score_cost_limit!=d.high_score_cost_limit || a.low_score_cost_limit!=d.low_score_cost_limit ||
            a.neural_affinity_weight!=d.neural_affinity_weight || a.distance_scale_m!=d.distance_scale_m ||
            l.new_track_score_threshold!=e.new_track_score_threshold || l.max_missed_frames!=e.max_missed_frames ||
            l.prediction_output_frames!=e.prediction_output_frames || l.predicted_score_scale!=e.predicted_score_scale)
            return {ErrorCode::NotSupported,"TEST-ONLY mock does not implement GRAE algorithm parameters"};
        auto next = std::make_unique<MockTracker>(c);
        if (next->supported_class_ids().empty()) return config_error("no supported mock class");
        instance = std::move(next); return {};
    });
}
} // namespace perception
