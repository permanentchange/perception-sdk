#include "geometry.hpp"
#include "config.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace perception::grae {
namespace {
constexpr double kPi = 3.14159265358979323846;
bool Finite(const Vector3d& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
Quaterniond Unit(const Quaterniond& q) {
    const double norm = std::hypot(std::hypot(q.w,q.x),std::hypot(q.y,q.z));
    Require(std::isfinite(norm) && std::abs(norm*norm - 1.0) <= 1e-6,
            "Expected finite unit quaternion (wxyz)", ErrorCode::InvalidArgument);
    return {q.w/norm,q.x/norm,q.y/norm,q.z/norm}; // normalize roundoff, never flip sign
}
Quaterniond Multiply(const Quaterniond& a, const Quaterniond& b) {
    return Unit({a.w*b.w-a.x*b.x-a.y*b.y-a.z*b.z,
                 a.w*b.x+a.x*b.w+a.y*b.z-a.z*b.y,
                 a.w*b.y-a.x*b.z+a.y*b.w+a.z*b.x,
                 a.w*b.z+a.x*b.y-a.y*b.x+a.z*b.w});
}
Vector3d Rotate(const Quaterniond& q, const Vector3d& v) {
    const Vector3d t{2*(q.y*v.z-q.z*v.y),2*(q.z*v.x-q.x*v.z),2*(q.x*v.y-q.y*v.x)};
    return {v.x+q.w*t.x+q.y*t.z-q.z*t.y,
            v.y+q.w*t.y+q.z*t.x-q.x*t.z,
            v.z+q.w*t.z+q.x*t.y-q.y*t.x};
}
RigidTransform Checked(const RigidTransform& t) {
    Require(Finite(t.translation), "Non-finite transform translation", ErrorCode::InvalidArgument);
    return {t.translation,Unit(t.rotation)};
}
RigidTransform Inverse(const RigidTransform& t) {
    const auto checked = Checked(t);
    const auto q = checked.rotation;
    const Quaterniond inverse{q.w,-q.x,-q.y,-q.z};
    const auto p = checked.translation;
    const auto translation = Rotate(inverse,{-p.x,-p.y,-p.z});
    Require(Finite(translation), "Inverse transform overflow", ErrorCode::InvalidArgument);
    return {translation,inverse};
}
void Context(const FrameContext& c, const std::string& ego_frame) {
    Require(!ego_frame.empty() && c.header.frame_id == ego_frame && c.header.timestamp_ns >= 0,
            "Invalid Ego frame/header", ErrorCode::InvalidArgument);
    Require(c.ego_pose.has_value(), "GRAE requires EgoPose; no identity fallback", ErrorCode::InvalidArgument);
    const auto& pose = *c.ego_pose;
    Require(pose.timestamp_ns == c.header.timestamp_ns && !pose.reference_frame_id.empty() &&
            pose.reference_frame_id != ego_frame, "Invalid EgoPose time/reference frame", ErrorCode::InvalidArgument);
    (void)Checked(pose.T_reference_from_ego);
}
bool SameHeader(const FrameHeader& a, const FrameHeader& b) {
    return a.timestamp_ns == b.timestamp_ns && a.sequence_id == b.sequence_id && a.frame_id == b.frame_id;
}
void DetectionValid(const Detection& d) {
    const auto& b = d.box;
    const float pi = static_cast<float>(kPi);
    Require(std::isfinite(b.center.x) && std::isfinite(b.center.y) && std::isfinite(b.center.z) &&
            std::isfinite(b.length) && b.length > 0 && std::isfinite(b.width) && b.width > 0 &&
            std::isfinite(b.height) && b.height > 0 && std::isfinite(b.yaw) && b.yaw >= -pi && b.yaw < pi &&
            std::isfinite(d.score) && d.score >= 0 && d.score <= 1 &&
            (!d.velocity || (std::isfinite(d.velocity->x) && std::isfinite(d.velocity->y))),
            "Invalid SDK detection box/score/velocity", ErrorCode::InvalidArgument);
}
ObjectGeometry Transform(const ObjectGeometry& in, const RigidTransform& t, const std::string& source, const std::string& target) {
    ValidateGeometry(in);
    Require(!source.empty() && !target.empty() && in.header.frame_id == source,
            "Geometry transform frame mismatch", ErrorCode::InvalidArgument);
    const auto pose = Checked(t);
    ObjectGeometry out = in;
    out.header.frame_id = target;
    const auto p = Rotate(pose.rotation,in.center);
    out.center = {p.x+pose.translation.x,p.y+pose.translation.y,p.z+pose.translation.z};
    out.rotation = Multiply(pose.rotation,Unit(in.rotation));
    if (out.velocity) out.velocity->value = Rotate(pose.rotation,in.velocity->value);
    ValidateGeometry(out);
    return out;
}
float Float(double value) {
    Require(std::isfinite(value) && std::abs(value) <= std::numeric_limits<float>::max(),
            "Geometry cannot be represented as FP32", ErrorCode::InvalidArgument);
    return static_cast<float>(value);
}
template<class F> Status Guard(F work) {
    try { work(); return {}; }
    catch (const Failure& e) { return {e.code,e.what()}; }
    catch (const std::bad_alloc&) { return {ErrorCode::OutOfMemory,"GRAE geometry allocation failed"}; }
    catch (const std::exception& e) { return {ErrorCode::InternalError,e.what()}; }
}
} // namespace
void ValidateGeometry(const ObjectGeometry& g) {
    Require(!g.header.frame_id.empty() && g.header.timestamp_ns >= 0 && g.observation_time_ns >= 0 &&
            g.observation_time_ns <= g.header.timestamp_ns && Finite(g.center) && Finite(g.size_wlh) &&
            g.size_wlh.x > 0 && g.size_wlh.y > 0 && g.size_wlh.z > 0 &&
            std::isfinite(g.score) && g.score >= 0 && g.score <= 1 &&
            g.model_class_index >= 0 && g.model_class_index < kClassCount && (!g.velocity || Finite(g.velocity->value)),
            "Invalid GRAE geometry/time/class/velocity", ErrorCode::InvalidArgument);
    (void)Unit(g.rotation);
}
Status BuildClassMapping(const ClassTable& table, ClassMapping& output,
                         const std::optional<GRAEClassMapping>& bindings) {
    return Guard([&] {
        Require(!table.empty(), "Empty object_classes", ErrorCode::InvalidConfig);
        Require(!bindings || bindings->size() == table.size(),
                "class_mapping must cover every object class exactly once", ErrorCode::InvalidConfig);
        ClassMapping next;
        std::set<std::string> seen;
        for (const auto& c : table) {
            Require(!c.name.empty() && seen.insert(c.name).second && next.count(c.id) == 0,
                    "Invalid/duplicate object_classes", ErrorCode::InvalidConfig);
            const std::string* model_name = &c.name;
            if (bindings) {
                const auto binding = bindings->find(c.name);
                Require(binding != bindings->end(), "Missing class_mapping entry: " + c.name, ErrorCode::InvalidConfig);
                if (!binding->second) {
                    next.emplace(c.id,-1);
                    continue;
                }
                model_name = &*binding->second;
            }
            const auto it = std::find(kClasses.begin(),kClasses.end(),*model_name);
            Require(!bindings || it != kClasses.end(),
                    "Unknown GRAE model class: " + *model_name, ErrorCode::InvalidConfig);
            next.emplace(c.id,it == kClasses.end() ? -1 : static_cast<int>(it-kClasses.begin()));
        }
        output = std::move(next);
    });
}
Status InverseTransform(const RigidTransform& in, RigidTransform& output) {
    return Guard([&] { auto next = Inverse(in); output = next; });
}
Status TransformGeometry(const ObjectGeometry& in, const RigidTransform& pose, const std::string& source,
                         const std::string& target, ObjectGeometry& output) {
    return Guard([&] { auto next = Transform(in,pose,source,target); output = std::move(next); });
}
Status DetectionsToReference(const DetectionResult& detections, const FrameContext& context,
                             const std::string& ego_frame, const ClassMapping& mapping, GeometryFrame& output) {
    return Guard([&] {
        Context(context,ego_frame);
        Require(SameHeader(detections.header,context.header), "Detection/Context headers differ", ErrorCode::InvalidArgument);
        GeometryFrame next;
        next.header = context.header; next.header.frame_id = context.ego_pose->reference_frame_id;
        for (std::size_t i = 0; i < detections.objects.size(); ++i) {
            const auto& detection = detections.objects[i];
            DetectionValid(detection); // also validate unsupported categories before filtering
            const auto found = mapping.find(detection.class_id);
            Require(found != mapping.end(), "Undeclared detection class_id", ErrorCode::InvalidArgument);
            if (found->second < 0) { next.filtered_detection_indices.push_back(i); continue; }
            Require(next.objects.size() < kMaxDetections, "GRAE N exceeds 128 after class filtering", ErrorCode::InvalidArgument);
            ObjectGeometry object;
            object.header = detections.header;
            const auto& b = detection.box;
            object.center = {b.center.x,b.center.y,b.center.z};
            object.rotation = {std::cos(double(b.yaw)/2),0,0,std::sin(double(b.yaw)/2)};
            object.size_wlh = {b.width,b.length,b.height}; object.score = detection.score;
            object.class_id = detection.class_id; object.model_class_index = found->second;
            object.observation_time_ns = detections.header.timestamp_ns; object.original_detection_index = i;
            if (detection.velocity) object.velocity = Velocity{{detection.velocity->x,detection.velocity->y,0},true};
            next.objects.push_back(Transform(object,context.ego_pose->T_reference_from_ego,ego_frame,next.header.frame_id));
        }
        output = std::move(next);
    });
}
Status DetectionsToReference(const DetectionResult& detections, const FrameContext& context,
                             const GRAETrackerConfig& config, GeometryFrame& output) {
    ClassMapping mapping;
    const auto status = BuildClassMapping(config.object_classes,mapping,config.class_mapping);
    if (!status.ok()) return status;
    return DetectionsToReference(detections,context,config.ego_frame_id,mapping,output);
}
Status GeometryToEgo(const ObjectGeometry& in, const FrameContext& context, const std::string& ego_frame, Detection& output) {
    return Guard([&] {
        Context(context,ego_frame);
        Require(in.header.timestamp_ns == context.header.timestamp_ns && in.header.sequence_id == context.header.sequence_id,
                "Geometry/EgoPose headers differ", ErrorCode::InvalidArgument);
        const auto object = Transform(in,Inverse(context.ego_pose->T_reference_from_ego),context.ego_pose->reference_frame_id,ego_frame);
        const auto up = Rotate(object.rotation,{0,0,1});
        Require(std::hypot(up.x,up.y) <= 1e-6 && std::abs(up.z-1) <= 1e-6,
                "Full orientation is not representable by SDK upright yaw", ErrorCode::UnsupportedFormat);
        const auto axis = Rotate(object.rotation,{1,0,0});
        Require(std::hypot(axis.x,axis.y) > 1e-6, "Degenerate heading projection", ErrorCode::UnsupportedFormat);
        Detection next;
        next.box.center = {Float(object.center.x),Float(object.center.y),Float(object.center.z)};
        next.box.width = Float(object.size_wlh.x); next.box.length = Float(object.size_wlh.y); next.box.height = Float(object.size_wlh.z);
        float yaw = Float(std::atan2(axis.y,axis.x));
        if (yaw >= static_cast<float>(kPi)) yaw = -static_cast<float>(kPi);
        next.box.yaw = yaw;
        next.class_id = object.class_id; next.score = object.score;
        if (object.velocity) next.velocity = Vector2f{Float(object.velocity->value.x),Float(object.velocity->value.y)};
        DetectionValid(next);
        output = std::move(next);
    });
}
} // namespace perception::grae
