#include "algorithms/grae_3dmot/features.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace perception;
using namespace perception::grae;
constexpr double kPi = 3.14159265358979323846;
constexpr std::int64_t kTime = 1700000000123456789LL;
void Expect(bool condition, const char* text) { if (!condition) throw std::runtime_error(text); }
void Near(double value, double expected, double tolerance = 1e-6) {
    if (!(std::abs(value-expected) <= tolerance))
        throw std::runtime_error("expected " + std::to_string(expected) + ", got " + std::to_string(value));
}
void Success(const Status& s) { if (!s.ok()) throw std::runtime_error(s.message); }
GRAETrackerConfig Config() {
    GRAETrackerConfig c;
    c.object_classes = {{-42,"car"},{5,"pedestrian"},{0,"truck"},{9,"barrier"},
                        {19,"bicycle"},{12,"bus"},{8,"motorcycle"},{30,"trailer"}};
    return c;
}
FrameContext Context() {
    FrameContext c; c.header = {kTime,17,"ego"};
    c.ego_pose = EgoPose{kTime,"local_reference",{}};
    return c;
}
DetectionResult Detections(const FrameContext& c) {
    return {c.header, {{{{0,0,0},4,2,1,0},-42,0.2f,std::nullopt},
                       {{{3,4,12},2,1,3,static_cast<float>(kPi/2)},5,0.7f,std::nullopt}}};
}
void GeometryTest() {
    const auto config = Config();
    ClassMapping extremes;
    Success(BuildClassMapping({{-1,"car"},{std::numeric_limits<std::int32_t>::min(),"pedestrian"},
                               {std::numeric_limits<std::int32_t>::max(),"barrier"}},extremes));
    Expect(extremes.at(-1)==0 && extremes.at(std::numeric_limits<std::int32_t>::min())==1 &&
           extremes.at(std::numeric_limits<std::int32_t>::max())==-1,"signed business IDs are independent of model sentinels");
    ClassMapping mapping;
    Success(BuildClassMapping(config.object_classes,mapping));
    Expect(mapping.at(-42)==0 && mapping.at(5)==1 && mapping.at(0)==6 && mapping.at(9)==-1 &&
           mapping.at(19)==2 && mapping.at(12)==3 && mapping.at(8)==4 && mapping.at(30)==5,"class mapping order");
    auto c = Context();
    const double h = std::sqrt(0.5);
    c.ego_pose->T_reference_from_ego = {{10,-5,2},{h,0,0,h}};
    auto detections = Detections(c);
    detections.objects[0].box.center = {1,2,3};
    detections.objects[0].velocity = Vector2f{2,1};
    auto unsupported = detections.objects[1]; unsupported.class_id = 9;
    detections.objects.insert(detections.objects.begin()+1,unsupported);
    GeometryFrame g;
    Success(DetectionsToReference(detections,c,config,g));
    Expect(g.header.frame_id == "local_reference" && g.objects.size()==2 && g.filtered_detection_indices==std::vector<std::size_t>({1}),"filter/frame");
    const auto& a = g.objects[0];
    Expect(a.original_detection_index==0 && g.objects[1].original_detection_index==2 && a.class_id==-42 && a.model_class_index==0,"index/class preservation");
    Near(a.center.x,8); Near(a.center.y,-4); Near(a.center.z,5);
    Near(a.rotation.w,h); Near(a.rotation.x,0); Near(a.rotation.y,0); Near(a.rotation.z,h);
    Near(a.size_wlh.x,2); Near(a.size_wlh.y,4); Near(a.size_wlh.z,1);
    Expect(a.observation_time_ns==kTime && a.header.timestamp_ns==kTime,"time preservation");
    Expect(a.velocity && a.velocity->source_plane_assumption && !g.objects[1].velocity,"velocity known/unknown");
    Near(a.velocity->value.x,-1); Near(a.velocity->value.y,2); Near(a.velocity->value.z,0);
    Detection ego;
    Success(GeometryToEgo(a,c,"ego",ego));
    Near(ego.box.center.x,1); Near(ego.box.center.y,2); Near(ego.box.center.z,3); Near(ego.box.yaw,0);
    Near(ego.box.length,4); Near(ego.box.width,2); Near(ego.velocity->x,2); Near(ego.velocity->y,1);
    RigidTransform inverse;
    Success(InverseTransform(c.ego_pose->T_reference_from_ego,inverse));
    Near(inverse.translation.x,5); Near(inverse.translation.y,10); Near(inverse.translation.z,-2);
    ObjectGeometry roundtrip;
    Success(TransformGeometry(a,inverse,"local_reference","ego",roundtrip)); Near(roundtrip.center.x,1);
    // Full nonplanar pose is preserved internally and inverted before upright export.
    c.ego_pose->T_reference_from_ego = {{1,2,3},{h,h,0,0}};
    Success(DetectionsToReference(detections,c,config,g));
    Near(g.objects[0].rotation.x,h); Near(g.objects[0].center.y,-1); Near(g.objects[0].center.z,5);
    // Noncommuting rotations: q_reference_from_ego * q_ego_from_box.
    Near(g.objects[1].rotation.w,0.5); Near(g.objects[1].rotation.x,0.5);
    Near(g.objects[1].rotation.y,-0.5); Near(g.objects[1].rotation.z,0.5);
    Near(g.objects[0].velocity->value.y,0); Near(g.objects[0].velocity->value.z,1);
    Success(GeometryToEgo(g.objects[0],c,"ego",ego)); Near(ego.box.center.y,2); Near(ego.box.yaw,0);
    auto identity = Context();
    const auto old_center = ego.box.center;
    Expect(GeometryToEgo(g.objects[0],identity,"ego",ego).code==ErrorCode::UnsupportedFormat,"tilt must not become yaw");
    Near(ego.box.center.x,old_center.x);
    auto neg = g.objects[0];
    neg.rotation = {-h,-h,0,0};
    ObjectGeometry transformed;
    Success(TransformGeometry(neg,{},"local_reference","other_reference",transformed));
    Near(transformed.rotation.w,-h); Near(transformed.rotation.x,-h); // no q/-q canonicalization
    auto bad = c; bad.ego_pose.reset();
    Expect(!DetectionsToReference(detections,bad,config,g).ok(),"missing pose");
    bad=c; bad.ego_pose->timestamp_ns--;
    Expect(!DetectionsToReference(detections,bad,config,g).ok(),"pose timestamp");
    bad=c; bad.ego_pose->T_reference_from_ego.rotation={0,0,0,0};
    Expect(!DetectionsToReference(detections,bad,config,g).ok(),"invalid quaternion");
    bad=c; bad.ego_pose->T_reference_from_ego.translation.x=std::numeric_limits<double>::infinity();
    Expect(!DetectionsToReference(detections,bad,config,g).ok(),"nonfinite pose");
    bad=c; bad.ego_pose->reference_frame_id="";
    Expect(!DetectionsToReference(detections,bad,config,g).ok(),"empty reference");
    auto wrong = detections; wrong.header.sequence_id++;
    Expect(!DetectionsToReference(wrong,c,config,g).ok(),"sequence mismatch");
    wrong=detections; wrong.header.timestamp_ns--;
    Expect(!DetectionsToReference(wrong,c,config,g).ok(),"detection time mismatch");
    wrong=detections; wrong.header.frame_id="lidar";
    Expect(!DetectionsToReference(wrong,c,config,g).ok(),"frame mismatch");
    wrong=detections; wrong.objects[0].class_id=999;
    Expect(DetectionsToReference(wrong,c,config,g).code==ErrorCode::InvalidArgument,"unknown class");
    for (int kind=0;kind<4;++kind) {
        wrong=detections;
        if (kind==0) wrong.objects[0].box.length=-1;
        if (kind==1) wrong.objects[0].score=std::numeric_limits<float>::quiet_NaN();
        if (kind==2) wrong.objects[0].box.yaw=static_cast<float>(kPi);
        if (kind==3) wrong.objects[0].velocity=Vector2f{0,std::numeric_limits<float>::infinity()};
        Expect(!DetectionsToReference(wrong,c,config,g).ok(),"invalid detection");
    }
    const auto old_map=mapping;
    auto duplicate=config.object_classes; duplicate.push_back({-42,"unknown"});
    Expect(BuildClassMapping(duplicate,mapping).code==ErrorCode::InvalidConfig && mapping==old_map,"transactional duplicate class validation");
    std::cout << "PASS geometry transforms, upright boundary, metadata and class mapping\n";
}
void ExplicitMappingTest() {
    auto config=Config();
    config.object_classes={{-42,"road_user"},{5,"walking"},{9,"pedestrian"},{77,"rider"}};
    config.class_mapping=GRAEClassMapping{{"road_user","car"},{"walking","pedestrian"},
                                         {"pedestrian",std::nullopt},{"rider","pedestrian"}};
    const auto c=Context();
    auto detections=Detections(c);
    auto ignored=detections.objects.back(); ignored.class_id=9;
    auto rider=detections.objects.back(); rider.class_id=77;
    detections.objects.push_back(ignored);
    detections.objects.push_back(rider);
    ClassMapping mapping;
    Success(BuildClassMapping(config.object_classes,mapping,config.class_mapping));
    Expect(mapping==ClassMapping({{-42,0},{5,1},{9,-1},{77,1}}),"explicit model indices");
    PreparedInput prepared;
    Success(PrepareInputs(detections,c,config,{},prepared));
    const auto& frame=prepared.detections;
    Expect(frame.objects.size()==3 && frame.filtered_detection_indices==std::vector<std::size_t>({2}),
           "explicit null overrides exact-name matching");
    Expect(frame.objects[0].class_id==-42 && frame.objects[1].class_id==5 &&
           frame.objects[2].class_id==77 && frame.objects[2].original_detection_index==3,
           "input IDs and source indices survive mapping");
    const auto& coord=prepared.features.spatial.coordinate_info;
    for (int row=0;row<3;++row)
        for (int cls=0;cls<kClassCount;++cls)
            Near(coord.values[row*kCoordinateDimension+kGeometryDimension+1+cls],
                 cls==(row==0?0:1)?1:0,0);
    Detection ego;
    Success(GeometryToEgo(frame.objects[2],c,"ego",ego));
    Expect(ego.class_id==77,"public result must not return the model index");
    GeometryFrame standalone;
    Success(DetectionsToReference(detections,c,config,standalone));
    Expect(standalone.objects.size()==3 && standalone.objects[2].model_class_index==1,
           "standalone geometry uses configured mapping");
    const auto old=mapping;
    for (int kind=0;kind<5;++kind) {
        auto bad=config;
        if (kind==0) bad.class_mapping->clear();
        if (kind==1) bad.class_mapping->erase("walking");
        if (kind==2) {bad.class_mapping->erase("walking");bad.class_mapping->emplace("typo","pedestrian");}
        if (kind==3) bad.class_mapping->at("walking")="not_a_model_class";
        if (kind==4) bad.object_classes.back().id=-42;
        Expect(BuildClassMapping(bad.object_classes,mapping,bad.class_mapping).code==ErrorCode::InvalidConfig &&
               mapping==old,"invalid mapping preserves resolved output");
    }
    auto invalid=detections;invalid.objects[2].box.length=0;
    Expect(DetectionsToReference(invalid,c,config,standalone).code==ErrorCode::InvalidArgument &&
           standalone.objects.size()==3,"filtered detection still validated");
    invalid=detections;invalid.objects[2].class_id=999;
    Expect(DetectionsToReference(invalid,c,config,standalone).code==ErrorCode::InvalidArgument,
           "undeclared class is not a filtered class");
    for (auto& entry:*config.class_mapping) entry.second.reset();
    Success(PrepareInputs(detections,c,config,{},prepared));
    Expect(prepared.detections.objects.empty() && prepared.detections.filtered_detection_indices.size()==4,
           "all explicitly unsupported classes remain legal");
    std::cout<<"PASS explicit class mapping, one-hot, filtering, original IDs and transactional validation\n";
}
void FeatureTest() {
    const auto c=Context(); const auto config=Config(); const auto detections=Detections(c);
    PreparedInput prepared;
    Success(PrepareInputs(detections,c,config,{},prepared));
    auto frame=prepared.detections;
    std::vector<TrackSnapshot> tracks(3);
    for (std::size_t j=0;j<tracks.size();++j) {
        tracks[j].predicted=frame.objects[0];
        tracks[j].predicted.observation_time_ns=kTime-500000000;
        for (std::size_t k=0;k<128;++k) tracks[j].motion_feature[k]=static_cast<float>(j*128+k)/512;
    }
    tracks[0].predicted.center={3,4,100}; tracks[0].predicted.score=0.1f; tracks[0].predicted.observation_time_ns=kTime-1250000000;
    tracks[1].predicted.center={0,9,-50}; tracks[1].predicted.observation_time_ns=kTime-1;
    tracks[2].predicted.center={16,0,3};
    Success(PrepareInputs(detections,c,config,tracks,prepared));
    const auto& s=prepared.features.spatial; const auto& t=prepared.features.history;
    Expect(s.coordinate_info.shape==std::vector<std::int64_t>({2,18}) && s.spatial_info.shape==std::vector<std::int64_t>({2,2,19}),"spatial shape");
    const std::array<double,18> expected{0,0,0,1,0,0,0,2,4,1,0.2,1,0,0,0,0,0,0};
    for (std::size_t k=0;k<18;++k) Near(s.coordinate_info.values[k],expected[k]);
    const double h=std::sqrt(0.5);
    const std::array<double,19> pair{-3,-4,-12,1-h,0,0,-h,1,2,-2,0.7,1,-1,0,0,0,0,0,std::sqrt(13.0)};
    for (std::size_t k=0;k<19;++k) Near(s.spatial_info.values[19+k],pair[k]);
    Near(s.spatial_info.values[10],0.2); Near(s.spatial_info.values[2*19+10],0.2); Near(s.spatial_dist.values[1],std::sqrt(13.0));
    Expect(t.temporal_info.shape==std::vector<std::int64_t>({2,3,12}) && t.temporal_dist.shape==std::vector<std::int64_t>({3,2}),"temporal M,N shape");
    const std::array<double,12> first_pair{-3,-4,-100,0,0,0,0,0,0,0,0.1,-1.25};
    for (std::size_t k=0;k<12;++k) Near(t.temporal_info.values[k],first_pair[k]);
    Near(t.temporal_info.values[12+11],-1e-9,1e-15); // epoch nanoseconds must not lose a 1 ns delta
    Near(t.temporal_dist.values[0],std::sqrt(5.0)); Near(t.temporal_dist.values[1],0);
    Near(t.temporal_dist.values[2],3); Near(t.temporal_dist.values[3],std::sqrt(std::sqrt(34.0)));
    for (std::size_t j=0;j<3;++j) for (std::size_t k=0;k<128;++k)
        Near(t.tracked_feature.values[j*128+k],tracks[j].motion_feature[k],0);
    Features features;
    frame.objects[0].observation_time_ns=kTime-250000000;
    Success(BuildFeatures(frame,tracks,features)); Near(features.history.temporal_info.values[11],-1.0);
    Success(BuildFeatures(frame,{},features));
    Expect(features.history.temporal_info.shape==std::vector<std::int64_t>({2,0,12}) && features.history.tracked_feature.values.empty(),"M=0");
    frame.objects.clear(); Success(BuildFeatures(frame,tracks,features));
    Expect(features.spatial.coordinate_info.shape==std::vector<std::int64_t>({0,18}) && features.history.temporal_dist.shape==std::vector<std::int64_t>({3,0}),"N=0 M>0");
    Success(BuildFeatures(frame,{},features)); Expect(features.history.temporal_info.values.empty(),"N=M=0");
    const auto unchanged=prepared.features.spatial.coordinate_info.values;
    Expect(PrepareInputs(detections,c,config,{},prepared,{1,64}).code==ErrorCode::InvalidArgument &&
           prepared.features.spatial.coordinate_info.values==unchanged,"actual N profile preserves output");
    Expect(PrepareInputs(detections,c,config,tracks,prepared,{8,2}).code==ErrorCode::InvalidArgument &&
           prepared.features.spatial.coordinate_info.values==unchanged,"actual M profile preserves output");
    for (int kind=0;kind<6;++kind) {
        auto bad=tracks;
        if (kind==0) bad[0].predicted.observation_time_ns=kTime+1;
        if (kind==1) bad[0].predicted.header.timestamp_ns--;
        if (kind==2) bad[0].predicted.header.frame_id="another_reference";
        if (kind==3) bad[0].predicted.model_class_index=6;
        if (kind==4) bad[0].motion_feature[37]=std::numeric_limits<float>::quiet_NaN();
        if (kind==5) bad[0].predicted.center.x=std::numeric_limits<double>::max();
        Expect(!PrepareInputs(detections,c,config,bad,prepared).ok(),"bad history accepted");
        Expect(prepared.features.spatial.coordinate_info.values==unchanged,"failed prepare changed output");
    }
    auto too_many=detections; too_many.objects.assign(129,detections.objects[0]);
    Expect(!PrepareInputs(too_many,c,config,{},prepared).ok(),"N overflow");
    auto too_many_tracks=tracks; too_many_tracks.resize(257,tracks[0]);
    Expect(!PrepareInputs(detections,c,config,too_many_tracks,prepared).ok(),"M overflow");
    frame=prepared.detections; frame.objects.resize(129,frame.objects[0]);
    Expect(!BuildFeatures(frame,{},features).ok(),"direct geometry N overflow");
    // Capacity applies to supported detections; filtering preserves original indices.
    too_many.objects.assign(129,detections.objects[0]);
    for (auto& object:too_many.objects) object.class_id=9;
    Success(PrepareInputs(too_many,c,config,{},prepared));
    Expect(prepared.detections.objects.empty() && prepared.detections.filtered_detection_indices.size()==129,"all unsupported filtering");
    std::cout << "PASS exact Spatial/Temporal layout, fourth-root distances, nanosecond deltas, empty/capacity/errors\n";
}
// Check every port against the scalar formulas and original rounding order,
// independently of the production loop order/caches. Include asymmetric and
// maximum profiles, all classes, negative quaternion signs and 1ns ages.
void ExactFeatureTest() {
    const auto c=Context();
    GeometryFrame seed;
    Success(DetectionsToReference(Detections(c),c,Config(),seed));
    ClassMapping mapping;
    Success(BuildClassMapping(Config().object_classes,mapping));
    int phase=0;
    auto geometry=[&](int i) {
        auto g=seed.objects[0];
        g.center={16777216.0+0.125*i, -25.0+0.75*i, (i%5)*0.125};
        const double angle=0.013*i,sign=i%2 ? -1.0 : 1.0;
        g.rotation={sign*std::cos(angle),0,0,sign*std::sin(angle)};
        g.size_wlh={1.25+0.01*i,2.75+0.02*i,1.5};
        g.score=static_cast<float>(i%11)/10;
        g.model_class_index=(i+phase)%kClassCount;
        const std::array<int,kClassCount> ids{-42,5,19,12,8,30,0};
        g.class_id=ids[g.model_class_index];
        g.observation_time_ns=kTime-i;
        return g;
    };
    auto values=[](const ObjectGeometry& g) {
        return std::array<double,kGeometryDimension>{g.center.x,g.center.y,g.center.z,
            g.rotation.w,g.rotation.x,g.rotation.y,g.rotation.z,
            g.size_wlh.x,g.size_wlh.y,g.size_wlh.z};
    };
    auto temporal=[&](const ObjectGeometry& g) {
        std::array<float,kTemporalDimension> result{};
        const auto v=values(g);
        for (std::size_t k=0;k<v.size();++k) result[k]=static_cast<float>(v[k]);
        result[10]=g.score;
        result[11]=static_cast<float>(static_cast<double>(kTime-g.observation_time_ns)*1e-9);
        return result;
    };
    auto equal=[](float actual,float expected) {
        Expect(actual==expected && (actual!=0 || std::signbit(actual)==std::signbit(expected)),
               "exact feature value/zero sign mismatch");
    };
    Features features;
    FeatureWorkspace workspace;
    PreparedInput scratch;
    for (const auto axes : {std::array<int,2>{0,0}, {0,256}, {128,0}, {7,3}, {1,2}, {128,256}, {3,1}, {128,256}, {0,0}}) {
        ++phase; // change classes even when storage and axes are reused
        const int n=axes[0],m=axes[1];
        auto frame=seed;
        frame.objects.clear();
        for (int i=0;i<n;++i) frame.objects.push_back(geometry(i));
        std::vector<TrackSnapshot> tracks(m);
        for (int j=0;j<m;++j) {
            tracks[j].predicted=geometry(j+1);
            for (int k=0;k<kFeatureDimension;++k)
                tracks[j].motion_feature[k]=static_cast<float>(j-k)/256;
        }
        Success(BuildFeatures(frame,tracks,features));
        Success(PrepareInputsScratch(frame,mapping,tracks,scratch,workspace,{}));
        const auto& s=scratch.features.spatial;
        const auto& h=scratch.features.history;
        const Tensor* actual[]={&s.coordinate_info,&s.spatial_info,&s.spatial_dist,
                                &h.temporal_info,&h.temporal_dist,&h.tracked_feature};
        const Tensor* expected[]={&features.spatial.coordinate_info,&features.spatial.spatial_info,&features.spatial.spatial_dist,
                                  &features.history.temporal_info,&features.history.temporal_dist,&features.history.tracked_feature};
        for (int k=0;k<6;++k)
            Expect(actual[k]->shape==expected[k]->shape && actual[k]->values==expected[k]->values,
                   "reused scratch equals owning feature construction");
        auto shape=[](const Tensor& tensor,std::initializer_list<std::int64_t> expected) {
            std::size_t count=1;
            for (const auto dim:expected) count*=static_cast<std::size_t>(dim);
            Expect(tensor.shape==std::vector<std::int64_t>(expected) && tensor.values.size()==count,
                   "exact feature shape and count");
        };
        Expect(s.n==n && h.m==m,"exact feature axes");
        shape(s.coordinate_info,{n,18});shape(s.spatial_info,{n,n,19});shape(s.spatial_dist,{n,n});
        shape(h.temporal_info,{n,m,12});shape(h.temporal_dist,{m,n});shape(h.tracked_feature,{m,128});
        for (int i=0;i<n;++i) {
            const auto& a=frame.objects[i];
            const auto av=values(a);
            const auto co=static_cast<std::size_t>(i)*18;
            for (int k=0;k<10;++k) equal(s.coordinate_info.values[co+k],static_cast<float>(av[k]));
            equal(s.coordinate_info.values[co+10],a.score);
            for (int k=0;k<kClassCount;++k) equal(s.coordinate_info.values[co+11+k],k==a.model_class_index?1.f:0.f);
            for (int j=0;j<n;++j) {
                const auto& b=frame.objects[j];
                const auto bv=values(b);
                const auto pair=static_cast<std::size_t>(i)*n+j;
                const auto off=pair*19;
                for (int k=0;k<10;++k) equal(s.spatial_info.values[off+k],static_cast<float>(av[k]-bv[k]));
                equal(s.spatial_info.values[off+10],b.score);
                for (int k=0;k<kClassCount;++k)
                    equal(s.spatial_info.values[off+11+k],static_cast<float>((k==a.model_class_index)-(k==b.model_class_index)));
                const float dist=static_cast<float>(std::sqrt(std::hypot(a.center.x-b.center.x,a.center.y-b.center.y,a.center.z-b.center.z)));
                equal(s.spatial_dist.values[pair],dist);
                equal(s.spatial_info.values[off+18],dist);
            }
            const auto at=temporal(a);
            for (int j=0;j<m;++j) {
                const auto& b=tracks[j].predicted;
                const auto bt=temporal(b);
                const auto off=(static_cast<std::size_t>(i)*m+j)*12;
                for (int k=0;k<12;++k)
                    equal(h.temporal_info.values[off+k],static_cast<float>(double(at[k])-bt[k]));
                equal(h.temporal_dist.values[static_cast<std::size_t>(j)*n+i],
                      static_cast<float>(std::sqrt(std::hypot(a.center.x-b.center.x,a.center.y-b.center.y))));
            }
        }
        for (int j=0;j<m;++j) for (int k=0;k<kFeatureDimension;++k)
            equal(h.tracked_feature.values[static_cast<std::size_t>(j)*kFeatureDimension+k],tracks[j].motion_feature[k]);
    }
    std::cout<<"PASS all six feature ports against scalar formulas and reused scratch across dynamic profiles\n";
}
} // namespace
int main() {
    try { GeometryTest(); ExplicitMappingTest(); FeatureTest(); ExactFeatureTest(); return 0; }
    catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}
