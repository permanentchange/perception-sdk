#include "algorithms/grae_3dmot/assignment.hpp"
#include "algorithms/grae_3dmot/track_manager.hpp"
#include "profiling.hpp"
#include "grae_association_reference.hpp"
#include <random>
#include <algorithm>
#include <set>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace perception;
using namespace perception::grae;
constexpr std::int64_t kTime=1700000000123456789LL;
void Check(bool condition,const char* message) {if (!condition) throw std::runtime_error(message);}
void Ok(const Status& status) {if (!status.ok()) throw std::runtime_error(status.message);}
void Near(double a,double b,double tolerance=1e-6) {Check(std::abs(a-b)<=tolerance,"numeric expectation failed");}
Tensor TensorOf(std::initializer_list<std::int64_t> shape,float value=0) {
    std::size_t size=1;for (auto d:shape) size*=static_cast<std::size_t>(d);
    return {shape,std::vector<float>(size,value)};
}
GRAETrackerConfig Config() {GRAETrackerConfig c;c.object_classes={{-42,"car"},{7,"pedestrian"},{3,"barrier"}};return c;}
FrameContext Context(std::int64_t ns) {FrameContext c;c.header={ns,0,"ego"};c.ego_pose=EgoPose{ns,"reference",{}};return c;}
Detection Det(float x=0,float score=0.9f,int cls=-42) {return {{{x,0,1},4,2,1.5f,0},cls,score,std::nullopt};}
Output Inference(const TrackingPlan& p,float feature=4,float logit=0) {
    const auto n=p.input.features.spatial.n,m=p.input.features.history.m;
    return {TensorOf({n,128},feature),TensorOf({n,128},feature),TensorOf({n,m},logit)};
}
Status Prepare(TrackManager& manager,const DetectionResult& detections,const FrameContext& context,
               const GRAETrackerConfig& config,TrackingPlan& plan) {
    ClassMapping mapping;auto status=BuildClassMapping(config.object_classes,mapping,config.class_mapping);
    if (!status.ok()) return status;
    GeometryFrame geometry;status=DetectionsToReference(detections,context,config.ego_frame_id,mapping,geometry);
    if (!status.ok()) return status;
    return manager.Prepare(std::move(geometry),mapping,plan);
}
TrackingPlan Plan(TrackManager& manager,std::int64_t ns,const std::vector<Detection>& objects) {
    auto c=Context(ns);TrackingPlan p;Ok(Prepare(manager,{c.header,objects},c,Config(),p));return p;
}
void InputPathTest() {
    const auto config=Config();auto c=Context(kTime);
    c.ego_pose->T_reference_from_ego={{2,-3,4},{std::cos(.2),std::sin(.2),0,0}};
    const DetectionResult detections{c.header,{Det(0,.12f),Det(1,.7f),Det(2,.9f,3),Det(3,.8f,7),Det(4,.01f)}};
    ClassMapping mapping;Ok(BuildClassMapping(config.object_classes,mapping,config.class_mapping));
    GeometryFrame geometry;Ok(DetectionsToReference(detections,c,config.ego_frame_id,mapping,geometry));
    TrackManager manager;TrackingPlan plan;Ok(manager.Prepare(geometry,mapping,plan));
    Check(plan.input.detections.filtered_detection_indices==std::vector<std::size_t>({0,2,4}),"merged original filtered indices");
    Check(plan.input.detections.objects[0].original_detection_index==1 &&
          plan.input.detections.objects[1].original_detection_index==3,"stable original detection order");
    // Compare against the former SDK-selection adapter, including a nonplanar
    // transform. Tensor equality is exact, not a relaxed numeric tolerance.
    PreparedInput expected;
    Ok(PrepareInputs({c.header,{detections.objects[1],detections.objects[3]}},c,config,{},expected));
    auto same=[](const Features& a,const Features& b) {
        const Tensor* left[]={&a.spatial.coordinate_info,&a.spatial.spatial_info,&a.spatial.spatial_dist,
                              &a.history.temporal_info,&a.history.temporal_dist,&a.history.tracked_feature};
        const Tensor* right[]={&b.spatial.coordinate_info,&b.spatial.spatial_info,&b.spatial.spatial_dist,
                               &b.history.temporal_info,&b.history.temporal_dist,&b.history.tracked_feature};
        for (int i=0;i<6;++i) Check(left[i]->shape==right[i]->shape && left[i]->values==right[i]->values,"input paths preserve exact tensor values");
    };
    same(plan.input.features,expected.features);
    TrackingFrame out;Ok(manager.Apply(plan,Inference(plan),out));
    c.header.timestamp_ns+=1000000000;c.ego_pose->timestamp_ns=c.header.timestamp_ns;
    auto next=detections;next.header=c.header;
    Ok(Prepare(manager,next,c,config,plan));
    std::vector<TrackSnapshot> history;for (const auto& track:plan.predicted) history.push_back(track.snapshot);
    Ok(PrepareInputs(next,c,config,history,expected));same(plan.input.features,expected.features);
    Check(plan.input.features.spatial.n==4 && plan.input.detections.filtered_detection_indices==std::vector<std::size_t>({2}),"history retains all supported low-score rows");
    auto bad=next;bad.objects[0].box.length=0;
    Check(!Prepare(manager,bad,c,config,plan).ok(),"invalid low detection examined before filtering");
    bad=next;bad.objects[2].box.length=0;
    Check(!Prepare(manager,bad,c,config,plan).ok(),"invalid unsupported detection examined before filtering");
    bad=next;bad.objects[0].class_id=999;
    Check(!Prepare(manager,bad,c,config,plan).ok(),"undeclared low-score class rejected");
    history[0].predicted.model_class_index=1;
    Check(!PrepareInputs(next,c,config,history,expected).ok(),"history class consistency retained");
    TrackManager empty;bad={c.header,std::vector<Detection>(129,Det(0,.01f))};
    Check(!Prepare(empty,bad,c,config,plan).ok(),"fixed limit still checked before first-frame score filter");
    std::cout<<"PASS single geometry path, exact tensors, source indices and prefilter validation\n";
}
void ExplicitMappingTrackingTest() {
    GRAETrackerConfig config;
    config.object_classes={{-42,"alias_a"},{7,"alias_b"},{3,"excluded"}};
    config.class_mapping=GRAEClassMapping{{"alias_a","car"},{"alias_b","car"},{"excluded",std::nullopt}};
    TrackManager manager;
    TrackingPlan plan;
    TrackingFrame out;
    auto c=Context(kTime);
    Ok(Prepare(manager,{c.header,{Det(0,.9f,-42),Det(2,.9f,3)}},c,config,plan));
    Ok(manager.Apply(plan,Inference(plan),out));
    Check(out.objects.size()==1 && out.objects[0].id==1 && out.objects[0].geometry.class_id==-42,
          "first observed business ID preserved");
    c=Context(kTime+1000000000);
    Ok(Prepare(manager,{c.header,{Det(0,.9f,7)}},c,config,plan));
    Ok(manager.Apply(plan,Inference(plan),out));
    Check(out.objects.size()==1 && out.objects[0].id==1 && out.objects[0].geometry.class_id==7 &&
          out.objects[0].geometry.model_class_index==0,"aliases share original model-class association and latest input ID");
    std::cout<<"PASS explicit mapping across frames retains original association semantics\n";
}
void AssignmentTest() {
    Assignment a;
    // Global optimum differs from greedy .1 then .89.
    Ok(SolveAssignment({.1,.2,.2,.89},2,2,.9,a));
    Check(a.row_to_column==std::vector<int>({1,0}),"global assignment");
    // Mandatory full assignment would choose .6+.6; optional optimum uses 0
    // and two unmatched endpoints costing .45 each.
    Ok(SolveAssignment({0,.6,.6,1},2,2,.9,a));
    Check(a.row_to_column==std::vector<int>({0,-1}),"unmatched objective");
    const auto inf=std::numeric_limits<double>::infinity();
    Ok(SolveAssignment({.8,.1,inf,.2,inf,.95},2,3,.9,a));
    Check(a.row_to_column==std::vector<int>({1,0}) && a.column_to_row[2]==-1,"rectangular assignment");
    Ok(SolveAssignment({inf,inf},2,1,.8,a));Check(a.column_to_row[0]==-1,"forbidden edges");
    Ok(SolveAssignment({.81},1,1,.8,a));Check(a.row_to_column[0]==-1,"cost limit");
    for (const auto rows : {0,1,kMaxDetections}) {
        for (const auto columns : {0,1,kMaxTracks}) {
            if (rows!=0 && columns!=0) continue;
            // Nonempty previous output must be completely replaced.
            Ok(SolveAssignment({.1},1,1,.9,a));
            Ok(SolveAssignment({},rows,columns,.8,a));
            Check(a.row_to_column==std::vector<int>(rows,-1) &&
                  a.column_to_row==std::vector<int>(columns,-1),"empty assignment axes");
        }
    }
    Ok(SolveAssignment({},0,kMaxTracks,.8,a));
    const auto empty_rows=a.row_to_column,empty_columns=a.column_to_row;
    for (const auto& status : {
            SolveAssignment({.1},0,1,.8,a),
            SolveAssignment({},0,kMaxTracks+1,.8,a),
            SolveAssignment({},kMaxDetections+1,0,.8,a),
            SolveAssignment({},0,1,-.1,a),
            SolveAssignment({},1,0,std::numeric_limits<double>::quiet_NaN(),a)}) {
        Check(status.code==ErrorCode::InvalidArgument && a.row_to_column==empty_rows &&
              a.column_to_row==empty_columns,"invalid empty problem preserves output");
    }
    Ok(SolveAssignment({0,0,0,0},2,2,.9,a));const auto tie=a.row_to_column;
    Ok(SolveAssignment({0,0,0,0},2,2,.9,a));Check(a.row_to_column==tie,"deterministic ties");
    const auto old=a.row_to_column;
    Check(!SolveAssignment({std::numeric_limits<double>::quiet_NaN()},1,1,.9,a).ok() && a.row_to_column==old,"invalid transactional assignment");
    std::cout<<"PASS global rectangular optional assignment, limits, forbidden edges, ties\n";
}
void AssociationTest() {
    const auto c=Context(kTime);GeometryFrame g;
    Ok(DetectionsToReference({c.header,{Det(0,.9f),Det(20,.24f,7),Det(10,.05f,7)}},c,Config(),g));
    std::vector<TrackSnapshot> tracks(3);
    tracks[0].predicted=g.objects[2];tracks[1].predicted=g.objects[0];tracks[2].predicted=g.objects[1];
    auto logits=TensorOf({3,3},-1000);logits.values[1]=1000;logits.values[5]=1000;logits.values[6]=1000;
    Association a;Ok(Associate(g,tracks,logits,a));
    Check(a.matches.size()==3 && a.matches[0].track==1 && a.matches[1].track==2 && a.matches[2].track==0,"two-stage original index mapping");
    for (const auto& match:a.matches) Near(match.confidence,1);
    g.objects.resize(1);tracks.resize(1);tracks[0].predicted=g.objects[0];
    Ok(Associate(g,tracks,TensorOf({1,1}),a));Near(a.matches[0].confidence,.75);
    tracks[0].predicted.model_class_index=1;
    Ok(Associate(g,tracks,TensorOf({1,1},1000),a));Check(a.matches.empty(),"class mask");
    tracks[0].predicted=g.objects[0];tracks[0].predicted.center.x=4;
    Ok(Associate(g,tracks,TensorOf({1,1}),a));Near(a.matches[0].confidence,.25+.5*std::exp(-4.0));
    // High group takes priority even if a low detection has higher affinity.
    g.objects.push_back(g.objects[0]);g.objects[1].score=.1f;tracks[0].predicted=g.objects[0];
    logits=TensorOf({2,1},1000);logits.values[0]=-1000;
    Ok(Associate(g,tracks,logits,a));Check(a.matches.size()==1 && a.matches[0].detection==0,"high-first priority");
    g.objects.resize(1);g.objects[0].score=.24f;tracks[0].predicted.center.x=1000;
    logits=TensorOf({1,1},static_cast<float>(std::log(.3/.7)));
    Ok(Associate(g,tracks,logits,a));Check(a.matches.empty(),"low cost .85 rejected");
    g.objects[0].score=.25f;Ok(Associate(g,tracks,logits,a));Check(a.matches.size()==1,"high cost .85 accepted");
    // Exercise both empty high/low groups and both logical zero axes.
    g.objects[0].score=.24f; tracks[0].predicted.center=g.objects[0].center;
    Ok(Associate(g,tracks,TensorOf({1,1},1000),a));
    Check(a.matches.size()==1 && a.matches[0].detection==0 && a.matches[0].track==0 &&
          a.unmatched_detections.empty() && a.unmatched_tracks.empty(),"all-low group");
    g.objects[0].score=.9f;
    Check(!Associate(g,tracks,TensorOf({1,0}),a).ok() && a.matches.size()==1,
          "invalid shape preserves association");
    Ok(Associate(g,{},TensorOf({1,0}),a));
    Check(a.matches.empty() && a.unmatched_detections==std::vector<std::size_t>{0} &&
          a.unmatched_tracks.empty(),"no historical tracks");
    g.objects.clear();
    tracks.resize(kMaxTracks,tracks.front());
    std::vector<std::size_t> expected_tracks(kMaxTracks);
    for (std::size_t j=0;j<expected_tracks.size();++j) expected_tracks[j]=j;
    Ok(Associate(g,tracks,TensorOf({0,kMaxTracks}),a));
    Check(a.matches.empty() && a.unmatched_detections.empty() &&
          a.unmatched_tracks==expected_tracks,"no detections, original unmatched order");
    tracks.back().predicted.header.timestamp_ns--;
    Check(!Associate(g,tracks,TensorOf({0,kMaxTracks}),a).ok() &&
          a.unmatched_tracks==expected_tracks,"empty detections still validate history");
    Ok(Associate(g,{},TensorOf({0,0}),a));
    Check(a.matches.empty() && a.unmatched_detections.empty() &&
          a.unmatched_tracks.empty(),"both axes empty");
    std::cout<<"PASS sigmoid/fusion/ordinary XY distance/class constraints/two-stage association\n";
}
void AssociationEquivalenceTest() {
    // Reference is the frozen pre-optimization implementation, not a call
    // through the optimized production solver. Compare both directions of
    // assignment, exact confidence, and stable original unmatched ordering.
    std::mt19937 rng(0x47524145u);
    const auto inf=std::numeric_limits<double>::infinity();
    AssignmentWorkspace solver,other_solver;
    Assignment actual,expected;
    auto compare_assignment=[&](const std::vector<double>& costs,int n,int m,double limit) {
        const auto before=actual;
        const auto ref=test_reference::SolveAssignmentReference(costs,n,m,limit,expected);
        const auto got=SolveAssignment(costs,n,m,limit,actual,solver);
        Check(ref.code==got.code && ref.message==got.message,"assignment reference status");
        Check(actual.row_to_column==expected.row_to_column &&
              actual.column_to_row==expected.column_to_row,"assignment exact reference maps");
        if (!got.ok())
            Check(actual.row_to_column==before.row_to_column &&
                  actual.column_to_row==before.column_to_row,"assignment failure preserves result");
    };
    for (int trial=0;trial<2000;++trial) {
        const int n=static_cast<int>(rng()%17),m=static_cast<int>(rng()%23);
        const double limit=trial%4==0 ? 0.0 : trial%4==1 ? .8 : trial%4==2 ? .9 : 1.0;
        std::vector<double> costs(static_cast<std::size_t>(n)*m);
        const double choices[]={0.0,-0.0,.1,.2,limit,std::nextafter(limit,inf),
                                .9,1.,2.,inf,std::nextafter(limit,0.0)};
        for (auto& cost:costs) cost=choices[rng()%11];
        compare_assignment(costs,n,m,limit);
        if (trial%11==0) {
            // Interleave independent workspaces with different shapes.
            Assignment second;
            Ok(SolveAssignment({.1,.2,.3,.1},2,2,.9,second,other_solver));
            Check(second.row_to_column==std::vector<int>({0,1}),"independent solver workspace");
        }
    }
    for (const auto axes : {std::array<int,2>{128,256},{1,256},{128,1},{128,128},{0,256},{128,0},{0,0}}) {
        const int n=axes[0],m=axes[1];
        std::vector<double> costs(static_cast<std::size_t>(n)*m,inf);
        compare_assignment(costs,n,m,.9);
        for (auto& cost:costs) cost=.1*(rng()%8);
        compare_assignment(costs,n,m,.9);
    }
    compare_assignment({std::numeric_limits<double>::quiet_NaN()},1,1,.9);
    compare_assignment({-.1},1,1,.9);
    compare_assignment({},1,1,.9);
    compare_assignment({},129,0,.9);
    compare_assignment({},0,257,.9);
    compare_assignment({},0,0,inf);
    compare_assignment({0},1,1,0);
    const auto c=Context(kTime);
    GeometryFrame seed;
    Ok(DetectionsToReference({c.header,{Det()}},c,Config(),seed));
    AssociationWorkspace workspace,other_workspace;
    Association actual_association,expected_association;
    auto same_association=[](const Association& a,const Association& b) {
        Check(a.unmatched_detections==b.unmatched_detections &&
              a.unmatched_tracks==b.unmatched_tracks &&
              a.matches.size()==b.matches.size(),"association exact reference lists");
        for (std::size_t k=0;k<a.matches.size();++k)
            Check(a.matches[k].detection==b.matches[k].detection &&
                  a.matches[k].track==b.matches[k].track &&
                  a.matches[k].confidence==b.matches[k].confidence,"association exact reference match/confidence");
    };
    auto compare_association=[&](const GeometryFrame& frame,const std::vector<TrackSnapshot>& tracks,const Tensor& logits) {
        const auto before=actual_association;
        const auto ref=test_reference::AssociateReference(frame,tracks,logits,expected_association);
        const auto got=Associate(frame,tracks,logits,actual_association,workspace);
        Check(ref.code==got.code && ref.message==got.message,"association reference status");
        same_association(actual_association,expected_association);
        if (!got.ok()) same_association(actual_association,before);
    };
    const float scores[]{0.f,.05f,.12f,.24f,std::nextafter(.24f,1.f),.9f,1.f};
    const float values[]{-1000.f,-3.f,-1.f,-0.f,0.f,1.f,3.f,1000.f};
    auto case_at=[&](int n,int m,int kind) {
        auto frame=seed;
        frame.objects.resize(n,seed.objects[0]);
        std::vector<TrackSnapshot> tracks(m);
        for (int i=0;i<n;++i) {
            auto& g=frame.objects[i];
            g.center.x=static_cast<int>(rng()%9)-4;
            g.center.y=static_cast<int>(rng()%9)-4;
            g.score=kind==1?.9f:kind==2?.24f:scores[rng()%7];
            g.model_class_index=kind==3?0:static_cast<int>(rng()%kClassCount);
            g.class_id=-42-i; // business aliases must not change model-class matching
        }
        for (int j=0;j<m;++j) {
            auto& g=tracks[j].predicted;
            g=seed.objects[0];
            g.center.x=static_cast<int>(rng()%9)-4;
            g.center.y=static_cast<int>(rng()%9)-4;
            g.model_class_index=kind==3?1:static_cast<int>(rng()%kClassCount);
            g.class_id=100+j;
        }
        auto logits=TensorOf({n,m});
        for (auto& value:logits.values) value=values[rng()%8];
        compare_association(frame,tracks,logits);
        if (n>0 && m>0 && kind==3) {
            // Even an entirely class-forbidden matrix must reject bad logits.
            logits.values.back()=std::numeric_limits<float>::quiet_NaN();
            compare_association(frame,tracks,logits);
            logits.values.back()=std::numeric_limits<float>::infinity();
            compare_association(frame,tracks,logits);
            logits.values.back()=0;
            compare_association(frame,tracks,logits);
        }
        if (m>0) {
            tracks.back().predicted.header.timestamp_ns--;
            compare_association(frame,tracks,logits);
            tracks.back().predicted.header.timestamp_ns++;
        }
        if (n>0) {
            frame.objects[0].model_class_index=kClassCount;
            compare_association(frame,tracks,logits);
        }
        logits.shape.push_back(1);
        compare_association(frame,tracks,logits);
    };
    for (int trial=0;trial<240;++trial) case_at(static_cast<int>(rng()%19),static_cast<int>(rng()%25),trial%4);
    for (const auto axes : {std::array<int,2>{128,256},{0,256},{128,0},{3,1},{128,128},{0,0}})
        case_at(axes[0],axes[1],axes[0]==128?1:0);
    case_at(128,256,3);
    Association second;
    Ok(Associate(seed,{},TensorOf({1,0}),second,other_workspace));
    Check(second.unmatched_detections==std::vector<std::size_t>{0} &&
          second.matches.empty(),"independent association workspace");
    compare_association(seed,{},TensorOf({1,0}));
    std::cout<<"PASS exact frozen reference assignment/association, ties, dynamic axes, errors and workspace reuse\n";
}
void ManagerTest() {
    TrackManager manager;TrackingFrame out;
    auto first=Plan(manager,kTime,{Det(0,.12f),Det(0,.13f),Det(0,.9f,3)});
    Check(first.input.features.spatial.n==1 && first.input.detections.objects[0].original_detection_index==1,"first threshold/index");
    auto first_inference=Inference(first,4);first_inference.motion_feature.values.assign(128,9);
    Ok(manager.Apply(first,first_inference,out));
    Near(manager.tracks()[0].snapshot.motion_feature[0],4); // explicit instance_feature initialization
    Check(out.objects.size()==1 && out.objects[0].id==1 && manager.tracks()[0].age==1 && !manager.tracks()[0].snapshot.predicted.velocity,"new track/unknown velocity");
    auto second=Plan(manager,kTime+1000000000,{Det(1,.05f)});
    Check(second.input.features.spatial.n==1,"low score kept for association");
    Ok(manager.Apply(second,Inference(second,8),out));
    const double confidence=.25+.5*std::exp(-1.0);
    Check(out.objects[0].id==1 && manager.tracks()[0].observed && manager.tracks()[0].age==1,"ID continuity");
    Near(manager.tracks()[0].snapshot.motion_feature[0],4*(1-confidence)+8*confidence);
    Near(manager.tracks()[0].snapshot.predicted.velocity->value.x,1);
    auto missing=Plan(manager,kTime+3000000000,{});
    Near(missing.predicted[0].snapshot.predicted.center.x,3);Near(missing.predicted[0].last_observed_center.x,1);
    Ok(manager.Apply(missing,Inference(missing),out));Check(out.objects.empty() && manager.tracks()[0].age==2,"empty output/age");
    auto reappear=Plan(manager,kTime+5000000000,{Det(5)});
    Near(reappear.predicted[0].snapshot.predicted.center.x,5); // not 7: no repeated displacement
    Ok(manager.Apply(reappear,Inference(reappear),out));
    Near(manager.tracks()[0].snapshot.predicted.velocity->value.x,1); // real obs (5-1)/4, not predicted position
    Check(out.objects[0].id==1,"reappearance ID");
    auto moving=Det(5.5f);moving.velocity=Vector2f{2,0};
    auto observed=Plan(manager,kTime+6000000000,{moving});Ok(manager.Apply(observed,Inference(observed),out));
    Near(manager.tracks()[0].snapshot.predicted.velocity->value.x,2);
    const auto stored_feature=manager.tracks()[0].snapshot.motion_feature;
    auto new_class=Plan(manager,kTime+6500000000,{Det(100,.9f,7)});
    Ok(manager.Apply(new_class,Inference(new_class),out));
    Check(out.objects.size()==2 && out.objects[0].id==2 && out.objects[1].id==1 && out.objects[1].predicted && !out.objects[1].detection_index,"new class/predicted fresh output");
    Near(out.objects[1].geometry.center.x,6.5);Near(out.objects[1].geometry.score,.09);
    Check(manager.tracks()[1].snapshot.motion_feature==stored_feature,"unmatched feature preserved");
    Near(manager.tracks()[1].snapshot.predicted.score,.9);
    // Every recoverable error preserves manager, time, counter and output.
    const auto old_id=manager.next_id();const auto old_time=manager.last_header()->timestamp_ns;
    const auto old_output_id=out.objects[0].id;
    TrackingPlan invalid;
    auto c=Context(old_time);
    Check(!Prepare(manager,{c.header,{}},c,Config(),invalid).ok(),"non-increasing time");
    c=Context(old_time+1);c.ego_pose->reference_frame_id="changed";
    Check(!Prepare(manager,{c.header,{}},c,Config(),invalid).ok(),"reference change");
    auto retry=Plan(manager,old_time+1000000000,{});auto bad=Inference(retry);bad.motion_feature.shape={1,128};
    Check(!manager.Apply(retry,bad,out).ok(),"bad inference shape");
    Check(manager.next_id()==old_id && manager.last_header()->timestamp_ns==old_time && out.objects[0].id==old_output_id,"transactional failure");
    const auto reject=[](const TrackingFrame&) -> Status {return {ErrorCode::UnsupportedFormat,"output conversion rejected"};};
    Check(manager.Apply(retry,Inference(retry),out,reject).code==ErrorCode::UnsupportedFormat,"before-commit rejection");
    Check(manager.next_id()==old_id && manager.last_header()->timestamp_ns==old_time && out.objects[0].id==old_output_id,"callback rejection rollback");
    const auto no_memory=[](const TrackingFrame&) -> Status {throw std::bad_alloc();};
    Check(manager.Apply(retry,Inference(retry),out,no_memory).code==ErrorCode::OutOfMemory,"conversion allocation failure");
    Check(manager.next_id()==old_id && manager.last_header()->timestamp_ns==old_time && out.objects[0].id==old_output_id,"callback exception rollback");
    Ok(manager.Apply(retry,Inference(retry),out));
    Check(manager.Apply(retry,Inference(retry),out).code==ErrorCode::InvalidState,"stale plan");
    for (int step=1;step<=12;++step) {auto p=Plan(manager,old_time+(step+1)*1000000000LL,{});Ok(manager.Apply(p,Inference(p),out));}
    Check(manager.tracks().empty() && out.objects.empty(),"expiry");
    auto next=Plan(manager,old_time+15000000000LL,{Det()});Ok(manager.Apply(next,Inference(next),out));
    Check(out.objects[0].id==3,"no ID reset after deletion");
    auto before_reset=Plan(manager,old_time+16000000000LL,{});
    Ok(manager.Reset());
    Check(manager.Apply(before_reset,Inference(before_reset),out).code==ErrorCode::InvalidState,"Reset invalidates plans");
    Check(manager.tracks().empty() && manager.next_id()==1 && !manager.last_header(),"reset state");
    auto reset=Plan(manager,0,{Det()});Ok(manager.Apply(reset,Inference(reset),out));Check(out.objects[0].id==1,"new lifetime starts at one");
    std::uint64_t counter=std::numeric_limits<std::uint64_t>::max(),assigned=0;
    Ok(AllocateTrackId(counter,assigned));Check(assigned==std::numeric_limits<std::uint64_t>::max() && counter==0,"last ID");
    Check(AllocateTrackId(counter,assigned).code==ErrorCode::InvalidState && assigned==std::numeric_limits<std::uint64_t>::max(),"ID overflow rejected");
    std::cout<<"PASS IDs, velocity/observation time, prediction, feature blend, output policy, ageing/reset/transaction\n";
}
void ConfigurableAssociationTest() {
    const auto config=Config();auto context=Context(kTime);
    GeometryFrame frame;Ok(DetectionsToReference({context.header,{Det(2)}},context,config,frame));
    TrackSnapshot old;old.predicted=frame.objects.at(0);old.predicted.center.x=0;
    const std::vector<TrackSnapshot> tracks{old};const auto logits=TensorOf({1,1});
    Association out;GRAEAssociationConfig a;a.neural_affinity_weight=1;a.high_score_cost_limit=.49;
    Ok(Associate(frame,tracks,logits,out,a));Check(out.matches.empty(),"configured high cost limit");
    a.high_score_cost_limit=.51;Ok(Associate(frame,tracks,logits,out,a));
    Check(out.matches.size()==1,"configured high cost acceptance");Near(out.matches[0].confidence,.5);
    a.high_score_cost_limit=.49;a.high_score_threshold=1;a.low_score_cost_limit=.51;
    Ok(Associate(frame,tracks,logits,out,a));Check(out.matches.size()==1,"configured score group and low limit");
    a.neural_affinity_weight=0;a.distance_scale_m=2;a.low_score_cost_limit=1;
    Ok(Associate(frame,tracks,logits,out,a));Near(out.matches.at(0).confidence,std::exp(-1.));
    a.distance_scale_m=1;Ok(Associate(frame,tracks,logits,out,a));Near(out.matches.at(0).confidence,std::exp(-2.));
    const auto saved=out.matches.at(0).confidence;a.distance_scale_m=0;
    Check(Associate(frame,tracks,logits,out,a).code==ErrorCode::InvalidConfig,"invalid association config");
    Near(out.matches.at(0).confidence,saved);
    std::cout<<"PASS configured grouping, weights, distance scale, cost boundaries and errors\n";
}
void LifecycleParametersTest() {
    GRAELifecycleConfig lifecycle;lifecycle.new_track_score_threshold=.8f;
    lifecycle.max_missed_frames=2;lifecycle.prediction_output_frames=2;lifecycle.predicted_score_scale=.25f;
    TrackManager manager({},{},lifecycle);TrackingFrame out;
    auto low=Plan(manager,kTime,{Det(0,.8f)});Ok(manager.Apply(low,Inference(low),out));
    Check(out.objects.empty() && manager.tracks().empty(),"configured strict birth threshold");
    auto first=Plan(manager,kTime+1000000000,{Det()});Ok(manager.Apply(first,Inference(first),out));
    for (int missed=1;missed<=3;++missed) {
        auto frame=Plan(manager,kTime+(missed+1)*1000000000LL,{Det(100,.9f,7)});
        Ok(manager.Apply(frame,Inference(frame),out));
        const auto predicted=std::find_if(out.objects.begin(),out.objects.end(),[](const auto& object){return object.id==1;});
        Check((predicted!=out.objects.end())==(missed<=2),"configured predicted output length");
        if (predicted!=out.objects.end()) {Check(predicted->predicted,"prediction marker");Near(predicted->geometry.score,.9f*.25f);}
        const auto retained=std::find_if(manager.tracks().begin(),manager.tracks().end(),[](const auto& object){return object.id==1;});
        Check((retained!=manager.tracks().end())==(missed<=2),"configured retention boundary");
    }
    lifecycle.max_missed_frames=0;lifecycle.prediction_output_frames=0;
    TrackManager immediate({},{},lifecycle);
    auto seed=Plan(immediate,kTime,{Det()});Ok(immediate.Apply(seed,Inference(seed),out));
    auto miss=Plan(immediate,kTime+1,{});Ok(immediate.Apply(miss,Inference(miss),out));
    Check(immediate.tracks().empty(),"zero retention deletes on first miss");
    std::cout<<"PASS configured birth, predicted score/output duration and deletion boundary\n";
}
void ProfileCapacityTest() {
    // A smaller engine allows N=4/M=6; the plan uses the same limits as Runtime.
    TrackManager manager({4,6});TrackingFrame out;
    auto first=Plan(manager,kTime,std::vector<Detection>(4,Det()));
    Ok(manager.Apply(first,Inference(first,4,-1000),out));
    auto second=Plan(manager,kTime+1000000000,{Det(1000),Det(1000)});
    Ok(manager.Apply(second,Inference(second,4,-1000),out));
    Check(manager.tracks().size()==6 && manager.next_id()==7,"actual M profile at boundary");
    auto over=Plan(manager,kTime+2000000000,{Det(2000)});
    const auto time=manager.last_header()->timestamp_ns;const auto id=manager.next_id();
    const auto old_output=out.objects;
    Check(manager.Apply(over,Inference(over,4,-1000),out).code==ErrorCode::InvalidArgument,"reject next state above actual profile");
    Check(manager.tracks().size()==6 && manager.next_id()==id && manager.last_header()->timestamp_ns==time &&
          out.objects.size()==old_output.size() && out.objects[0].id==old_output[0].id,"profile overflow preserves state and output");
    auto c=Context(kTime+2000000000);TrackingPlan rejected;
    Check(Prepare(manager,{c.header,std::vector<Detection>(5,Det())},c,Config(),rejected).code==ErrorCode::InvalidArgument,"actual N profile");
    auto retry=Plan(manager,c.header.timestamp_ns,{});Ok(manager.Apply(retry,Inference(retry),out));
    Check(manager.tracks().size()==6,"profile rejection permits retry at same time");
    TrackManager invalid({0,6});
    Check(Prepare(invalid,{c.header,{}},c,Config(),rejected).code==ErrorCode::InvalidConfig,"invalid private profile");
    std::cout<<"PASS smaller N/M profile limits, next-state rollback and retry\n";
}
void CapacityTest() {
    TrackManager manager;TrackingFrame out;
    auto initial_batch=Plan(manager,kTime,std::vector<Detection>(128,Det()));
    Ok(manager.Apply(initial_batch,Inference(initial_batch,4,-1000),out));
    std::vector<Detection> distant(128,Det(1000));
    auto p=Plan(manager,kTime+1000000000,distant);Ok(manager.Apply(p,Inference(p,4,-1000),out));
    Check(manager.tracks().size()==256 && manager.next_id()==257,"256 historical tracks allowed");
    auto overflow=Plan(manager,kTime+2000000000,{Det(2000)});
    const auto old_time=manager.last_header()->timestamp_ns;const auto old_id=manager.next_id(),old_output=out.objects[0].id;
    Check(manager.Apply(overflow,Inference(overflow,4,-1000),out).code==ErrorCode::InvalidArgument,"next-state capacity rejection");
    Check(manager.tracks().size()==256 && manager.last_header()->timestamp_ns==old_time && manager.next_id()==old_id && out.objects[0].id==old_output,"overflow rollback");
    auto c=Context(kTime+2000000000);TrackingPlan rejected;
    Check(!Prepare(manager,{c.header,std::vector<Detection>(129,Det())},c,Config(),rejected).ok(),"N capacity");
    auto empty=Plan(manager,kTime+2000000000,{});Ok(manager.Apply(empty,Inference(empty),out));
    Check(manager.tracks().size()==256,"usable after overflow rejection");
    TrackManager expiry;auto initial=Plan(expiry,kTime,{Det()});Ok(expiry.Apply(initial,Inference(initial),out));
    for (int miss=1;miss<=12;++miss) {
        auto e=Plan(expiry,kTime+miss*1000000000LL,{});Ok(expiry.Apply(e,Inference(e),out));
        Check(expiry.tracks().size()==(miss<=11 ? 1u : 0u),"exact age deletion order");
        if (miss<=11) Check(expiry.tracks()[0].age==miss+1,"exact age increment");
    }
    TrackManager unsupported;
    auto seed=Plan(unsupported,kTime,{Det()});Ok(unsupported.Apply(seed,Inference(seed),out));
    auto ignored=Plan(unsupported,kTime+1000000000,{Det(0,.9f,3)});
    Check(ignored.input.features.spatial.n==0,"unsupported classes reach empty path");
    Ok(unsupported.Apply(ignored,Inference(ignored),out));
    Check(out.objects.empty() && unsupported.tracks()[0].age==2,"all unsupported advances without predicted output");
    std::cout<<"PASS input/next-state capacity, exact age boundary and rollback\n";
}
void WorkspaceTest() {
    TrackManager manager,reference;
    TrackingPlan reused;
    TrackingFrame actual,expected;
    ClassMapping mapping;Ok(BuildClassMapping(Config().object_classes,mapping));
    auto same_plan=[](const TrackingPlan& a,const TrackingPlan& b) {
        const auto& x=a.input.features;const auto& y=b.input.features;
        Check(x.spatial.n==y.spatial.n && x.history.m==y.history.m &&
              a.predicted.size()==b.predicted.size(),"workspace plan axes/history");
        const Tensor* l[]={&x.spatial.coordinate_info,&x.spatial.spatial_info,&x.spatial.spatial_dist,
                           &x.history.temporal_info,&x.history.temporal_dist,&x.history.tracked_feature};
        const Tensor* r[]={&y.spatial.coordinate_info,&y.spatial.spatial_info,&y.spatial.spatial_dist,
                           &y.history.temporal_info,&y.history.temporal_dist,&y.history.tracked_feature};
        for (int k=0;k<6;++k) Check(l[k]->shape==r[k]->shape && l[k]->values==r[k]->values,"workspace exact tensors");
        Check(a.input.detections.header.timestamp_ns==b.input.detections.header.timestamp_ns &&
              a.input.detections.filtered_detection_indices==b.input.detections.filtered_detection_indices,
              "workspace frame metadata");
        for (std::size_t j=0;j<a.predicted.size();++j)
            Check(a.predicted[j].id==b.predicted[j].id && a.predicted[j].age==b.predicted[j].age &&
                  a.predicted[j].snapshot.motion_feature==b.predicted[j].snapshot.motion_feature &&
                  a.predicted[j].snapshot.predicted.center.x==b.predicted[j].snapshot.predicted.center.x,
                  "workspace predicted history ownership");
    };
    const std::vector<int> counts{128,8,0,32,3,0,64,2,0,16,1,0,0,0,128};
    for (std::size_t i=0;i<counts.size();++i) {
        const auto time=kTime+static_cast<std::int64_t>(i)*1000000000LL;
        auto c=Context(time);
        std::vector<Detection> objects;
        for (int j=0;j<counts[i];++j) objects.push_back(Det(j*8.f,.9f,j%2 ? 7 : -42));
        const auto other=Plan(reference,time,objects);
        Ok(Prepare(manager,{c.header,objects},c,Config(),reused));
        same_plan(reused,other);
        // A second outstanding candidate of a different shape must not alias
        // the first. A failure part-way through feature filling preserves both.
        const auto held=reused;
        auto alternate=Plan(manager,time,{Det(42)});
        Check(alternate.input.features.spatial.n==1,"alternate candidate");
        same_plan(reused,held);
        auto bad=alternate.input.detections;
        bad.objects[0].center.x=std::numeric_limits<double>::max();
        Check(manager.Prepare(bad,mapping,reused).code==ErrorCode::InvalidArgument,
              "late feature failure");
        same_plan(reused,held);
        // Apply the older plan, not the latest scratch contents.
        const auto old_id=manager.next_id();
        const auto old_time=manager.last_header();
        if (i==3) {
            const auto reject=[](const TrackingFrame&) -> Status {return {ErrorCode::UnsupportedFormat,"test rejection"};};
            const auto old_count=actual.objects.size();
            Check(manager.Apply(reused,Inference(reused),actual,reject).code==ErrorCode::UnsupportedFormat &&
                  manager.next_id()==old_id && manager.last_header()->timestamp_ns==old_time->timestamp_ns &&
                  actual.objects.size()==old_count,"reused candidate callback rollback");
        }
        Ok(manager.Apply(reused,Inference(reused),actual));
        Ok(reference.Apply(other,Inference(other),expected));
        Check(manager.Apply(alternate,Inference(alternate),actual).code==ErrorCode::InvalidState,
              "commit invalidates other outstanding plan");
        Check(actual.objects.size()==expected.objects.size() && manager.tracks().size()==reference.tracks().size() &&
              manager.next_id()==reference.next_id(),"workspace exact output/state sizes");
        for (std::size_t j=0;j<actual.objects.size();++j)
            Check(actual.objects[j].id==expected.objects[j].id &&
                  actual.objects[j].predicted==expected.objects[j].predicted &&
                  actual.objects[j].confidence==expected.objects[j].confidence &&
                  actual.objects[j].detection_index==expected.objects[j].detection_index &&
                  actual.objects[j].geometry.center.x==expected.objects[j].geometry.center.x,
                  "workspace exact output decision");
        for (std::size_t j=0;j<manager.tracks().size();++j) {
            const auto& a=manager.tracks()[j];const auto& b=reference.tracks()[j];
            Check(a.id==b.id && a.age==b.age && a.observed==b.observed &&
                  a.snapshot.motion_feature==b.snapshot.motion_feature,"workspace exact history");
        }
    }
    Ok(manager.Reset());Ok(reference.Reset());
    auto c=Context(0);
    Ok(Prepare(manager,{c.header,{Det()}},c,Config(),reused));
    const auto other=Plan(reference,0,{Det()});
    same_plan(reused,other);
    Ok(manager.Apply(reused,Inference(reused),actual));
    Check(actual.objects.size()==1 && actual.objects[0].id==1,"workspace Reset lifetime");
    std::cout<<"PASS reused candidates, dynamic axes, independent plans/instances and transactional retry\n";
}
void ProfilingTest() {
    SetInferenceProfilingEnabled(false);
    TrackManager baseline;
    const auto first=Plan(baseline,kTime,{Det()});
    TrackingFrame expected;
    Ok(baseline.Apply(first,Inference(first),expected));
    Check(GetLastInferenceProfile().algorithm.empty(),"disabled profiling publishes no sample");
    struct ResetProfiling {~ResetProfiling(){SetInferenceProfilingEnabled(false);}} reset;
    SetInferenceProfilingEnabled(true);
    TrackManager manager;
    TrackingFrame actual;
    {
        profiling::InferenceScope profile("GRAE3DMOT");
        const auto plan=Plan(manager,kTime,{Det()});
        Ok(manager.Apply(plan,Inference(plan),actual));
        profile.Success();
    }
    const auto profile=GetLastInferenceProfile();
    Check(profile.success && profile.complete && profile.algorithm=="GRAE3DMOT" &&
          std::isfinite(profile.wall_ms) && profile.wall_ms>=0,"CPU tracking profile");
    std::set<std::string> stages;
    for (const auto& stage:profile.stages) {
        Check(stage.timer=="cpu" && std::isfinite(stage.elapsed_ms) && stage.elapsed_ms>=0 &&
              stages.insert(stage.name).second,"valid aggregated CPU stage");
    }
    Check(stages==std::set<std::string>({"prediction","features","association","track_update"}),
          "tracking CPU stage coverage");
    Check(actual.objects.size()==expected.objects.size() && actual.objects.size()==1 &&
          actual.objects[0].id==expected.objects[0].id &&
          actual.objects[0].geometry.class_id==expected.objects[0].geometry.class_id &&
          actual.objects[0].geometry.center.x==expected.objects[0].geometry.center.x &&
          actual.objects[0].geometry.score==expected.objects[0].geometry.score,
          "profiling must preserve track result");
    const auto next=Plan(manager,kTime+1000000000,{});
    Ok(manager.Apply(next,Inference(next),actual));
    Check(GetLastInferenceProfile().wall_ms==profile.wall_ms,
          "private calls outside public scope must not alter the snapshot");
    std::cout<<"PASS CPU tracking stage profiling and disabled/scope contracts\n";
}
} // namespace
int main() {
    try {InputPathTest();ExplicitMappingTrackingTest();AssignmentTest();AssociationTest();AssociationEquivalenceTest();ManagerTest();ConfigurableAssociationTest();LifecycleParametersTest();CapacityTest();ProfileCapacityTest();WorkspaceTest();ProfilingTest();return 0;}
    catch (const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
