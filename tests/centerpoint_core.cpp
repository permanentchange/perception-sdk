#include "algorithms/centerpoint_voxel/core.hpp"
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <type_traits>

#define CHECK(x) do { if(!(x)) { std::cerr<<__LINE__<<": "<<#x<<'\n'; return 1; } } while(false)
using namespace perception;
using namespace perception::centerpoint;
namespace {
Model model() {
    Model m;
    m.sparse_onnx="encoder.onnx"; m.head_engine="head.engine"; m.head_input="bev";
    m.features={{"x",{}},{"y",{}},{"z",{}},{"intensity",{}},{"has_intensity",1.0f}};
    m.range={0,0,-2,8,4,2}; m.post_range={0,0,-2,8,4,2}; m.voxel={1,1,1}; m.sparse_shape={5,4,8};
    m.stride=1; m.topk=4; m.decode_threshold=0.01f; m.final_threshold=0;
    m.max_points=100; m.max_voxels=30; m.max_points_per_voxel=3;
    m.model_labels={"car","pedestrian"}; m.public_classes={{42,"car"},{-7,"pedestrian"}};
    m.label_mapping={42,-7}; m.class_thresholds={0,0};
    m.tasks={{{0,1},{"reg","height","dim","rot","vel","hm"}}};
    m.groups={{{0,1},0.2f,50,10}};
    m.has_velocity=true; m.physical_velocity=true;
    return m;
}
Head head() {
    Head h; h.width=3; h.height=2;
    h.values[0].assign(12,0); h.values[1].assign(6,0); h.values[2].assign(18,0);
    h.values[3].assign(12,0); for(int i=6;i<12;++i) h.values[3][i]=1;
    h.values[4]={1,2,3,4,5,6,11,12,13,14,15,16};
    h.values[5].assign(12,-100); return h;
}
bool near(float a,float b) {return std::abs(a-b)<1e-5f;}
}
int main() {
    static_assert(std::is_trivially_copyable_v<Candidate>);
    std::vector<std::int64_t> shape{123};
    CHECK(NormalizeHeadShape({1,6,4,8},{1,2,3,4,8},shape).ok() && shape==std::vector<std::int64_t>({1,6,4,8}));
    CHECK(!NormalizeHeadShape({1,5,4,8},{1,2,3,4,8},shape).ok() && shape[1]==6);
    CHECK(!NormalizeHeadShape({1,6,4,8},{2,2,3,4,8},shape).ok());
    CHECK(!NormalizeHeadShape({1,-1,4,8},{1,2147483647,2,4,8},shape).ok());
    auto m=model(); CHECK(ValidateModel(m).ok());
    auto bad=m; bad.tasks[0].labels={0,0}; CHECK(!ValidateModel(bad).ok());
    bad=m; bad.label_mapping[0]=123; CHECK(!ValidateModel(bad).ok());
    bad=m; bad.groups[0].labels={0}; CHECK(!ValidateModel(bad).ok());
    bad=m; bad.public_classes[1].name="car"; CHECK(!ValidateModel(bad).ok());
    bad=m; bad.range[3]=std::numeric_limits<float>::infinity(); CHECK(!ValidateModel(bad).ok());
    bad=m; bad.sparse_shape[2]=1; CHECK(!ValidateModel(bad).ok());
    bad=m; bad.features[0].fill=0; CHECK(!ValidateModel(bad).ok());
    const auto grid=GridSize(m); CHECK(grid[0]==8 && grid[1]==4 && grid[2]==4);
    std::array<unsigned char,24> bytes{};
    const float x=3,y=4,z=1; const std::uint16_t intensity=120;
    std::memcpy(bytes.data()+1,&z,4); std::memcpy(bytes.data()+5,&x,4);
    std::memcpy(bytes.data()+9,&intensity,2); std::memcpy(bytes.data()+12,&y,4);
    PointCloudView cloud{{bytes.data(),bytes.size()},1,24,
        {{"z",ScalarType::Float32,1},{"x",ScalarType::Float32,5},{"intensity",ScalarType::UInt16,9},{"y",ScalarType::Float32,12}},
        {0,123,"ego"}};
    CenterPointVoxelConfig cfg; InputPlan plan;
    CHECK(ValidateCloud(cloud,cfg,m,plan).ok() && !plan.packed_float);
    std::vector<float> packed; CHECK(PackHost(cloud,plan,m,packed).ok());
    CHECK(packed.size()==5 && packed[0]==3 && packed[1]==4 && packed[2]==1 && packed[3]==120 && packed[4]==1);
    auto broken=cloud; broken.fields[1].offset_bytes=2; CHECK(!ValidateCloud(broken,cfg,m,plan).ok());
    broken=cloud; broken.fields[2].name="Intensity"; CHECK(!ValidateCloud(broken,cfg,m,plan).ok());
    broken=cloud; broken.point_count=101; CHECK(!ValidateCloud(broken,cfg,m,plan).ok());
    broken=cloud; broken.buffer.size_bytes=23; CHECK(!ValidateCloud(broken,cfg,m,plan).ok());
    broken=cloud; broken.fields.pop_back(); CHECK(!ValidateCloud(broken,cfg,m,plan).ok());
    broken=cloud; broken.buffer.memory_type=MemoryType::CudaDevice; broken.buffer.device_id=1;
    CHECK(!ValidateCloud(broken,cfg,m,plan).ok()); broken.buffer.device_id=0;
    CHECK(ValidateCloud(broken,cfg,m,plan).ok()); CHECK(!PackHost(broken,plan,m,packed).ok());
    m.model_to_ego={10,0,0,1.57079632679f}; CHECK(ValidateCloud(cloud,cfg,m,plan).ok());
    CHECK(PackHost(cloud,plan,m,packed).ok() && near(packed[0],4) && near(packed[1],7));
    m=model(); auto h=head(); h.values[5][0]=5; h.values[5][1]=4; h.values[5][8]=3;
    std::vector<Candidate> cand;
    CHECK(DecodeReference(m,{h},cand).ok()); CHECK(cand.size()==3);
    CHECK(cand[0].label==0 && cand[0].vx==1 && cand[0].vy==11);
    CHECK(cand[2].label==1 && cand[2].vx==3 && cand[2].vy==13);
    DetectionResult result; CHECK(Postprocess(m,cand,cloud.header,result).ok());
    CHECK(result.header.sequence_id==123 && result.objects.size()==3);
    CHECK(result.objects[2].class_id==-7 && result.objects[2].velocity->x==3);
    // Semantic difference from legacy debug path is an explicit model contract.
    m.topk=1; h.values[0][0]=100; // highest heatmap score outside the output range
    CHECK(DecodeReference(m,{h},cand).ok() && cand.empty());
    m.topk_policy=TopKPolicy::FilterThenTopK;
    CHECK(DecodeReference(m,{h},cand).ok() && cand.size()==1 && cand[0].vx==2);
    // Equal scores are ordered by task/class/spatial source index.
    h=head(); h.values[5][0]=4; h.values[5][1]=4;
    CHECK(DecodeReference(m,{h},cand).ok() && cand.front().ordinal==0);
    m=model(); m.topk=2; h=head(); h.values[5][0]=3; h.values[5][1]=5;
    h.values[0][1]=-1; // overlap exactly with candidate 0, different velocity
    CHECK(DecodeReference(m,{h},cand).ok());
    CHECK(Postprocess(m,cand,cloud.header,result).ok() && result.objects.size()==1);
    CHECK(result.objects.front().velocity->x==2 && result.objects.front().velocity->y==12);
    m.model_to_ego={10,0,0,1.57079632679f};
    CHECK(Postprocess(m,cand,cloud.header,result).ok());
    CHECK(near(result.objects[0].velocity->x,-12) && near(result.objects[0].velocity->y,2));
    CHECK(near(result.objects[0].box.yaw,1.57079632679f));
    CHECK(near(result.objects[0].box.center.x,10));
    // Missing/unverified/nonfinite velocity never becomes an invented zero vector.
    m.physical_velocity=false; CHECK(DecodeReference(m,{h},cand).ok());
    CHECK(Postprocess(m,cand,cloud.header,result).ok() && !result.objects[0].velocity);
    m.physical_velocity=true; h.values[4][1]=std::numeric_limits<float>::quiet_NaN();
    CHECK(DecodeReference(m,{h},cand).ok()); CHECK(!cand.front().velocity_valid);
    // IoU and intersection/min differ for a box contained by a larger box.
    Candidate a,b; a.box[3]=a.box[4]=4; b.box[3]=b.box[4]=2;
    CHECK(near(Overlap(a,b,NmsMetric::IoU),0.25f));
    CHECK(near(Overlap(a,b,NmsMetric::IntersectionOverMin),1));
    b.box[0]=10; CHECK(Overlap(a,b,NmsMetric::IoU)==0);
    m=model(); m.self_box=Box3D{{0,0,0},4,4,2,0}; m.self_threshold=0.01f;
    h=head(); h.values[5][0]=5; h.values[5][5]=4;
    CHECK(DecodeReference(m,{h},cand).ok()); CHECK(Postprocess(m,cand,cloud.header,result).ok());
    CHECK(result.objects.size()<=1);
    auto saved=result; cand[0].label=999;
    CHECK(!Postprocess(m,cand,cloud.header,result).ok() && result.objects.size()==saved.objects.size());
    m=model(); h=head(); h.values[5][0]=5;h.values[5][1]=4;
    m.nms=NmsMetric::Circle; m.groups[0].threshold=1; // squared distance, inclusive suppression
    CHECK(DecodeReference(m,{h},cand).ok()); CHECK(Postprocess(m,cand,cloud.header,result).ok() && result.objects.size()==1);
    m.groups[0].threshold=0.99f;
    CHECK(Postprocess(m,cand,cloud.header,result).ok() && result.objects.size()==2);
    // NMS groups use model-global IDs, not mapped IDs. Mapping happens after NMS.
    m=model(); m.groups={{{0},0.1f,20,20},{{1},0.1f,20,20}};
    h=head(); h.values[5][0]=5; h.values[5][6]=4;
    CHECK(ValidateModel(m).ok() && DecodeReference(m,{h},cand).ok());
    CHECK(Postprocess(m,cand,cloud.header,result).ok() && result.objects.size()==2);
    m.label_mapping[1].reset();
    CHECK(Postprocess(m,cand,cloud.header,result).ok() && result.objects.size()==1);
    h.values[3][0]=0; h.values[3][6]=0; // invalid orientation is not yaw zero
    CHECK(DecodeReference(m,{h},cand).ok() && cand.empty());
    // Three-box fixture assembled from separate Orin test1 final-output logs.
    // It isolates score-priority NMS, not an independent detection golden frame.
    // Legacy ApplyPreMaxsize skipped sorting below the cap; task order could
    // retain a lower-scoring two-wheeler and suppress both pedestrians.
    auto make_candidate=[](const std::array<float,7>& box,float score,int label,std::uint64_t ordinal) {
        Candidate c;std::memcpy(c.box,box.data(),sizeof(c.box));
        c.score=score;c.label=label;c.ordinal=ordinal;c.valid=true;return c;
    };
    const auto bike=make_candidate({11.5254f,-1.90898f,0.400146f,1.4779f,0.893008f,1.50853f,-0.349856f},0.741674f,0,0);
    const auto ped_a=make_candidate({10.9224615f,-1.6980468f,0.129394531f,0.251362443f,0.337585151f,0.919445634f,0.139830589f},0.970632195f,1,1);
    const auto ped_b=make_candidate({11.4886723f,-1.89570308f,0.45703125f,0.40959841f,0.373125732f,1.19830513f,3.0236156f},0.919353426f,1,2);
    m=model();m.nms=NmsMetric::IntersectionOverMin;m.groups={{{0,1},0.3f,500,50}};
    m.class_thresholds={0.52f,0.63f};m.final_threshold=0.3f;
    CHECK(std::abs(Overlap(bike,ped_a,m.nms)-0.884844f)<1e-4f);
    CHECK(near(Overlap(bike,ped_b,m.nms),1.0f));
    CHECK(near(Overlap(ped_a,ped_b,m.nms),0.0f));
    for(const auto& order:std::vector<std::vector<Candidate>>{{bike,ped_a,ped_b},{ped_b,bike,ped_a},{ped_a,ped_b,bike}}) {
        CHECK(Postprocess(m,order,cloud.header,result).ok() && result.objects.size()==2);
        CHECK(result.objects[0].class_id==-7 && result.objects[1].class_id==-7);
        CHECK(near(result.objects[0].score,ped_a.score) && near(result.objects[1].score,ped_b.score));
    }
    std::cout<<"CenterPoint CPU contract, decode, mapping, NMS and velocity checks passed\n";
}
