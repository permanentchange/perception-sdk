#include "bevfusion_det_fixture.hpp"
#include <climits>
#include <cmath>
#include <iostream>
#include <numeric>
#define CHECK(x) do{if(!(x))throw std::runtime_error(#x);}while(false)
using namespace perception;
using namespace perception::bevfusion_det;
template<class F>void Reject(F f){try{f();}catch(const Failure&){return;}throw std::runtime_error("invalid model accepted");}
int main(){try{
    auto s=SmallSpec();const auto ports=ExpectedGraphs(s);CHECK(ports.at("camera").inputs.at("images").shape==std::vector<std::int64_t>({2,3,8,12}));
    std::vector<float> scores(180,0);scores[168]=1;auto ids=Queries(scores,s);CHECK(ids==std::vector<std::int64_t>({168,0,1,2,3,4,5}));
    std::vector<Camera> cameras(2);cameras[0].valid=true;auto geometry=Geometry(cameras,s);CHECK(geometry.size()==2*3*2*3*3);
    CHECK(geometry[0]==0&&geometry[2]==2);const auto last=(3*2*3-1)*3;CHECK(geometry[last]==44&&geometry[last+1]==28&&geometry[last+2]==4);
    // Explicit axes, including one-ULP perturbations, must be consumed verbatim.
    s.frustum_x[1]=std::nextafter(5.5f,7.f);ValidateSpec(s);geometry=Geometry(cameras,s);CHECK(geometry[3]==s.frustum_x[1]*2);
    auto pool=MakePoolPlan(geometry,{1,0},s);for(auto p:pool.order)CHECK(p<18);
    float points[]={1.1f,-2.9f,-.9f,11,1,1.2f,-2.8f,-.8f,12,0,1.4f,-2.9f,-.9f,21,1};
    PointCloudView cloud;cloud.buffer={points,sizeof(points),MemoryType::Host,-1};cloud.point_count=3;cloud.point_stride=20;
    const char* names[]={"x","y","z","intensity","has_intensity"};for(int i=0;i<5;++i)cloud.fields.push_back({names[i],ScalarType::Float32,std::size_t(i)*4});
    auto v=Voxelize(cloud,s);CHECK(v.counts==std::vector<std::int32_t>({2,1}));CHECK(v.coors==std::vector<std::int32_t>({0,0,0,0,0,0,0,1}));CHECK(v.means[3]==11.5f);
    auto plan=MakePreprocessPlan(160,90,s);CHECK(plan.crop_width==128&&plan.crop_height==85&&plan.left==16&&plan.top==2);
    std::vector<unsigned char> rgb(160*90*3,18);ImageView image;image.width=160;image.height=90;image.planes={{{rgb.data(),rgb.size(),MemoryType::Host,-1},160*3}};
    Mat4 aug;auto normalized=Preprocess(image,aug,s);CHECK(normalized.size()==3*8*12&&normalized.front()==8.5f&&normalized.back()==1.875f);
    std::map<std::string,std::vector<float>> pred;for(auto pair:std::map<std::string,int>{{"center",2},{"rot",2},{"vel",2},{"height",1},{"dim",3},{"score",3}})pred[pair.first].resize(pair.second*7);
    for(int i=0;i<7;++i){pred["center"][i]=1;pred["center"][7+i]=1;pred["score"][i]=.3f;}
    pred["score"][1]=.4f;pred["score"][7+2]=.5f;
    BEVFusionDetConfig cfg;cfg.score_threshold=0;s.score_threshold=.3f;auto decoded=Decode(pred,cfg,{},s);CHECK(decoded.objects.size()==2&&decoded.objects[0].score==.4f&&decoded.objects[1].class_id==1);
    cfg.score_threshold=.4f;CHECK(Decode(pred,cfg,{},s).objects.size()==2);cfg.score_threshold=.5f;CHECK(Decode(pred,cfg,{},s).objects.size()==1);
    s.score_threshold=0;cfg.score_threshold=0;pred["height"][0]=-.5f;pred["height"][1]=-.5001f;cfg.T_ego_from_point_cloud.translation={100,0,0};decoded=Decode(pred,cfg,{},s);CHECK(decoded.objects.size()==6&&decoded.objects[0].box.center.x==101.5f&&decoded.objects[0].box.center.z==-.5f);
    cfg.point_cloud_frame_id="sensor_points";cfg.ego_frame_id="vehicle";
    cfg.T_ego_from_point_cloud.translation={10,-2,.5};cfg.T_ego_from_point_cloud.rotation={std::sqrt(.5),0,0,std::sqrt(.5)};
    decoded=Decode(pred,cfg,{123,7,"vehicle"},s);
    CHECK(std::abs(decoded.objects[0].box.center.x-12.5f)<1e-5f&&std::abs(decoded.objects[0].box.center.y+.5f)<1e-5f);
    CHECK(std::abs(decoded.objects[0].box.center.z)<1e-5f&&std::abs(decoded.objects[0].box.yaw-float(M_PI/2))<1e-5f);
    CHECK(decoded.header.frame_id=="vehicle"&&decoded.header.timestamp_ns==123&&decoded.header.sequence_id==7);
    auto bad=s;bad.views=INT_MAX;Reject([&]{ValidateSpec(bad);});bad=s;bad.frustum_x.clear();Reject([&]{ValidateSpec(bad);});
    // Capacity is per sparse node and topology, including submanifold nodes.
    SparseContract graph;graph.input_shape={5,12,20};SparseStage stage;stage.name="expand";stage.input=0;stage.output=1;stage.input_shape=graph.input_shape;stage.output_shape={3,6,10};stage.kernel={3,3,3};stage.stride={2,2,2};stage.padding={1,1,1};stage.dilation={1,1,1};stage.bound=8;graph.stages={stage};
    SparseCapacityWorkspace work;std::vector<std::int32_t> coors{0,1,1,1};CheckSparseCapacity(coors,graph,work);CHECK(work.coordinates[1].size()==8);
    graph.stages[0].bound=7;Reject([&]{CheckSparseCapacity(coors,graph,work);});graph.stages[0].bound=8;CheckSparseCapacity(coors,graph,work);
    stage.subm=true;stage.input=1;stage.output=1;stage.bound=7;stage.name="subm";graph.stages.push_back(stage);Reject([&]{CheckSparseCapacity(coors,graph,work);});
    std::cout<<"PASS explicit V2 dimensions, axes, numerics, threshold boundaries and sparse node capacities\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
