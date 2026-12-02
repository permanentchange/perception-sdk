#include "algorithms/bevfusion_det/ops.hpp"
#include <iostream>
#include <limits>
#define CHECK(x) do {if(!(x))throw std::runtime_error(#x);}while(false)
int main(){try{
    using namespace perception;using namespace perception::bf1111;
    std::vector<float> scores(21600,0);auto q=Queries(scores);CHECK(q.front()==0&&q.back()==199);scores[21599]=1;CHECK(Queries(scores)[0]==21599);
    float points[]={0,0,0,1,1, 0,0,0,3,1, -8,0,0,1,1};PointCloudView p;p.buffer={points,sizeof(points),MemoryType::Host,-1};p.point_count=3;p.point_stride=20;
    const char* names[]={"x","y","z","intensity","has_intensity"};for(int i=0;i<5;++i)p.fields.push_back({names[i],ScalarType::Float32,std::size_t(i)*4});
    auto v=Voxelize(p);CHECK(v.counts.size()==1&&v.counts[0]==2&&v.means[3]==2&&v.points.size()==10);
    std::vector<float> many;
    for(int i=0;i<20;++i)many.insert(many.end(),{0,0,0,float(i),1});
    p.buffer={many.data(),many.size()*4,MemoryType::Host,-1};p.point_count=20;
    v=Voxelize(p);CHECK(v.counts[0]==10&&v.means[3]==4.5f);CheckSparseCapacity(v);
    bool rejected=false;scores[0]=std::numeric_limits<float>::quiet_NaN();
    try{(void)Queries(scores);}catch(const Failure&){rejected=true;}CHECK(rejected);
    many[0]=std::numeric_limits<float>::infinity();rejected=false;
    try{(void)Voxelize(p);}catch(const Failure&){rejected=true;}CHECK(rejected);
    std::map<std::string,std::vector<float>> pred;for(auto name:{"center","rot","vel"})pred[name].resize(400);pred["dim"].resize(600);pred["height"].resize(200);pred["score"].resize(1800);
    BEVFusionDetConfig c;FrameHeader h;auto d=Decode(pred,c,h);CHECK(d.objects.size()==200&&d.objects[0].class_id==0&&!d.objects[0].velocity&&d.objects[0].box.center.z==0);
    pred["height"][0]=4;CHECK(Decode(pred,c,h).objects.size()==199);
    c.T_ego_from_lidar.translation={100,0,0};auto translated=Decode(pred,c,h);CHECK(translated.objects.size()==199&&translated.objects[0].box.center.x==92);
    std::array<Camera,5> cams;auto geometry=Geometry(cams);CHECK(MakePoolPlan(geometry,std::vector<float>(5,0)).order.empty());
    std::cout<<"BF1111 voxel, query ties, bottom-Z filter and velocity policy passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
