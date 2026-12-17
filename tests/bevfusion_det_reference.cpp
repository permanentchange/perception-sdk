#include "bevfusion_det_fixture.hpp"
// Independent CPU references for fixed camera plans, voxel semantics and capacity checks.
#include "algorithms/bevfusion_det/static_plan.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>

using namespace perception;
using namespace perception::bevfusion_det;
#define CHECK(x) do {if(!(x))throw std::runtime_error(std::string("line ")+std::to_string(__LINE__)+": " #x);}while(false)
namespace {
template<class F> bool Fails(F f,ErrorCode code=ErrorCode::InvalidArgument) {
    try {f();}catch(const Failure& e){CHECK(e.code==code);return true;}return false;
}
template<class T> bool Same(const std::vector<T>& a,const std::vector<T>& b) {
    return a.size()==b.size() && (a.empty() || std::memcmp(a.data(),b.data(),a.size()*sizeof(T))==0);
}
// Independent first-occurrence voxel reference, retained for numerical regression.
Voxels ReferenceVoxels(const PointCloudView& cloud) {
    Voxels out;std::unordered_map<int,int> ids;std::vector<std::array<float,20>> sums;
    const char* names[]={"x","y","z","intensity","has_intensity"};
    std::array<std::size_t,5> offsets{};
    for(int c=0;c<5;++c)for(const auto& f:cloud.fields)if(f.name==names[c])offsets[c]=f.offset_bytes;
    const auto* data=static_cast<const unsigned char*>(cloud.buffer.data);
    for(std::size_t p=0;p<cloud.point_count;++p) {
        std::array<float,5> v{};
        for(int c=0;c<5;++c)std::memcpy(&v[c],data+p*cloud.point_stride+offsets[c],4);
        if(!(v[0]>-8&&v[0]<16&&v[1]>-8&&v[1]<8&&v[2]>-1&&v[2]<3))continue;
        out.points.insert(out.points.end(),v.begin(),v.end());
        const int x=std::floor((v[0]+8)/.05f),y=std::floor((v[1]+8)/.05f),z=std::floor((v[2]+1)/.1f);
        if(x<0||x>=480||y<0||y>=320||z<0||z>=40)continue;
        const int key=(z*320+y)*480+x;auto it=ids.find(key);int index;
        if(it==ids.end()) {
            if(ids.size()>=160000)continue;
            index=static_cast<int>(ids.size());ids.emplace(key,index);
            out.coors.insert(out.coors.end(),{0,z,y,x});out.counts.push_back(0);sums.push_back({});
        }else index=it->second;
        if(out.counts[index]>=10)continue;
        const int lane=out.counts[index]%4;++out.counts[index];
        for(int c=0;c<5;++c)sums[index][lane*5+c]+=v[c];
    }
    for(std::size_t i=0;i<sums.size();++i)for(int c=0;c<5;++c)out.means.push_back(((sums[i][c]+sums[i][5+c])+sums[i][10+c])+sums[i][15+c]);
    for(std::size_t i=0;i<out.means.size();++i)out.means[i]/=out.counts[i/5];
    return out;
}
bool ReferenceCapacity(const Voxels& vox) {
    std::vector<std::array<int,3>> active;
    for(std::size_t i=0;i<vox.coors.size();i+=4)active.push_back({vox.coors[i+1],vox.coors[i+2],vox.coors[i+3]});
    const int shapes[4][3]={{21,160,240},{11,80,120},{5,40,60},{2,40,60}};
    for(int layer=0;layer<4;++layer) {
        const std::array<int,3> kernel=layer==3?std::array<int,3>{3,1,1}:std::array<int,3>{3,3,3};
        const std::array<int,3> stride=layer==3?std::array<int,3>{2,1,1}:std::array<int,3>{2,2,2};
        const std::array<int,3> pad=layer==3?std::array<int,3>{0,0,0}:layer==2?std::array<int,3>{0,1,1}:std::array<int,3>{1,1,1};
        std::unordered_set<int> unique;std::vector<std::array<int,3>> next;
        for(auto p:active) {
            for(int z=0;z<kernel[0];++z) {
                for(int y=0;y<kernel[1];++y) {
                    for(int x=0;x<kernel[2];++x) {
                        std::array<int,3> o{p[0]+pad[0]-z,p[1]+pad[1]-y,p[2]+pad[2]-x};bool valid=true;
                        for(int a=0;a<3;++a){if(o[a]%stride[a])valid=false;o[a]/=stride[a];if(o[a]<0||o[a]>=shapes[layer][a])valid=false;}
                        if(!valid)continue;
                        const int key=(o[0]*shapes[layer][1]+o[1])*shapes[layer][2]+o[2];
                        if(unique.insert(key).second){if(unique.size()>200000)return false;next.push_back(o);}
                    }
                }
            }
        }
        active=std::move(next);
    }return true;
}
PointCloudView Cloud(std::vector<float>& points,int stride=5,int offset=0) {
    PointCloudView v;v.buffer={points.data(),points.size()*4,MemoryType::Host,-1};
    v.point_count=points.size()/stride;v.point_stride=stride*4;
    const char* names[]={"x","y","z","intensity","has_intensity"};
    for(int i=0;i<5;++i)v.fields.push_back({names[i],ScalarType::Float32,std::size_t(i+offset)*4});
    return v;
}
void CheckVoxels(const PointCloudView& cloud,VoxelWorkspace& work) {
    const auto expected=ReferenceVoxels(cloud);const auto& actual=Voxelize(cloud,work);
    CHECK(Same(expected.points,actual.points));CHECK(Same(expected.coors,actual.coors));
    CHECK(Same(expected.counts,actual.counts));CHECK(Same(expected.means,actual.means));
}
void TestVoxelWorkspace() {
    VoxelWorkspace work;std::vector<float> points;
    for(int i=0;i<23;++i)points.insert(points.end(),{.01f,.01f,.01f,float(i),1});
    points.insert(points.end(),{-8,0,0,1,1,16,0,0,1,1,0,-8,0,1,1,0,8,0,1,1,0,0,-1,1,1,0,0,3,1,1});
    points.insert(points.end(),{15.99f,7.99f,2.99f,12,0,-7.99f,-7.99f,-.99f,0,0});
    CheckVoxels(Cloud(points),work);CHECK(work.voxels.counts[0]==10);CHECK(work.voxels.points.size()==25*5);
    const auto* keys=work.keys.data();const auto* sums=work.sums.data();const auto* means=work.voxels.means.data();
    CheckVoxels(Cloud(points),work);CHECK(work.keys.data()==keys&&work.sums.data()==sums&&work.voxels.means.data()==means);
    std::vector<float> padded;
    for(std::size_t i=0;i<points.size();i+=5){padded.push_back(-77);padded.insert(padded.end(),points.begin()+i,points.begin()+i+5);padded.push_back(77);}
    CheckVoxels(Cloud(padded,7,1),work);
    points[3]=std::numeric_limits<float>::quiet_NaN();CHECK(Fails([&]{Voxelize(Cloud(points),work);}));
    points[3]=0;points[4]=2;CHECK(Fails([&]{Voxelize(Cloud(points),work);}));points[4]=1;
    CheckVoxels(Cloud(points),work); // A rejected input must not leave stale scratch.
    std::vector<float> large;
    for(int i=0;i<160010;++i) {
        const int x=i%480,y=(i/480)%320,z=i/(480*320);
        large.insert(large.end(),{-8+(x+.25f)*.05f,-8+(y+.25f)*.05f,-1+(z+.25f)*.1f,float(i%255),1});
    }
    // A full voxel table must still accept later points of an existing voxel.
    const std::vector<float> first(large.begin(),large.begin()+5);large.insert(large.end(),first.begin(),first.end());
    CheckVoxels(Cloud(large),work);CHECK(work.voxels.counts.size()==160000);CHECK(work.voxels.counts[0]==2);
    std::mt19937 rng(42);std::vector<float> random;
    for(int i=0;i<40000;++i)random.insert(random.end(),{float(rng()%2600)/100-9,float(rng()%1800)/100-9,float(rng()%500)/100-1.5f,float(rng()%256),float(rng()%2)});
    CheckVoxels(Cloud(random),work);CheckVoxels(Cloud(points),work);
    VoxelWorkspace other;CheckVoxels(Cloud(points),other);CHECK(other.keys.data()!=work.keys.data());
}
void TestCapacity() {
    SparseCapacityWorkspace work;Voxels tiled;
    for(int z=1;z<40;++z)for(int y=1;y<320;y+=4)for(int x=1;x<480;x+=4) {
        if((z-1)%4==0 && tiled.coors.size()/4<25001)tiled.coors.insert(tiled.coors.end(),{0,z,y,x});
    }
    Voxels boundary=tiled;boundary.coors.resize(25000*4);
    CHECK(ReferenceCapacity(boundary));CheckSparseCapacity(boundary,work);
    CHECK(!ReferenceCapacity(tiled));CHECK(Fails([&]{CheckSparseCapacity(tiled,work);},ErrorCode::InferenceFailed));
    const auto* words=work.occupied.data();CHECK(work.occupied.size()==12600);
    Voxels dense;
    for(int i=0;i<30000;++i)dense.coors.insert(dense.coors.end(),{0,(i/(40*40))%40,(i/40)%40,i%40});
    CHECK(ReferenceCapacity(dense));CheckSparseCapacity(dense,work);CHECK(work.occupied.data()==words);
    std::mt19937 rng(91);
    for(int count:{1,25000,25001,40000,80000}) {
        Voxels v;
        for(int i=0;i<count;++i)v.coors.insert(v.coors.end(),{0,int(rng()%40),int(rng()%320),int(rng()%480)});
        CHECK(!Fails([&]{CheckSparseCapacity(v,work);},ErrorCode::InferenceFailed)==ReferenceCapacity(v));
    }
    CheckSparseCapacity(dense,work); // Reset the bitmap after a rejecting frame.
}
// Independent coefficient and two-pass UInt8 bicubic reference.
struct Weight {int start;std::vector<int> values;};
std::vector<Weight> ReferenceWeights(int in,int out) {
    auto cubic=[](double x){x=std::abs(x);return x<1?((1.5*x-2.5)*x)*x+1:x<2?(((-.5*x+2.5)*x-4)*x)+2:0;};
    const double scale=double(in)/out,filter=std::max(1.,scale),support=2*filter;
    std::vector<Weight> result;
    for(int i=0;i<out;++i) {
        double center=(i+.5)*scale;int first=std::max(0,int(center-support+.5)),last=std::min(in,int(center+support+.5));
        std::vector<double> values;double sum=0;
        for(int k=first;k<last;++k){double a=cubic((k-center+.5)/filter);values.push_back(a);sum+=a;}
        Weight w;w.start=first;
        for(double a:values){a=a/sum*(1<<22);w.values.push_back(int(a+(a<0?-.5:.5)));}result.push_back(w);
    }return result;
}
std::vector<float> ReferenceImage(const ImageView& image,Mat4& aug) {
    auto round_even=[](double v){double f=std::floor(v),r=v-f;return int(f+(r>.5||(r==.5&&int(f)%2)));};
    int cw,ch,left,top;
    if(std::abs(double(image.width)/image.height-16./9)<.001){cw=round_even(image.width*.9);ch=round_even(cw*224./384);left=(int(image.width)-cw)/2;top=(int(image.height)-ch)/2;}
    else {cw=image.width;ch=round_even(cw*224./384);left=top=0;}
    auto cx=ReferenceWeights(cw,384),cy=ReferenceWeights(ch,224);
    std::vector<unsigned char> tmp(ch*384*3),rgb(224*384*3);std::vector<float> out(3*224*384);
    const auto& plane=image.planes[0];const auto* src=static_cast<const unsigned char*>(plane.buffer.data);
    for(int y=0;y<ch;++y)for(int x=0;x<384;++x)for(int c=0;c<3;++c){int sum=1<<21;const auto& w=cx[x];for(std::size_t k=0;k<w.values.size();++k)sum+=src[(y+top)*plane.row_stride_bytes+(w.start+k+left)*3+c]*w.values[k];tmp[(y*384+x)*3+c]=std::clamp(sum>>22,0,255);}
    for(int y=0;y<224;++y)for(int x=0;x<384;++x)for(int c=0;c<3;++c){int sum=1<<21;const auto& w=cy[y];for(std::size_t k=0;k<w.values.size();++k)sum+=tmp[((w.start+k)*384+x)*3+c]*w.values[k];rgb[(y*384+x)*3+c]=std::clamp(sum>>22,0,255);}
    const float mean[]={123.675f,116.28f,103.53f},stdv[]={58.395f,57.12f,57.375f};
    for(int c=0;c<3;++c)for(int i=0;i<224*384;++i)out[c*224*384+i]=(float(rgb[i*3+c])-mean[c])/stdv[c];
    aug=Mat4::Identity();aug(0,0)=384.f/cw;aug(1,1)=224.f/ch;aug(0,3)=-left*aug(0,0);aug(1,3)=-top*aug(1,1);return out;
}
void TestImagePlans() {
    ImageWorkspace work;std::vector<float> actual(3*224*384);
    for(auto size:{std::pair<unsigned,unsigned>{1600,900},{1280,1024},{96,54},{100,80}}) {
        ImageView image;image.width=size.first;image.height=size.second;
        const std::size_t stride=image.width*3+17;
        std::vector<unsigned char> pixels(stride*image.height);
        image.planes.push_back({{pixels.data(),pixels.size(),MemoryType::HostPinned,-1},stride});
        const auto plan=MakePreprocessPlan(image.width,image.height);const auto* coefficients=plan.horizontal.data();
        for(int frame=0;frame<2;++frame) {
            for(std::size_t i=0;i<pixels.size();++i)pixels[i]=static_cast<unsigned char>((i*37+frame*61)%256);
            Mat4 aug;const auto expected=ReferenceImage(image,aug);
            Preprocess(image,plan,work,actual.data(),actual.size());CHECK(Same(expected,actual));CHECK((aug.array()==plan.augmentation.array()).all());
            const auto* buffer=work.horizontal.data();Preprocess(image,plan,work,actual.data(),actual.size());CHECK(work.horizontal.data()==buffer);
        }
        CHECK(plan.horizontal.data()==coefficients);
        auto bad=image;bad.width++;CHECK(Fails([&]{Preprocess(bad,plan,work,actual.data(),actual.size());}));
        bad=image;bad.planes[0].buffer.size_bytes=(bad.height-1)*bad.planes[0].row_stride_bytes+std::size_t(bad.width)*3-1;CHECK(Fails([&]{Preprocess(bad,plan,work,actual.data(),actual.size());}));
        bad=image;bad.pixel_format=PixelFormat::BGR8;CHECK(Fails([&]{Preprocess(bad,plan,work,actual.data(),actual.size());}));
        Preprocess(image,plan,work,actual.data(),actual.size());
    }
}
void TestStaticCameras() {
    std::vector<std::string> slots;BEVFusionDetConfig cfg;
    cfg.T_ego_from_point_cloud.translation={.2,-.1,0};
    cfg.T_ego_from_point_cloud.rotation={std::sqrt(.5),0,0,std::sqrt(.5)};
    for(int n=0;n<5;++n) {
        slots.push_back("camera_image_"+std::to_string(n));BEVFusionDetCameraConfig c;
        c.camera_id=slots.back();c.source.width=640;c.source.height=360;c.source.intrinsic={400,410,320,180};c.preprocessing=FixturePreprocessing(640,360,TestSpec());
        c.T_ego_from_camera.translation={double(n)/10,0,0};cfg.cameras.push_back(c);
    }
    cfg.disabled_camera_ids={slots[4]};cfg.cameras[4].source.intrinsic[0]=std::numeric_limits<double>::quiet_NaN();cfg.cameras[4].source.width=0;
    const auto plan=BuildStaticCameraPlan(cfg,slots);CHECK(plan.mask==std::vector<float>({1,1,1,1,0}));
    CHECK(std::abs(plan.cameras[0].cam2lidar(0,3)-.1f)<1e-6f&&std::abs(plan.cameras[0].cam2lidar(1,3)-.2f)<1e-6f);
    std::array<Camera,5> expected;
    const Mat4 point_cloud_from_ego=Transform(cfg.T_ego_from_point_cloud).inverse();
    for(int n=0;n<4;++n) {
        const auto& cal=cfg.cameras[n];auto& c=expected[n];c.valid=true;
        c.cam2lidar=point_cloud_from_ego*Transform(cal.T_ego_from_camera);
        c.K(0,0)=cal.source.intrinsic[0];c.K(1,1)=cal.source.intrinsic[1];c.K(0,2)=cal.source.intrinsic[2];c.K(1,2)=cal.source.intrinsic[3];c.lidar2img=c.K*c.cam2lidar.inverse();
        c.aug=MakePreprocessPlan(cal.source.width,cal.source.height).augmentation;
    }
    CHECK(Same(plan.geometry,Geometry(expected)));
    const auto reference=MakePoolPlan(Geometry(expected),plan.mask);
    CHECK(Same(plan.pool.order,reference.order)&&Same(plan.pool.starts,reference.starts)&&Same(plan.pool.ranks,reference.ranks));
    CHECK(!plan.pool.order.empty());CHECK(plan.preprocess[4].horizontal.empty());
    BEVFusionDetConfig native=cfg;native.cameras.clear();
    using RowMat=Eigen::Matrix<float,4,4,Eigen::RowMajor>;
    for(int n=0;n<5;++n) {
        BEVFusionDetCameraCalibration c;
        Eigen::Map<RowMat>(c.cam2img.data())=expected[n].K;
        Eigen::Map<RowMat>(c.cam2lidar.data())=expected[n].cam2lidar;
        Eigen::Map<RowMat>(c.lidar2img.data())=expected[n].lidar2img;auto cam=cfg.cameras[n];cam.native_calibration=c;native.cameras.push_back(cam);
    }
    const auto native_plan=BuildStaticCameraPlan(native,slots);CHECK(Same(plan.geometry,native_plan.geometry));
    CHECK(Same(plan.pool.order,native_plan.pool.order));
    cfg.cameras[0].T_ego_from_camera.translation.x+=1;
    const auto changed=BuildStaticCameraPlan(cfg,slots);CHECK(!Same(changed.geometry,plan.geometry));CHECK(Same(plan.geometry,Geometry(expected)));
    for(int n=0;n<4;++n)cfg.cameras[n].T_ego_from_camera.translation.x=10000;
    const auto empty=BuildStaticCameraPlan(cfg,slots);CHECK(empty.pool.order.empty()&&empty.pool.starts==std::vector<int>({0}));
}
void TestQueryReuse() {
    std::vector<float> scores(21600);for(std::size_t i=0;i<scores.size();++i)scores[i]=float(i%7);
    std::vector<std::int64_t> expected(21600);std::iota(expected.begin(),expected.end(),0);
    std::stable_sort(expected.begin(),expected.end(),[&](auto a,auto b){return scores[a]>scores[b];});expected.resize(200);
    std::vector<std::int64_t> ids;Queries(scores,ids);CHECK(ids==expected);const auto* p=ids.data();Queries(scores,ids);CHECK(ids.data()==p&&ids==expected);
}
}
int main() {
    try {
        TestVoxelWorkspace();TestCapacity();TestImagePlans();TestStaticCameras();TestQueryReuse();
        std::cout<<"BEVFusionDet CPU references: camera plans, capacity, buffer reuse and numerical rules passed\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
