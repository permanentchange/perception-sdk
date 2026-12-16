#pragma once
#include <cmath>
#include "algorithms/bevfusion_det/ops.hpp"
#include "algorithms/bevfusion_det/static_plan.hpp"
#include "algorithms/bevfusion_det/sparse_contract.hpp"
namespace perception::bevfusion_det {
inline ModelSpec FixtureSpec(){
    ModelSpec s;s.point_range={-8,-8,-1,16,8,3};s.post_range={-10,-10,-1,18,10,3};s.voxel={.05f,.05f,.1f};s.grid={480,320,40};s.sparse_shape={41,320,480};
    s.image={224,384};s.feature={28,48};s.bev={40,60};s.max_voxels={120000,160000};s.sparse_dense={1,128,2,40,60};s.pc_range={-8,-8};
    s.views=5;s.camera_channels=80;s.classes=9;s.queries=200;s.hidden=128;s.lidar_channels=256;s.max_points=10;s.stride=8;s.nms_kernel=3;
    s.dbound={1,30,.5f};s.pool_bounds={{{-8,16,.2f},{-8,8,.2f},{-1,3,4}}};
    for(int i=0;i<48;++i)s.frustum_x.push_back((383.f/47)*(i/8*8)+(383.f/47)*(i%8));
    for(int i=0;i<28;++i)s.frustum_y.push_back(i<24?(223.f/27)*(i/8*8)+(223.f/27)*(i%8):223.f-(223.f/27)*(27-i));
    for(int i=0;i<58;++i)s.frustum_depth.push_back(1.f+.5f*i);
    for(int i=0;i<5;++i){s.slots.push_back("camera_image_"+std::to_string(i));}
    for(int i=0;i<9;++i){s.class_names.push_back("class_"+std::to_string(i));}
    ValidateSpec(s);return s;
}
inline const ModelSpec& TestSpec(){static const auto s=FixtureSpec();return s;}
inline SparseContract FixtureSparse(){SparseContract c;c.input_shape=TestSpec().sparse_shape;SparseStage s;s.name="first_stride";s.bound=200000;s.input=0;s.output=1;s.input_shape=c.input_shape;s.output_shape={21,160,240};s.kernel={3,3,3};s.stride={2,2,2};s.padding={1,1,1};s.dilation={1,1,1};c.stages.push_back(s);return c;}
inline Voxels Voxelize(const PointCloudView& p){return Voxelize(p,TestSpec());}
inline const Voxels& Voxelize(const PointCloudView& p,VoxelWorkspace& w){return Voxelize(p,w,TestSpec());}
inline void CheckSparseCapacity(const Voxels& v,SparseCapacityWorkspace& w){CheckSparseCapacity(v.coors,FixtureSparse(),w);}
inline void CheckSparseCapacity(const Voxels& v){SparseCapacityWorkspace w;CheckSparseCapacity(v,w);}
// Explicit former training crop used only by the frozen CPU-reference fixtures.
inline BEVFusionDetCameraPreprocessing FixturePreprocessing(unsigned w,unsigned h,const ModelSpec& s){
    BEVFusionDetCameraPreprocessing c;
    const bool wide=std::abs(double(w)/h-16./9)<.001;
    unsigned cw=wide?std::nearbyint(w*(s.views==2?.8:.9)):w;
    unsigned ch=std::nearbyint(cw*double(s.image[0])/s.image[1]);
    c.crop=BEVFusionDetCrop{wide?(w-cw)/2:0,wide?(h-ch)/2:0,cw,ch};
    c.resize={unsigned(s.image[1]),unsigned(s.image[0]),true};
    c.normalize=s.views==2?BEVFusionDetNormalize{{1,2,3},{2,4,8}}:BEVFusionDetNormalize{{123.675f,116.28f,103.53f},{58.395f,57.12f,57.375f}};
    return c;
}
inline PreprocessPlan MakePreprocessPlan(unsigned w,unsigned h,const ModelSpec& s){return MakePreprocessPlan(w,h,FixturePreprocessing(w,h,s));}
inline PreprocessPlan MakePreprocessPlan(unsigned w,unsigned h){return MakePreprocessPlan(w,h,TestSpec());}
inline std::vector<float> Preprocess(const ImageView& im,Mat4& m,const ModelSpec& s){auto p=MakePreprocessPlan(im.width,im.height,s);m=p.augmentation;ImageWorkspace work;std::vector<float> out(3*s.ImagePixels());Preprocess(im,p,work,out.data(),out.size());return out;}
inline std::vector<float> Preprocess(const ImageView& im,Mat4& m){return Preprocess(im,m,TestSpec());}
inline std::vector<float> Geometry(const std::array<Camera,5>& cams){return Geometry(std::vector<Camera>(cams.begin(),cams.end()),TestSpec());}
inline PoolPlan MakePoolPlan(const std::vector<float>& g,const std::vector<float>& m){return MakePoolPlan(g,m,TestSpec());}
inline std::vector<std::int64_t> Queries(const std::vector<float>& scores){return Queries(scores,TestSpec());}
inline void Queries(const std::vector<float>& scores,std::vector<std::int64_t>& ids){Queries(scores,ids,TestSpec());}
inline DetectionResult Decode(const std::map<std::string,std::vector<float>>& p,const BEVFusionDetConfig& c,const FrameHeader& h){return Decode(p,c,h,TestSpec());}
inline StaticCameraPlan BuildStaticCameraPlan(const BEVFusionDetConfig& c,const std::vector<std::string>& ids){return BuildStaticCameraPlan(c,ids,TestSpec());}
inline StaticCameraPlan FixtureCameraPlan(){StaticCameraPlan p;p.spec=TestSpec();p.cameras.resize(5);p.preprocess.resize(5);p.sampling.resize(5);p.mask.resize(5);return p;}
inline ModelSpec SmallSpec(){
    auto s=FixtureSpec();s.point_range={1,-3,-1,6,0,1};s.voxel={.25f,.25f,.5f};s.grid={20,12,4};s.sparse_shape={5,12,20};
    s.bev={6,10};s.lidar_channels=4;s.sparse_dense={1,2,2,6,10};s.views=2;s.image={8,12};s.feature={2,3};s.camera_channels=3;
    s.dbound={2,5,1};s.pool_bounds={{{1,6,.5f},{-3,0,.5f},{-1,1,2}}};s.classes=3;s.class_names={"a","b","c"};s.queries=7;s.hidden=8;s.pc_range={1,-3};s.stride=2;
    s.post_range={1,-3,-1,6,0,1};s.max_voxels={4,6};s.max_points=2;s.slots={"left","right"};
    s.frustum_x={0,5.5,11};s.frustum_y={0,7};s.frustum_depth={2,3,4};ValidateSpec(s);return s;
}

}
