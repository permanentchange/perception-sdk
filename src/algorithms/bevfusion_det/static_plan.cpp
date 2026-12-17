#include "static_plan.hpp"
#include <algorithm>
#include <cmath>
#include <climits>
#include <limits>

namespace perception::bevfusion_det {
namespace {
void Check(bool ok,const char* why){Require(ok,why,ErrorCode::InvalidConfig);}
void CheckIntrinsic(const std::array<double,4>& k) {
    for(auto v:k)Check(std::isfinite(v)&&std::isfinite(float(v)),"Nonfinite camera intrinsic");
    Check(k[0]>0&&k[1]>0&&float(k[0])>0&&float(k[1])>0,"Invalid camera focal length");
}
using XY=std::array<double,2>;
double Distance(XY a,XY b){return std::hypot(a[0]-b[0],a[1]-b[1]);}
}
// Precompute an area approximation using uniform subpixel sampling in the
// output footprint, each sample inverse-mapped and bilinearly reconstructed.
// Combine duplicate source texels; no high-resolution map is generated.
FusedSamplingPlan BuildFusedSamplingPlan(const PreprocessPlan& p,bool antialias,
    const camera::FisheyeCalibration* source,const camera::PinholeCalibration* target,
    std::array<unsigned char,3> border) {
    Check(bool(source)==bool(target),"Incomplete fisheye mapping");
    FusedSamplingPlan plan;
    plan.source_width=source?source->source_width:p.width;
    plan.source_height=source?source->source_height:p.height;plan.border=border;
    Check(plan.source_width&&plan.source_height&&plan.source_width<=16384&&plan.source_height<=16384,"Invalid source dimensions");
    const double sx=double(p.crop_width)/p.output_width,sy=double(p.crop_height)/p.output_height;
    auto map=[&](double u,double v)->XY{
        double x=p.left+(u+.5)*sx-.5,y=p.top+(v+.5)*sy-.5;
        if(source)return camera::FisheyeSourcePixel(*source,*target,x,y);
        return {x,y};
    };
    // Explicit resource budget; never silently reduce the requested filtering.
    constexpr std::size_t MaxTaps=32u*1024u*1024u;
    std::vector<std::pair<int,double>> samples;
    const auto count=std::size_t(p.output_width)*p.output_height;
    Check(count<=MaxTaps,"Fused sampling output exceeds plan budget");
    plan.offsets.reserve(count+1);
    for(int y=0;y<p.output_height;++y)for(int x=0;x<p.output_width;++x){
        int nx=1,ny=1;
        if(antialias) {
            double dx=0,dy=0;
            for(double t:{-.5,0.,.5}){
                dx=std::max(dx,Distance(map(x-.5,y+t),map(x+.5,y+t)));
                dy=std::max(dy,Distance(map(x+t,y-.5),map(x+t,y+.5)));
            }
            Check(std::isfinite(dx)&&std::isfinite(dy)&&dx<=32&&dy<=32,"Antialias footprint exceeds supported 32 samples/axis");
            nx=std::max(1,int(std::ceil(dx)));ny=std::max(1,int(std::ceil(dy)));
        }
        samples.clear();const double sample_weight=1./(nx*ny);
        for(int j=0;j<ny;++j)for(int i=0;i<nx;++i){
            auto uv=map(x+(i+.5)/nx-.5,y+(j+.5)/ny-.5);
            if(!source){
                uv[0]=std::clamp(uv[0],double(p.left),double(p.left+p.crop_width-1));
                uv[1]=std::clamp(uv[1],double(p.top),double(p.top+p.crop_height-1));
            }
            if(!std::isfinite(uv[0])||!std::isfinite(uv[1])||uv[0]<=-1||uv[1]<=-1||uv[0]>=plan.source_width||uv[1]>=plan.source_height){samples.emplace_back(-1,sample_weight);continue;}
            int ix=int(std::floor(uv[0])),iy=int(std::floor(uv[1]));
            double fx=uv[0]-ix,fy=uv[1]-iy;
            for(int b=0;b<2;++b)for(int a=0;a<2;++a){
                double w=sample_weight*(a?fx:1-fx)*(b?fy:1-fy);if(w==0)continue;
                int xx=ix+a,yy=iy+b;
                int index=xx>=0&&yy>=0&&xx<int(plan.source_width)&&yy<int(plan.source_height)?yy*int(plan.source_width)+xx:-1;
                samples.emplace_back(index,w);
            }
        }
        std::stable_sort(samples.begin(),samples.end(),[](auto a,auto b){return a.first<b.first;});
        plan.offsets.push_back(static_cast<int>(plan.taps.size()));
        for(std::size_t n=0;n<samples.size();){
            auto index=samples[n].first;double weight=0;
            do{weight+=samples[n++].second;}while(n<samples.size()&&samples[n].first==index);
            Check(plan.taps.size()<MaxTaps,"Fused sampling plan exceeds per-camera resource budget");
            plan.taps.push_back({index,float(weight)});
        }
    }
    plan.offsets.push_back(static_cast<int>(plan.taps.size()));
    return plan;
}
void FusedImageReference(const ImageView& image,const PreprocessPlan& p,const FusedSamplingPlan& plan,float* out,std::size_t size) {
    ValidateImageInput(image,plan.source_width,plan.source_height);
    const auto count=std::size_t(p.output_width)*p.output_height;
    Require(out&&size>=3*count,"Invalid fused output",ErrorCode::InternalError);
    auto& plane=image.planes[0];const auto* src=static_cast<const unsigned char*>(plane.buffer.data);
    for(std::size_t i=0;i<count;++i)for(int c=0;c<3;++c){
        float sum=0;
        for(int j=plan.offsets[i];j<plan.offsets[i+1];++j){
            const auto t=plan.taps[j];
            unsigned char v=t.index<0?plan.border[c]:src[std::size_t(t.index/plan.source_width)*plane.row_stride_bytes+std::size_t(t.index%plan.source_width)*3+c];
            sum+=float(v)*t.weight;
        }
        const float pixel=std::clamp(std::floor(sum+.5f),0.f,255.f);
        out[c*count+i]=(pixel-p.mean[c])/p.stddev[c];
    }
}
StaticCameraPlan BuildStaticCameraPlan(const BEVFusionDetConfig& config,const std::vector<std::string>& slots,const ModelSpec& s) {
    Check(slots.size()==std::size_t(s.views),"Camera slot count/spec mismatch");
    StaticCameraPlan plan;plan.spec=s;plan.cameras.resize(s.views);plan.preprocess.resize(s.views);plan.sampling.resize(s.views);plan.mask.resize(s.views,0.f);
    const Mat4 point_cloud_from_ego=Transform(config.T_ego_from_point_cloud).inverse();
    for(std::size_t n=0;n<slots.size();++n) {
        const auto& id=slots[n];if(std::find(config.disabled_camera_ids.begin(),config.disabled_camera_ids.end(),id)!=config.disabled_camera_ids.end())continue;
        auto it=std::find_if(config.cameras.begin(),config.cameras.end(),[&](const auto& a){return a.camera_id==id;});
        Require(it!=config.cameras.end(),"Missing camera: "+id,ErrorCode::InvalidConfig);
        const auto& a=*it;const auto& src=a.source;const auto& pre=a.preprocessing;
        auto& c=plan.cameras[n];c.valid=true;plan.mask[n]=1.f;
        try {
            CheckIntrinsic(src.intrinsic);
            Check(src.width&&src.height&&src.width<=16384&&src.height<=16384,"Invalid source dimensions");
            const bool fish=src.model==BEVFusionDetCameraModel::OpenCVFisheye;
            Check(fish||src.model==BEVFusionDetCameraModel::Pinhole,"Unknown source model");
            Check(fish==bool(pre.undistort)&&!(fish&&a.native_calibration),"Undistort requires raw fisheye source");
            camera::FisheyeCalibration raw{src.width,src.height,src.intrinsic,src.distortion};
            camera::PinholeCalibration rect{src.width,src.height,src.intrinsic};
            if(fish){
                for(auto d:src.distortion)Check(std::isfinite(d),"Invalid distortion");
                const auto& u=*pre.undistort;
                Check(u.width&&u.height&&u.width<=16384&&u.height<=16384,"Invalid rectified dimensions");
                Check(bool(u.intrinsic)!=bool(u.balance)&&(!u.intrinsic||!u.fov_scale),"Specify either K' or balance/fov_scale");
                rect=u.intrinsic?camera::PinholeCalibration{u.width,u.height,*u.intrinsic}:
                    camera::EstimateFisheyePinhole(raw,u.width,u.height,*u.balance,u.fov_scale.value_or(1));
                CheckIntrinsic(rect.intrinsic);
            }
            if(a.native_calibration){
                using RowMat=Eigen::Matrix<float,4,4,Eigen::RowMajor>;
                auto& m=*a.native_calibration;
                c.K=Eigen::Map<const RowMat>(m.cam2img.data());c.cam2lidar=Eigen::Map<const RowMat>(m.cam2lidar.data());c.lidar2img=Eigen::Map<const RowMat>(m.lidar2img.data());
            }else{
                c.cam2lidar=point_cloud_from_ego*Transform(a.T_ego_from_camera);
                c.K(0,0)=rect.intrinsic[0];c.K(1,1)=rect.intrinsic[1];c.K(0,2)=rect.intrinsic[2];c.K(1,2)=rect.intrinsic[3];
                c.lidar2img=c.K*c.cam2lidar.inverse();
            }
            // Preserve training-facing Float32 projection and augmentation arithmetic.
            rect.intrinsic={c.K(0,0),c.K(1,1),c.K(0,2),c.K(1,2)};
            auto& p=plan.preprocess[n];p=MakePreprocessPlan(rect.width,rect.height,pre);
            Check(p.output_width==s.image[1]&&p.output_height==s.image[0],"Resize/model mismatch");
            c.aug=p.augmentation;
            plan.sampling[n]=BuildFusedSamplingPlan(p,pre.resize.antialias,fish?&raw:nullptr,fish?&rect:nullptr,fish?pre.undistort->border_rgb:std::array<unsigned char,3>{});
        }catch(const std::exception& e){throw Failure(ErrorCode::InvalidConfig,"Camera "+id+": "+e.what());}
    }
    plan.geometry=Geometry(plan.cameras,s);plan.pool=MakePoolPlan(plan.geometry,plan.mask,s);return plan;
}
} // namespace perception::bevfusion_det
