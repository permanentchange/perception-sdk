#include "static_plan.hpp"
#include <algorithm>

namespace perception::bevfusion_det {
StaticCameraPlan BuildStaticCameraPlan(const BEVFusionDetConfig& config,const std::vector<std::string>& slots,const ModelSpec& s) {
    Require(slots.size()==std::size_t(s.views),"Camera slot count/spec mismatch",ErrorCode::InvalidConfig);
    StaticCameraPlan plan;plan.spec=s;plan.cameras.resize(s.views);plan.preprocess.resize(s.views);plan.remap.resize(s.views);plan.remap_enabled.resize(s.views,false);plan.mask.resize(s.views,0.f);
    const Mat4 lidar_from_ego=Transform(config.T_ego_from_lidar).inverse();
    for(std::size_t n=0;n<slots.size();++n) {
        const auto& id=slots[n];
        if(std::find(config.disabled_camera_ids.begin(),config.disabled_camera_ids.end(),id)!=config.disabled_camera_ids.end())continue;
        auto& c=plan.cameras[n];c.valid=true;plan.mask[n]=1.f;
        unsigned width,height;
        if(!config.model_calibrations.empty()) {
            auto cal=std::find_if(config.model_calibrations.begin(),config.model_calibrations.end(),[&](const auto& a){return a.camera_id==id;});
            Require(cal!=config.model_calibrations.end(),"Missing model calibration: "+id,ErrorCode::InvalidConfig);
            using RowMat=Eigen::Matrix<float,4,4,Eigen::RowMajor>;
            c.K=Eigen::Map<const RowMat>(cal->cam2img.data());c.cam2lidar=Eigen::Map<const RowMat>(cal->cam2lidar.data());c.lidar2img=Eigen::Map<const RowMat>(cal->lidar2img.data());
            width=cal->image_width;height=cal->image_height;
        } else {
            auto cal=std::find_if(config.cameras.begin(),config.cameras.end(),[&](const auto& a){return a.camera_id==id;});
            Require(cal!=config.cameras.end(),"Missing camera calibration: "+id,ErrorCode::InvalidConfig);
            c.cam2lidar=lidar_from_ego*Transform(cal->T_ego_from_camera);
            c.K(0,0)=cal->fx;c.K(1,1)=cal->fy;c.K(0,2)=cal->cx;c.K(1,2)=cal->cy;
            c.lidar2img=c.K*c.cam2lidar.inverse();width=cal->image_width;height=cal->image_height;
        }
        try {plan.preprocess[n]=MakePreprocessPlan(width,height,s);}
        catch(const Failure& e) {throw Failure(ErrorCode::InvalidConfig,"Camera "+id+": "+e.what());}
        c.aug=plan.preprocess[n].augmentation;
        const auto undistortion=std::find_if(config.camera_undistortions.begin(),config.camera_undistortions.end(),
            [&](const auto& value){return value.camera_id==id;});
        if(undistortion!=config.camera_undistortions.end()) {
            camera::FisheyeCalibration source;
            source.source_width=undistortion->source_width;
            source.source_height=undistortion->source_height;
            source.intrinsic=undistortion->source_intrinsic;
            source.coefficients=undistortion->coefficients;
            camera::PinholeCalibration rectified;
            rectified.width=width;rectified.height=height;
            rectified.intrinsic={c.K(0,0),c.K(1,1),c.K(0,2),c.K(1,2)};
            const auto& p=plan.preprocess[n];
            camera::ImageRegion region{static_cast<std::uint32_t>(p.left),
                static_cast<std::uint32_t>(p.top),
                static_cast<std::uint32_t>(p.crop_width),
                static_cast<std::uint32_t>(p.crop_height)};
            try {
                plan.remap[n]=camera::BuildOpenCVFisheyeRemapPlan(
                    source,rectified,region,undistortion->border_rgb);
            } catch(const std::exception& e) {
                throw Failure(ErrorCode::InvalidConfig,"Camera "+id+" undistortion: "+e.what());
            }
            plan.remap_enabled[n]=true;
        }
    }
    // Reuse the original arithmetic, truncation and stable ordering once at Create.
    plan.geometry=Geometry(plan.cameras,s);
    plan.pool=MakePoolPlan(plan.geometry,plan.mask,s);
    return plan;
}
} // namespace perception::bevfusion_det
