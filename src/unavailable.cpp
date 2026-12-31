#include <perception/bevfusion.hpp>
#include <perception/grae_3dmot.hpp>
#include <perception/centerpoint_voxel.hpp>

namespace perception {
// Formal builds NEVER substitute synthetic data for missing algorithms.
Status LoadBEVFusionConfig(const std::string&,BEVFusionConfig&) {return {ErrorCode::NotSupported,"BEVFusion is not implemented in this build"};}
Status CreateBEVFusion(const BEVFusionConfig&,std::unique_ptr<IBEVFusion>&) {return {ErrorCode::NotSupported,"BEVFusion is not implemented in this build"};}
#ifndef PERCEPTION_HAS_GRAE_3DMOT
Status LoadGRAETrackerConfig(const std::string&,GRAETrackerConfig&) {return {ErrorCode::NotSupported,"GRAE is not implemented in this build"};}
Status LoadGRAETrackerConfig(const std::string& path,GRAETrackerConfig& output,const std::string&) {return LoadGRAETrackerConfig(path,output);}
Status CreateGRAETracker(const GRAETrackerConfig&,std::unique_ptr<ITracker>&) {return {ErrorCode::NotSupported,"GRAE is not implemented in this build"};}
#endif
#ifndef PERCEPTION_HAS_CENTERPOINT_VOXEL
Status LoadCenterPointVoxelConfig(const std::string&,CenterPointVoxelConfig&) {return {ErrorCode::NotSupported,"CenterPoint backend was not built"};}
Status LoadCenterPointVoxelConfig(const std::string& path,CenterPointVoxelConfig& output,const std::string&) {return LoadCenterPointVoxelConfig(path,output);}
Status CreateCenterPointVoxel(const CenterPointVoxelConfig&,std::unique_ptr<ILidarDetector>&) {return {ErrorCode::NotSupported,"CenterPoint backend was not built"};}
#endif
} // namespace perception
