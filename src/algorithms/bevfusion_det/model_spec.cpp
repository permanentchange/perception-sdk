#include "model_spec.hpp"
#include "ops.hpp"
#include <cmath>
#include <climits>
#include <set>

namespace perception::bevfusion_det {
namespace {
void Check(bool ok,const std::string& why){Require(ok,why,ErrorCode::InvalidConfig);}
template<class T> void Finite(const T& a){for(auto v:a)Check(std::isfinite(v),"Nonfinite model_spec value");}
template<class T> void Dimensions(const T& a){std::int64_t n=1;for(auto v:a){Check(v>0&&n<=INT_MAX/v,"Invalid/overflowing model dimensions");n*=v;}}
bool Close(double a,double b){return std::abs(a-b)<=1e-6*std::max(1.,std::abs(b));}
}
void ValidateSpec(ModelSpec& s){
    Finite(s.point_range);Finite(s.post_range);Finite(s.voxel);Finite(s.mean);Finite(s.stddev);Finite(s.dbound);Finite(s.pc_range);
    Dimensions(s.grid);Dimensions(s.sparse_shape);Dimensions(s.image);Dimensions(s.feature);Dimensions(s.bev);Dimensions(s.sparse_dense);
    Dimensions(std::array<int,1>{s.max_voxels[0]});Dimensions(std::array<int,1>{s.max_voxels[1]});
    for(int v:{s.views,s.camera_channels,s.classes,s.queries,s.hidden,s.lidar_channels,s.max_points,s.stride,s.nms_kernel})Check(v>0,"Invalid scalar model dimension");
    for(int a=0;a<3;++a){
        Check(s.voxel[a]>0&&Close((double(s.point_range[a+3])-s.point_range[a])/s.voxel[a],s.grid[a]),"Point range/voxel/grid mismatch");
        Check(s.stddev[a]>0,"Invalid normalization std");Check(s.post_range[a]<=s.post_range[a+3],"Invalid decode range");
        const auto& b=s.pool_bounds[a];Finite(b);Check(b[1]>b[0]&&b[2]>0,"Invalid pool bounds");
        double cells=(double(b[1])-b[0])/b[2];Check(cells>=1&&cells<=INT_MAX&&Close(cells,std::round(cells)),"Invalid pool grid");s.pool_grid[a]=std::lround(cells);
        // DepthLSS constructs bx in Python double, stores bx/dx as Float32,
        // then subtracts dx/2 in Float32 before torch.long truncation.
        s.pool_step[a]=static_cast<float>(b[2]);
        s.pool_origin[a]=static_cast<float>(b[0]+b[2]/2.)-s.pool_step[a]/2.f;
        Check(std::isfinite(s.pool_origin[a])&&std::isfinite(s.pool_step[a])&&s.pool_step[a]>0,"Invalid Float32 pool origin/step");
    }
    Dimensions(s.pool_grid);Check(s.pool_grid[2]==1,"Only single-height pooling supported");
    Check(s.sparse_shape[0]>=s.grid[2]&&s.sparse_shape[1]==s.grid[1]&&s.sparse_shape[2]==s.grid[0],"Sparse grid mismatch");
    Check(std::int64_t(s.bev[0])*s.stride==s.grid[1]&&std::int64_t(s.bev[1])*s.stride==s.grid[0],"BEV grid mismatch");
    Check(s.sparse_dense[0]==1&&std::int64_t(s.sparse_dense[1])*s.sparse_dense[2]==s.lidar_channels&&s.sparse_dense[3]==s.bev[0]&&s.sparse_dense[4]==s.bev[1],"Sparse Z fold mismatch");
    Check(s.pc_range[0]==s.point_range[0]&&s.pc_range[1]==s.point_range[1],"Decode origin mismatch");
    Check(std::isfinite(s.crop_keep)&&s.crop_keep>0&&s.crop_keep<=1&&std::isfinite(s.score_threshold),"Invalid crop/model threshold");
    Check(s.nms_kernel>=3&&s.nms_kernel%2&&s.nms_kernel<=std::min(s.bev[0],s.bev[1]),"Invalid local-max kernel");
    Check(s.queries<=std::int64_t(s.classes)*s.BevPixels(),"Too many queries");
    Check(s.dbound[0]<s.dbound[1]&&s.dbound[2]>0,"Invalid dbound");
    Check(s.frustum_x.size()==std::size_t(s.feature[1])&&s.frustum_y.size()==std::size_t(s.feature[0])&&
          (!s.frustum_depth.empty()&&s.frustum_depth.size()<=INT_MAX),"Missing/invalid frustum_axes; re-export V2 model");
    Check(s.frustum_depth.back()<s.dbound[1]&&
          (s.frustum_depth.back()+s.dbound[2]>=s.dbound[1]||Close(s.frustum_depth.back()+s.dbound[2],s.dbound[1])),"Frustum depth count mismatch");
    for(const auto* a:{&s.frustum_x,&s.frustum_y,&s.frustum_depth}){Finite(*a);for(std::size_t i=1;i<a->size();++i)Check((*a)[i]>(*a)[i-1],"Nonincreasing frustum axis");}
    Check(s.frustum_x.front()==0&&s.frustum_y.front()==0&&(s.feature[1]==1||s.frustum_x.back()==s.image[1]-1)&&(s.feature[0]==1||s.frustum_y.back()==s.image[0]-1),"Frustum endpoints mismatch");
    for(std::size_t i=0;i<s.frustum_depth.size();++i)Check(Close(s.frustum_depth[i],s.dbound[0]+double(i)*s.dbound[2]),"Depth axis mismatch");
    Check(s.class_names.size()==std::size_t(s.classes)&&s.slots.size()==std::size_t(s.views),"Class/camera spec mismatch");
    for(const auto* names:{&s.class_names,&s.slots}){std::set<std::string> unique;for(const auto& n:*names)Check(!n.empty()&&unique.insert(n).second,"Empty/duplicate class or camera name");}
    for(auto dims:{std::vector<int>{s.views,3,s.image[0],s.image[1]}, {s.views,s.Depth(),s.feature[0],s.feature[1],3},
                  {s.views,s.camera_channels,s.feature[0],s.feature[1]}, {s.camera_channels,s.pool_grid[0],s.pool_grid[1]},
                  {s.classes,s.bev[0],s.bev[1]}, {s.hidden,s.bev[0],s.bev[1]}, {s.lidar_channels,s.bev[0],s.bev[1]}, {s.classes,s.queries}})Dimensions(dims);
}
std::map<std::string,GraphSpec> ExpectedGraphs(const ModelSpec& s){
    std::map<std::string,GraphSpec> g;
    auto put=[&](const std::string& graph,bool input,const std::string& name,std::initializer_list<std::int64_t> shape){
        (input?g[graph].inputs:g[graph].outputs)[name]={name=="query_ids"?"int64":"float32",shape};};
    put("camera",true,"images",{s.views,3,s.image[0],s.image[1]});put("camera",true,"sparse_depth",{s.views,1,s.image[0],s.image[1]});put("camera",true,"camera_mask",{s.views});
    put("camera",false,"camera_features",{s.views,s.camera_channels,s.feature[0],s.feature[1]});put("camera",false,"depth_probabilities",{s.views,s.Depth(),s.feature[0],s.feature[1]});
    put("bev_features",true,"camera_bev",{1,s.camera_channels,s.pool_grid[1],s.pool_grid[0]});put("bev_features",true,"lidar_bev",{1,s.lidar_channels,s.bev[0],s.bev[1]});
    for(auto graph:{"bev_features","query_decoder"}){
        put(graph,std::string(graph)=="query_decoder","features",{1,s.hidden,s.bev[0],s.bev[1]});
        put(graph,std::string(graph)=="query_decoder","local_scores",{1,s.classes,s.bev[0],s.bev[1]});
    }
    put("bev_features",false,"dense_logits",{1,s.classes,s.bev[0],s.bev[1]});put("query_decoder",true,"query_ids",{1,s.queries});
    for(auto pair:std::map<std::string,int>{{"heatmap",s.classes},{"center",2},{"height",1},{"dim",3},{"rot",2},{"vel",2},{"score",s.classes}})put("query_decoder",false,pair.first,{1,pair.second,s.queries});
    return g;
}
}
