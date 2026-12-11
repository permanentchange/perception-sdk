#include "ops.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <set>

namespace perception::bevfusion_det {
Mat4 Transform(const RigidTransform& t) {
    const auto& r=t.rotation;
    Eigen::Quaterniond q(r.w,r.x,r.y,r.z);
    Require(q.coeffs().allFinite() && std::abs(q.norm()-1)<1e-5,"Invalid unit quaternion");
    Mat4 out=Mat4::Identity();out.block<3,3>(0,0)=q.toRotationMatrix().cast<float>();
    out(0,3)=t.translation.x;out(1,3)=t.translation.y;out(2,3)=t.translation.z;
    Require(out.allFinite(),"Nonfinite transform");return out;
}
void RequireTensorShape(const std::vector<std::int64_t>& actual,
                        const std::vector<std::int64_t>& expected,const std::string& name) {
    Require(actual==expected,"Incompatible tensor shape: "+name,ErrorCode::ModelLoadFailed);
}
namespace {
std::size_t ScalarBytes(ScalarType type) {
    switch (type) {
    case ScalarType::Int8: case ScalarType::UInt8: return 1;
    case ScalarType::Int16: case ScalarType::UInt16: return 2;
    case ScalarType::Int32: case ScalarType::UInt32: case ScalarType::Float32: return 4;
    case ScalarType::Int64: case ScalarType::UInt64: case ScalarType::Float64: return 8;
    }
    return 0;
}
void HostBuffer(const BufferView& buffer, std::size_t bytes) {
    Require(buffer.memory_type==MemoryType::Host || buffer.memory_type==MemoryType::HostPinned,
            "BEVFusionDet supports Host/HostPinned buffers only",ErrorCode::UnsupportedFormat);
    Require(buffer.device_id==-1 && buffer.data && buffer.size_bytes>=bytes,"Invalid/short host buffer");
}
} // namespace
std::array<std::size_t,5> ValidatePointInput(const PointCloudView& cloud) {
    Require(cloud.point_count>0 && cloud.point_count<=10000000,"Point count must be in [1,10000000]");
    Require(cloud.point_stride>=20 && cloud.point_stride<=4096 &&
            cloud.point_count<=SIZE_MAX/cloud.point_stride,"Invalid/overflowing point stride/count");
    HostBuffer(cloud.buffer,cloud.point_count*cloud.point_stride);
    std::set<std::string> seen;
    for (std::size_t i=0;i<cloud.fields.size();++i) {
        const auto& field=cloud.fields[i];const auto bytes=ScalarBytes(field.scalar_type);
        const auto lower=[](char c){return c>='a' && c<='z';};
        Require(!field.name.empty() && lower(field.name.front()) &&
                std::all_of(field.name.begin(),field.name.end(),[&](char c){return lower(c) || (c>='0' && c<='9') || c=='_';}) &&
                seen.insert(field.name).second && bytes>0 && field.offset_bytes<=cloud.point_stride &&
                bytes<=cloud.point_stride-field.offset_bytes,"Invalid/duplicate point field");
        for (std::size_t j=0;j<i;++j) {
            const auto& other=cloud.fields[j];
            Require(field.offset_bytes>=other.offset_bytes+ScalarBytes(other.scalar_type) ||
                    other.offset_bytes>=field.offset_bytes+bytes,"Overlapping point fields");
        }
    }
    const std::array<std::string,5> names={"x","y","z","intensity","has_intensity"};
    std::array<std::size_t,5> offsets{};
    for (std::size_t c=0;c<names.size();++c) {
        const auto it=std::find_if(cloud.fields.begin(),cloud.fields.end(),[&](const auto& f){return f.name==names[c];});
        Require(it!=cloud.fields.end() && it->scalar_type==ScalarType::Float32,
                "Missing/invalid Float32 point field: "+names[c]);
        offsets[c]=it->offset_bytes;
    }
    return offsets;
}
void ValidateImageInput(const ImageView& image,unsigned width,unsigned height) {
    Require(image.pixel_format==PixelFormat::RGB8 && image.planes.size()==1,"Expected single plane RGB8");
    Require(width>0 && height>0 && image.width==width && image.height==height,"Image/calibration dimensions differ");
    Require(std::size_t(width)<=SIZE_MAX/3,"Image row size overflow");
    const std::size_t row=std::size_t(width)*3;
    const auto& plane=image.planes[0];
    Require(plane.row_stride_bytes>=row && std::size_t(height-1)<=(SIZE_MAX-row)/plane.row_stride_bytes,
            "Invalid/overflowing image stride");
    HostBuffer(plane.buffer,std::size_t(height-1)*plane.row_stride_bytes+row);
}
const Voxels& Voxelize(const PointCloudView& cloud,VoxelWorkspace& work,const ModelSpec& s) {
    const auto offsets=ValidatePointInput(cloud);
    auto& out=work.voxels;auto& sums=work.sums;
    out.points.clear();out.means.clear();out.coors.clear();out.counts.clear();sums.clear();
    // Model-bounded occupied slots; load factor <= 1/2, no node allocation.
    // Lookup placement never determines voxel order: first input occurrence does.
    std::size_t slots=2;
    while(slots<2*std::min<std::size_t>(cloud.point_count,s.max_voxels[1]))slots*=2;
    if(work.keys.size()<slots)work.keys.resize(slots);
    if(work.ids.size()<work.keys.size())work.ids.resize(work.keys.size());
    std::fill(work.keys.begin(),work.keys.end(),-1);
    const auto mask=work.keys.size()-1;
    const auto* data=static_cast<const unsigned char*>(cloud.buffer.data);
    for(std::size_t p=0;p<cloud.point_count;++p) {
        std::array<float,5> v{};
        for(int c=0;c<5;++c) {std::memcpy(&v[c],data+p*cloud.point_stride+offsets[c],4);Require(std::isfinite(v[c]),"Nonfinite point");}
        Require(v[4]==0 || v[4]==1,"has_intensity must be 0 or 1");
        if(!(v[0]>s.point_range[0] && v[0]<s.point_range[3] && v[1]>s.point_range[1] && v[1]<s.point_range[4] && v[2]>s.point_range[2] && v[2]<s.point_range[5])) continue;
        // Depth projection uses all range-filtered points, not only VFE samples.
        out.points.insert(out.points.end(),v.begin(),v.end());
        const int x=std::floor((v[0]-s.point_range[0])/s.voxel[0]),y=std::floor((v[1]-s.point_range[1])/s.voxel[1]),z=std::floor((v[2]-s.point_range[2])/s.voxel[2]);
        if(x<0 || x>=s.grid[0] || y<0 || y>=s.grid[1] || z<0 || z>=s.grid[2]) continue;
        const int key=(z*s.grid[1]+y)*s.grid[0]+x;
        std::uint32_t hash=static_cast<std::uint32_t>(key);
        hash^=hash>>16;hash*=0x7feb352du;hash^=hash>>15;
        std::size_t slot=hash&mask;
        while(work.keys[slot]!=-1 && work.keys[slot]!=key)slot=(slot+1)&mask;
        int index;
        if(work.keys[slot]==-1) {
            if(out.counts.size()>=std::size_t(s.max_voxels[1])) continue;
            index=static_cast<int>(out.counts.size());work.keys[slot]=key;work.ids[slot]=index;
            out.coors.insert(out.coors.end(),{0,z,y,x});out.counts.push_back(0);sums.push_back({});
        } else index=work.ids[slot];
        if(out.counts[index]>=s.max_points) continue;
        // Keep the original four-accumulator reduction and combination order.
        const int lane=out.counts[index]%4;++out.counts[index];
        for(int c=0;c<5;++c) sums[index][lane*5+c]+=v[c];
    }
    Require(!sums.empty(),"No accepted voxel; empty-cloud fusion is unsupported");
    out.means.resize(sums.size()*5);
    for(std::size_t i=0;i<sums.size();++i) for(int c=0;c<5;++c) out.means[i*5+c]=((sums[i][c]+sums[i][5+c])+sums[i][10+c])+sums[i][15+c];
    for(std::size_t i=0;i<out.means.size();++i)out.means[i]/=out.counts[i/5];
    return out;
}
Voxels Voxelize(const PointCloudView& cloud,const ModelSpec& s) {
    VoxelWorkspace work;Voxelize(cloud,work,s);return std::move(work.voxels);
}
namespace {
double Cubic(double x) {
    x=std::abs(x);
    if(x<1) return ((1.5*x-2.5)*x)*x+1;
    if(x<2) return (((-.5*x+2.5)*x-4)*x)+2;
    return 0;
}
std::vector<ResizeCoefficient> Coefficients(int in,int out) {
    const double scale=double(in)/out,filter=std::max(1.,scale),support=2*filter;
    std::vector<ResizeCoefficient> result;
    for(int i=0;i<out;++i) {
        double center=(i+.5)*scale;
        int start=std::max(0,int(center-support+.5)),end=std::min(in,int(center+support+.5));
        std::vector<double> w;double sum=0;
        for(int k=start;k<end;++k) {double a=Cubic((k-center+.5)/filter);w.push_back(a);sum+=a;}
        ResizeCoefficient c;c.start=start;
        for(double a:w) {a=a/sum*(1<<22);c.weights.push_back(int(a+(a<0?-.5:.5)));}
        result.push_back(std::move(c));
    }return result;
}
int RoundEven(double value) {const double f=std::floor(value),r=value-f;return int(f+(r>.5 || (r==.5 && int(f)%2)));}
}
PreprocessPlan MakePreprocessPlan(unsigned width,unsigned height,const ModelSpec& s) {
    Require(width>0 && height>0 && width<=16384 && height<=16384,"Invalid image dimensions");
    int cw,ch,left,top;double aspect=double(width)/height;
    if(std::abs(aspect-16./9)<.001) {cw=RoundEven(width*double(s.crop_keep));ch=RoundEven(cw*double(s.image[0])/s.image[1]);left=(int(width)-cw)/2;top=(int(height)-ch)/2;}
    else {Require(std::abs(aspect-5./4)<.001,"Unsupported image aspect ratio");cw=width;ch=RoundEven(cw*double(s.image[0])/s.image[1]);left=top=0;}
    Require(cw>0 && ch>0 && left>=0 && top>=0 && left+cw<=int(width) && top+ch<=int(height),"Invalid crop");
    Require(std::int64_t(ch)*s.image[1]*3<=INT32_MAX,"Image resize workspace overflows kernel index");
    PreprocessPlan plan;plan.width=width;plan.height=height;
    plan.output_height=s.image[0];plan.output_width=s.image[1];plan.mean=s.mean;plan.stddev=s.stddev;
    plan.crop_width=cw;plan.crop_height=ch;plan.left=left;plan.top=top;
    plan.horizontal=Coefficients(cw,s.image[1]);plan.vertical=Coefficients(ch,s.image[0]);
    auto& aug=plan.augmentation;
    aug(0,0)=float(s.image[1])/cw;aug(1,1)=float(s.image[0])/ch;aug(0,3)=-left*aug(0,0);aug(1,3)=-top*aug(1,1);
    return plan;
}
void Preprocess(const ImageView& im,const PreprocessPlan& plan,ImageWorkspace& work,float* out,std::size_t size) {
    const int oh=plan.output_height,ow=plan.output_width;
    ValidateImageInput(im,plan.width,plan.height);
    const auto& p=im.planes[0];
    Require(out && size>=std::size_t(3)*oh*ow,"Preprocess output buffer too short",ErrorCode::InternalError);
    const int ch=plan.crop_height,left=plan.left,top=plan.top;
    const auto& cx=plan.horizontal;const auto& cy=plan.vertical;
    auto& tmp=work.horizontal;auto& rgb=work.rgb;
    tmp.resize(ch*ow*3);rgb.resize(oh*ow*3);
    const auto* src=static_cast<const unsigned char*>(p.buffer.data);
    for(int y=0;y<ch;++y) for(int x=0;x<ow;++x) for(int c=0;c<3;++c) {
        int sum=1<<21;const auto& a=cx[x];
        for(std::size_t k=0;k<a.weights.size();++k) sum+=src[(y+top)*p.row_stride_bytes+(a.start+k+left)*3+c]*a.weights[k];
        tmp[(y*ow+x)*3+c]=std::clamp(sum>>22,0,255);
    }
    for(int y=0;y<oh;++y) for(int x=0;x<ow;++x) for(int c=0;c<3;++c) {
        int sum=1<<21;const auto& a=cy[y];
        for(std::size_t k=0;k<a.weights.size();++k) sum+=tmp[((a.start+k)*ow+x)*3+c]*a.weights[k];
        rgb[(y*ow+x)*3+c]=std::clamp(sum>>22,0,255);
    }
    const auto& mean=plan.mean;const auto& stdv=plan.stddev;
    for(int c=0;c<3;++c) for(int i=0;i<oh*ow;++i) out[c*oh*ow+i]=(float(rgb[i*3+c])-mean[c])/stdv[c];
}
std::vector<float> Preprocess(const ImageView& im,Mat4& aug,const ModelSpec& s) {
    const auto plan=MakePreprocessPlan(im.width,im.height,s);ImageWorkspace work;
    std::vector<float> out(3*s.ImagePixels());Preprocess(im,plan,work,out.data(),out.size());aug=plan.augmentation;return out;
}
std::vector<float> Geometry(const std::vector<Camera>& cams,const ModelSpec& s) {
    Require(cams.size()==std::size_t(s.views),"Invalid camera geometry slots");
    std::vector<float> out(std::size_t(s.views)*s.Depth()*s.FeaturePixels()*3,0);
    for(int n=0;n<s.views;++n) {
        if(!cams[n].valid) continue;
        const auto& c=cams[n];Eigen::Matrix3f inv=Eigen::Matrix3f::Zero(),ki=Eigen::Matrix3f::Zero();
        for(int a=0;a<3;++a)inv(a,a)=1.f/c.aug(a,a);
        ki(0,0)=1.f/c.K(0,0);ki(1,1)=1.f/c.K(1,1);ki(2,2)=1;
        ki(0,2)=-c.K(0,2)/c.K(0,0);ki(1,2)=-c.K(1,2)/c.K(1,1);
        Eigen::Matrix3f combine=Eigen::Matrix3f::Zero();
        for(int i=0;i<3;++i)for(int j=0;j<3;++j)for(int k=0;k<3;++k)combine(i,j)+=c.cam2lidar(i,k)*ki(k,j);
        for(int d=0;d<s.Depth();++d) for(int y=0;y<s.feature[0];++y) for(int x=0;x<s.feature[1];++x) {
            Eigen::Vector3f p(s.frustum_x[x],s.frustum_y[y],s.frustum_depth[d]);p=inv*(p-c.aug.block<3,1>(0,3));
            p.x()*=p.z();p.y()*=p.z();Eigen::Vector3f transformed=Eigen::Vector3f::Zero();
            for(int i=0;i<3;++i){for(int j=0;j<3;++j)transformed[i]+=combine(i,j)*p[j];transformed[i]+=c.cam2lidar(i,3);}p=transformed;
            std::size_t i=(((n*s.Depth()+d)*s.feature[0]+y)*s.feature[1]+x)*3;
            for(int a=0;a<3;++a) out[i+a]=p[a];
        }
    }return out;
}
void Queries(const std::vector<float>& scores,std::vector<std::int64_t>& ids,const ModelSpec& s) {
    Require(scores.size()==std::size_t(s.classes*s.BevPixels()),"Invalid local score shape");
    for(float v:scores) Require(std::isfinite(v),"Nonfinite local score");
    ids.resize(scores.size());std::iota(ids.begin(),ids.end(),0);
    std::stable_sort(ids.begin(),ids.end(),[&](auto a,auto b){return scores[a]>scores[b];});ids.resize(s.queries);
}
std::vector<std::int64_t> Queries(const std::vector<float>& scores,const ModelSpec& s) {
    std::vector<std::int64_t> ids;Queries(scores,ids,s);return ids;
}
PoolPlan MakePoolPlan(const std::vector<float>& geometry,const std::vector<float>& mask,const ModelSpec& s) {
    Require(geometry.size()==std::size_t(s.views*s.Depth()*s.FeaturePixels()*3) && mask.size()==std::size_t(s.views),"Invalid pool geometry");
    std::vector<std::pair<int,int>> kept;
    for(int p=0;p<s.views*s.Depth()*s.FeaturePixels();++p) {
        if(mask[p/(s.Depth()*s.FeaturePixels())]==0)continue;
        const float a=(geometry[p*3]-s.pool_origin[0])/s.pool_step[0],b=(geometry[p*3+1]-s.pool_origin[1])/s.pool_step[1],c=(geometry[p*3+2]-s.pool_origin[2])/s.pool_step[2];
        Require(std::isfinite(a)&&std::isfinite(b)&&std::isfinite(c),"Nonfinite geometry",ErrorCode::InferenceFailed);
        // Test continuous bounds only to prevent C++ out-of-range integer UB;
        // truncation still admits the interval (-1,0) exactly like torch.long.
        if(a<=-1||a>=s.pool_grid[0]||b<=-1||b>=s.pool_grid[1]||c<=-1||c>=1)continue;
        int x=int(a),y=int(b),z=int(c);if(x>=0&&x<s.pool_grid[0]&&y>=0&&y<s.pool_grid[1]&&z==0)kept.emplace_back(y*s.pool_grid[0]+x,p);
    }
    std::stable_sort(kept.begin(),kept.end(),[](auto a,auto b){return a.first<b.first;});PoolPlan plan;
    for(std::size_t i=0;i<kept.size();++i){if(i==0||kept[i].first!=kept[i-1].first){plan.starts.push_back(i);plan.ranks.push_back(kept[i].first);}plan.order.push_back(kept[i].second);}plan.starts.push_back(kept.size());return plan;
}
DetectionResult Decode(const std::map<std::string,std::vector<float>>& p,const BEVFusionDetConfig& cfg,const FrameHeader& header,const ModelSpec& s) {
    for(const auto& entry:std::map<std::string,int>{{"center",2},{"height",1},{"dim",3},{"rot",2},{"vel",2},{"score",s.classes}}) {
        const auto it=p.find(entry.first);Require(it!=p.end()&&it->second.size()==std::size_t(entry.second)*s.queries,"Invalid prediction shape",ErrorCode::InferenceFailed);
        for(float v:it->second)Require(std::isfinite(v),"Nonfinite prediction",ErrorCode::InferenceFailed);
    }
    auto get=[&](const std::string& n,int c,int q){return p.at(n).at(c*s.queries+q);};
    const Mat4 t=Transform(cfg.T_ego_from_lidar);float yaw_offset=std::atan2(t(1,0),t(0,0));
    DetectionResult out;out.header=header;out.header.frame_id=cfg.ego_frame_id;
    for(int q=0;q<s.queries;++q) {
        Detection d;d.class_id=0;d.score=get("score",0,q);
        for(int c=1;c<s.classes;++c) if(get("score",c,q)>d.score){d.score=get("score",c,q);d.class_id=c;}
        Require(std::isfinite(d.score),"Nonfinite model score",ErrorCode::InferenceFailed);
        if(s.score_threshold!=0 && !(d.score>s.score_threshold))continue;
        float x=get("center",0,q)*s.stride*s.voxel[0]+s.pc_range[0],y=get("center",1,q)*s.stride*s.voxel[1]+s.pc_range[1];
        float l=std::exp(get("dim",0,q)),w=std::exp(get("dim",1,q)),h=std::exp(get("dim",2,q));
        float z=get("height",0,q)-h*.5f;
        Require(std::isfinite(x)&&std::isfinite(y)&&std::isfinite(z)&&std::isfinite(l)&&std::isfinite(w)&&std::isfinite(h),"Nonfinite box",ErrorCode::InferenceFailed);
        if(x<s.post_range[0] || x>s.post_range[3] || y<s.post_range[1] || y>s.post_range[4] || z<s.post_range[2] || z>s.post_range[5]) continue;
        const Eigen::Vector4f center=t*Eigen::Vector4f(x,y,z+h*.5f,1);
        d.box.center={center[0],center[1],center[2]};d.box.length=l;d.box.width=w;d.box.height=h;
        float yaw=std::atan2(get("rot",0,q),get("rot",1,q))+yaw_offset;
        d.box.yaw=std::remainder(yaw,2.f*float(M_PI));if(d.box.yaw>=float(M_PI))d.box.yaw-=2.f*float(M_PI);
        Require(std::isfinite(d.score)&&std::isfinite(d.box.yaw),"Nonfinite prediction",ErrorCode::InferenceFailed);
        // Keep query order; the optional threshold only filters final decoded detections.
        if(cfg.score_threshold==0.0f || d.score>=cfg.score_threshold) {
            const auto& box=d.box;
            Require(std::isfinite(box.center.x) && std::isfinite(box.center.y) && std::isfinite(box.center.z) &&
                    box.length>0 && box.width>0 && box.height>0 &&
                    box.yaw>=-float(M_PI) && box.yaw<float(M_PI) && d.class_id>=0 && d.class_id<s.classes &&
                    d.score>=0 && d.score<=1,"Invalid public detection",ErrorCode::InferenceFailed);
            out.objects.push_back(d); // velocity deliberately absent
        }
    }return out;
}
void SaveNpy(const std::filesystem::path& path,const void* data,const std::vector<std::int64_t>& shape,const std::string& dtype) {
    std::string h="{'descr': '"+dtype+"', 'fortran_order': False, 'shape': (";std::size_t n=1;
    for(auto s:shape){Require(s>=0,"Invalid diagnostic shape");h+=std::to_string(s)+", ";n*=s;}h+="), }";
    h+=std::string((64-(10+h.size()+1)%64)%64,' ');h+='\n';
    std::ofstream f(path,std::ios::binary);Require(bool(f),"Cannot create diagnostic file",ErrorCode::InferenceFailed);
    const unsigned char magic[]={0x93,'N','U','M','P','Y',1,0};f.write(reinterpret_cast<const char*>(magic),8);
    unsigned char len[]={static_cast<unsigned char>(h.size()%256),static_cast<unsigned char>(h.size()/256)};f.write(reinterpret_cast<char*>(len),2);f<<h;
    const auto bytes=n*std::stoul(dtype.substr(2));f.write(static_cast<const char*>(data),bytes);
    Require(bool(f),"Diagnostic write failed",ErrorCode::InferenceFailed);
}
} // namespace perception::bevfusion_det
