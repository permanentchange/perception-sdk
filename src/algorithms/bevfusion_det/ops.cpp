#include "ops.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace perception::bevfusion_det {
Mat4 Transform(const RigidTransform& t) {
    const auto& r=t.rotation;
    Eigen::Quaterniond q(r.w,r.x,r.y,r.z);
    Require(q.coeffs().allFinite() && std::abs(q.norm()-1)<1e-5,"Invalid unit quaternion");
    Mat4 out=Mat4::Identity();out.block<3,3>(0,0)=q.toRotationMatrix().cast<float>();
    out(0,3)=t.translation.x;out(1,3)=t.translation.y;out(2,3)=t.translation.z;
    Require(out.allFinite(),"Nonfinite transform");return out;
}
Voxels Voxelize(const PointCloudView& cloud) {
    Require(cloud.buffer.memory_type!=MemoryType::CudaDevice && cloud.buffer.device_id==-1,"BEVFusionDet requires host points");
    Require(cloud.point_count>0 && cloud.point_count<=10000000,"Point count must be in [1,10000000]");
    Require(cloud.point_stride>=20 && cloud.point_stride<=4096,"Invalid point stride");
    Require(cloud.buffer.data && cloud.buffer.size_bytes>=cloud.point_count*cloud.point_stride,"Point buffer is too short");
    const std::array<std::string,5> names={"x","y","z","intensity","has_intensity"};
    std::array<std::size_t,5> offsets{};std::set<std::string> seen;
    for(const auto& f:cloud.fields) Require(seen.insert(f.name).second,"Duplicate point field");
    for(int c=0;c<5;++c) {
        const auto it=std::find_if(cloud.fields.begin(),cloud.fields.end(),[&](const auto& f){return f.name==names[c];});
        Require(it!=cloud.fields.end() && it->scalar_type==ScalarType::Float32 && it->offset_bytes<=cloud.point_stride-4,"Missing/invalid Float32 point field: "+names[c]);
        offsets[c]=it->offset_bytes;
    }
    Voxels out;std::unordered_map<int,int> ids;
    std::vector<std::array<float,20>> sums;
    const auto* data=static_cast<const unsigned char*>(cloud.buffer.data);
    for(std::size_t p=0;p<cloud.point_count;++p) {
        std::array<float,5> v{};
        for(int c=0;c<5;++c) {std::memcpy(&v[c],data+p*cloud.point_stride+offsets[c],4);Require(std::isfinite(v[c]),"Nonfinite point");}
        Require(v[4]==0 || v[4]==1,"has_intensity must be 0 or 1");
        if(!(v[0]>-8 && v[0]<16 && v[1]>-8 && v[1]<8 && v[2]>-1 && v[2]<3)) continue;
        out.points.insert(out.points.end(),v.begin(),v.end());
        const int x=std::floor((v[0]+8)/.05f),y=std::floor((v[1]+8)/.05f),z=std::floor((v[2]+1)/.1f);
        if(x<0 || x>=480 || y<0 || y>=320 || z<0 || z>=40) continue;
        const int key=(z*320+y)*480+x;auto it=ids.find(key);int index;
        if(it==ids.end()) {
            if(ids.size()>=160000) continue;
            index=static_cast<int>(ids.size());ids.emplace(key,index);
            out.coors.insert(out.coors.end(),{0,z,y,x});out.counts.push_back(0);sums.push_back({});
        } else index=it->second;
        if(out.counts[index]>=10) continue;
        // Match the four FP32 accumulators of the original ATen reduction
        // over the ten padded rows; combine accumulator 0,1,2,3 in that order.
        const int lane=out.counts[index]%4;++out.counts[index];
        for(int c=0;c<5;++c) sums[index][lane*5+c]+=v[c];
    }
    Require(!sums.empty(),"No accepted voxel; empty-cloud fusion is unsupported");
    for(std::size_t i=0;i<sums.size();++i) for(int c=0;c<5;++c) out.means.push_back(((sums[i][c]+sums[i][5+c])+sums[i][10+c])+sums[i][15+c]);
    for(std::size_t i=0;i<out.means.size();++i)out.means[i]/=out.counts[i/5];
    return out;
}
void CheckSparseCapacity(const Voxels& vox) {
    // The frozen ONNX allocates a 200000 active-point bound at each node.
    // Preflight regular-convolution occupancy rather than letting a vendor
    // capacity assertion terminate the hosting process. Submanifold nodes
    // and residual additions preserve their input coordinate set.
    std::vector<std::array<int,3>> active;
    for(std::size_t i=0;i<vox.coors.size();i+=4)active.push_back({vox.coors[i+1],vox.coors[i+2],vox.coors[i+3]});
    const int shapes[4][3]={{21,160,240},{11,80,120},{5,40,60},{2,40,60}};
    for(int layer=0;layer<4;++layer) {
        const std::array<int,3> kernel=layer==3?std::array<int,3>{3,1,1}:std::array<int,3>{3,3,3};
        const std::array<int,3> stride=layer==3?std::array<int,3>{2,1,1}:std::array<int,3>{2,2,2};
        const std::array<int,3> pad=layer==3?std::array<int,3>{0,0,0}:layer==2?std::array<int,3>{0,1,1}:std::array<int,3>{1,1,1};
        std::unordered_set<int> unique;std::vector<std::array<int,3>> next;
        for(auto p:active)for(int z=0;z<kernel[0];++z)for(int y=0;y<kernel[1];++y)for(int x=0;x<kernel[2];++x) {
            std::array<int,3> o{p[0]+pad[0]-z,p[1]+pad[1]-y,p[2]+pad[2]-x};bool valid=true;
            for(int a=0;a<3;++a){if(o[a]%stride[a])valid=false;o[a]/=stride[a];if(o[a]<0||o[a]>=shapes[layer][a])valid=false;}
            if(!valid)continue;
            int key=(o[0]*shapes[layer][1]+o[1])*shapes[layer][2]+o[2];
            if(unique.insert(key).second){Require(unique.size()<=200000,"Frozen sparse network active-point bound exceeded",ErrorCode::InferenceFailed);next.push_back(o);}
        }active=std::move(next);
    }
}
namespace {
double Cubic(double x) {
    x=std::abs(x);
    if(x<1) return ((1.5*x-2.5)*x)*x+1;
    if(x<2) return (((-.5*x+2.5)*x-4)*x)+2;
    return 0;
}
struct Coeff {int start;std::vector<int> weights;};
std::vector<Coeff> Coefficients(int in,int out) {
    const double scale=double(in)/out,filter=std::max(1.,scale),support=2*filter;
    std::vector<Coeff> result;
    for(int i=0;i<out;++i) {
        double center=(i+.5)*scale;
        int start=std::max(0,int(center-support+.5)),end=std::min(in,int(center+support+.5));
        std::vector<double> w;double sum=0;
        for(int k=start;k<end;++k) {double a=Cubic((k-center+.5)/filter);w.push_back(a);sum+=a;}
        Coeff c;c.start=start;
        for(double a:w) {a=a/sum*(1<<22);c.weights.push_back(int(a+(a<0?-.5:.5)));}
        result.push_back(std::move(c));
    }return result;
}
int RoundEven(double value) {const double f=std::floor(value),r=value-f;return int(f+(r>.5 || (r==.5 && int(f)%2)));}
}
std::vector<float> Preprocess(const ImageView& im,Mat4& aug) {
    Require(im.pixel_format==PixelFormat::RGB8 && im.planes.size()==1,"Expected single plane RGB8");
    const auto& p=im.planes[0];
    Require(im.width>0 && im.height>0 && im.width<=16384 && im.height<=16384,"Invalid image dimensions");
    Require(p.buffer.data && p.buffer.memory_type!=MemoryType::CudaDevice && p.buffer.device_id==-1,"Expected host RGB8 image");
    Require(p.row_stride_bytes>=im.width*3 && p.row_stride_bytes<=SIZE_MAX/im.height && p.buffer.size_bytes>=p.row_stride_bytes*im.height,"Image buffer too short");
    int cw,ch,left,top;double aspect=double(im.width)/im.height;
    if(std::abs(aspect-16./9)<.001) {cw=RoundEven(im.width*.9);ch=RoundEven(cw*224./384);left=(int(im.width)-cw)/2;top=(int(im.height)-ch)/2;}
    else {Require(std::abs(aspect-5./4)<.001,"Unsupported image aspect ratio");cw=im.width;ch=RoundEven(cw*224./384);left=top=0;}
    Require(cw>0 && ch>0 && left>=0 && top>=0 && left+cw<=int(im.width) && top+ch<=int(im.height),"Invalid crop");
    const auto cx=Coefficients(cw,384),cy=Coefficients(ch,224);
    std::vector<unsigned char> tmp(ch*384*3),rgb(224*384*3);
    const auto* src=static_cast<const unsigned char*>(p.buffer.data);
    for(int y=0;y<ch;++y) for(int x=0;x<384;++x) for(int c=0;c<3;++c) {
        int sum=1<<21;const auto& a=cx[x];
        for(std::size_t k=0;k<a.weights.size();++k) sum+=src[(y+top)*p.row_stride_bytes+(a.start+k+left)*3+c]*a.weights[k];
        tmp[(y*384+x)*3+c]=std::clamp(sum>>22,0,255);
    }
    for(int y=0;y<224;++y) for(int x=0;x<384;++x) for(int c=0;c<3;++c) {
        int sum=1<<21;const auto& a=cy[y];
        for(std::size_t k=0;k<a.weights.size();++k) sum+=tmp[((a.start+k)*384+x)*3+c]*a.weights[k];
        rgb[(y*384+x)*3+c]=std::clamp(sum>>22,0,255);
    }
    std::vector<float> out(3*224*384);const float mean[]={123.675f,116.28f,103.53f},stdv[]={58.395f,57.12f,57.375f};
    for(int c=0;c<3;++c) for(int i=0;i<224*384;++i) out[c*224*384+i]=(float(rgb[i*3+c])-mean[c])/stdv[c];
    aug=Mat4::Identity();aug(0,0)=384.f/cw;aug(1,1)=224.f/ch;aug(0,3)=-left*aug(0,0);aug(1,3)=-top*aug(1,1);
    return out;
}
std::vector<float> Geometry(const std::array<Camera,5>& cams) {
    std::vector<float> out(5*58*28*48*3,0);
    for(int n=0;n<5;++n) {
        if(!cams[n].valid) continue;
        const auto& c=cams[n];Eigen::Matrix3f inv=Eigen::Matrix3f::Zero(),ki=Eigen::Matrix3f::Zero();
        for(int a=0;a<3;++a)inv(a,a)=1.f/c.aug(a,a);
        ki(0,0)=1.f/c.K(0,0);ki(1,1)=1.f/c.K(1,1);ki(2,2)=1;
        ki(0,2)=-c.K(0,2)/c.K(0,0);ki(1,2)=-c.K(1,2)/c.K(1,1);
        Eigen::Matrix3f combine=Eigen::Matrix3f::Zero();
        for(int i=0;i<3;++i)for(int j=0;j<3;++j)for(int k=0;k<3;++k)combine(i,j)+=c.cam2lidar(i,k)*ki(k,j);
        for(int d=0;d<58;++d) for(int y=0;y<28;++y) for(int x=0;x<48;++x) {
            // Preserve the frozen reference's CPU AVX2 linspace rounding.
            // Eight-lane blocks use a rounded block base and rounded lane offset;
            // the scalar tail uses the nearer endpoint. Verified against the
            // installed training ATen and both saved geometry references.
            float px=(383.f/47)*(x/8*8)+(383.f/47)*(x%8);
            float py=y<24?(223.f/27)*(y/8*8)+(223.f/27)*(y%8):223.f-(223.f/27)*(27-y);
            Eigen::Vector3f p(px,py,1.f+.5f*d);p=inv*(p-c.aug.block<3,1>(0,3));
            p.x()*=p.z();p.y()*=p.z();Eigen::Vector3f transformed=Eigen::Vector3f::Zero();
            for(int i=0;i<3;++i){for(int j=0;j<3;++j)transformed[i]+=combine(i,j)*p[j];transformed[i]+=c.cam2lidar(i,3);}p=transformed;
            std::size_t i=(((n*58+d)*28+y)*48+x)*3;
            for(int a=0;a<3;++a) out[i+a]=p[a];
        }
    }return out;
}
std::vector<std::int64_t> Queries(const std::vector<float>& scores) {
    Require(scores.size()==21600,"Invalid local score shape");
    for(float v:scores) Require(std::isfinite(v),"Nonfinite local score");
    std::vector<std::int64_t> ids(21600);std::iota(ids.begin(),ids.end(),0);
    std::stable_sort(ids.begin(),ids.end(),[&](auto a,auto b){return scores[a]>scores[b];});ids.resize(200);return ids;
}
PoolPlan MakePoolPlan(const std::vector<float>& geometry,const std::vector<float>& mask) {
    Require(geometry.size()==5*58*28*48*3 && mask.size()==5,"Invalid pool geometry");
    std::vector<std::pair<int,int>> kept;
    for(int p=0;p<5*58*28*48;++p) {
        if(mask[p/(58*28*48)]==0)continue;
        const float a=(geometry[p*3]+8)/.2f,b=(geometry[p*3+1]+8)/.2f,c=(geometry[p*3+2]+1)/4.f;
        Require(std::isfinite(a)&&std::isfinite(b)&&std::isfinite(c),"Nonfinite geometry",ErrorCode::InferenceFailed);
        // Test continuous bounds only to prevent C++ out-of-range integer UB;
        // truncation still admits the interval (-1,0) exactly like torch.long.
        if(a<=-1||a>=120||b<=-1||b>=80||c<=-1||c>=1)continue;
        int x=int(a),y=int(b),z=int(c);if(x>=0&&x<120&&y>=0&&y<80&&z==0)kept.emplace_back(y*120+x,p);
    }
    std::stable_sort(kept.begin(),kept.end(),[](auto a,auto b){return a.first<b.first;});PoolPlan plan;
    for(std::size_t i=0;i<kept.size();++i){if(i==0||kept[i].first!=kept[i-1].first){plan.starts.push_back(i);plan.ranks.push_back(kept[i].first);}plan.order.push_back(kept[i].second);}plan.starts.push_back(kept.size());return plan;
}
DetectionResult Decode(const std::map<std::string,std::vector<float>>& p,const BEVFusionDetConfig& cfg,const FrameHeader& header) {
    auto get=[&](const std::string& n,int c,int q){return p.at(n).at(c*200+q);};
    const Mat4 t=Transform(cfg.T_ego_from_lidar);float yaw_offset=std::atan2(t(1,0),t(0,0));
    DetectionResult out;out.header=header;out.header.frame_id=cfg.ego_frame_id;
    for(int q=0;q<200;++q) {
        float x=get("center",0,q)*.4f-8,y=get("center",1,q)*.4f-8;
        float l=std::exp(get("dim",0,q)),w=std::exp(get("dim",1,q)),h=std::exp(get("dim",2,q));
        float z=get("height",0,q)-h*.5f;
        Require(std::isfinite(x)&&std::isfinite(y)&&std::isfinite(z)&&std::isfinite(l)&&std::isfinite(w)&&std::isfinite(h),"Nonfinite box",ErrorCode::InferenceFailed);
        if(x< -10 || x>18 || y< -10 || y>10 || z< -1 || z>3) continue;
        Detection d;d.class_id=0;d.score=get("score",0,q);
        for(int c=1;c<9;++c) if(get("score",c,q)>d.score){d.score=get("score",c,q);d.class_id=c;}
        const Eigen::Vector4f center=t*Eigen::Vector4f(x,y,z+h*.5f,1);
        d.box.center={center[0],center[1],center[2]};d.box.length=l;d.box.width=w;d.box.height=h;
        float yaw=std::atan2(get("rot",0,q),get("rot",1,q))+yaw_offset;
        d.box.yaw=std::remainder(yaw,2.f*float(M_PI));if(d.box.yaw>=float(M_PI))d.box.yaw-=2.f*float(M_PI);
        Require(std::isfinite(d.score)&&std::isfinite(d.box.yaw),"Nonfinite prediction",ErrorCode::InferenceFailed);
        // Keep query order; the optional threshold only filters final decoded detections.
        if(cfg.score_threshold==0.0f || d.score>=cfg.score_threshold)
            out.objects.push_back(d); // velocity deliberately absent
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
