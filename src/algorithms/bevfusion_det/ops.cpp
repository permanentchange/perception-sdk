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
const Voxels& Voxelize(const PointCloudView& cloud,VoxelWorkspace& work) {
    const auto offsets=ValidatePointInput(cloud);
    auto& out=work.voxels;auto& sums=work.sums;
    out.points.clear();out.means.clear();out.coors.clear();out.counts.clear();sums.clear();
    // At most 160000 occupied slots; load factor <= 1/2, no node allocation.
    // Lookup placement never determines voxel order: first input occurrence does.
    std::size_t slots=2;
    while(slots<2*std::min<std::size_t>(cloud.point_count,160000))slots*=2;
    if(work.keys.size()<slots)work.keys.resize(slots);
    if(work.ids.size()<work.keys.size())work.ids.resize(work.keys.size());
    std::fill(work.keys.begin(),work.keys.end(),-1);
    const auto mask=work.keys.size()-1;
    const auto* data=static_cast<const unsigned char*>(cloud.buffer.data);
    for(std::size_t p=0;p<cloud.point_count;++p) {
        std::array<float,5> v{};
        for(int c=0;c<5;++c) {std::memcpy(&v[c],data+p*cloud.point_stride+offsets[c],4);Require(std::isfinite(v[c]),"Nonfinite point");}
        Require(v[4]==0 || v[4]==1,"has_intensity must be 0 or 1");
        if(!(v[0]>-8 && v[0]<16 && v[1]>-8 && v[1]<8 && v[2]>-1 && v[2]<3)) continue;
        // Depth projection uses all range-filtered points, not only VFE samples.
        out.points.insert(out.points.end(),v.begin(),v.end());
        const int x=std::floor((v[0]+8)/.05f),y=std::floor((v[1]+8)/.05f),z=std::floor((v[2]+1)/.1f);
        if(x<0 || x>=480 || y<0 || y>=320 || z<0 || z>=40) continue;
        const int key=(z*320+y)*480+x;
        std::uint32_t hash=static_cast<std::uint32_t>(key);
        hash^=hash>>16;hash*=0x7feb352du;hash^=hash>>15;
        std::size_t slot=hash&mask;
        while(work.keys[slot]!=-1 && work.keys[slot]!=key)slot=(slot+1)&mask;
        int index;
        if(work.keys[slot]==-1) {
            if(out.counts.size()>=160000) continue;
            index=static_cast<int>(out.counts.size());work.keys[slot]=key;work.ids[slot]=index;
            out.coors.insert(out.coors.end(),{0,z,y,x});out.counts.push_back(0);sums.push_back({});
        } else index=work.ids[slot];
        if(out.counts[index]>=10) continue;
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
Voxels Voxelize(const PointCloudView& cloud) {
    VoxelWorkspace work;Voxelize(cloud,work);return std::move(work.voxels);
}
void CheckSparseCapacity(const Voxels& vox,SparseCapacityWorkspace& work) {
    // Fixed backend: 200000 active coordinates per sparse node. Submanifold
    // nodes preserve occupancy. Later regular-convolution grids have only
    // 105600, 12000 and 4800 cells, so only the first layer can exceed capacity.
    Require(vox.coors.size()%4==0,"Invalid sparse coordinates",ErrorCode::InternalError);
    constexpr std::size_t limit=200000;
    if(vox.coors.size()/4<=limit/8)return; // 3^3 kernel, stride 2: at most 2^3 outputs per input.
    constexpr std::size_t cells=21*160*240;
    work.occupied.resize((cells+63)/64);
    std::fill(work.occupied.begin(),work.occupied.end(),0);
    std::size_t count=0;
    for(std::size_t i=0;i<vox.coors.size();i+=4) {
        const int z=vox.coors[i+1],y=vox.coors[i+2],x=vox.coors[i+3];
        Require(z>=0&&z<40&&y>=0&&y<320&&x>=0&&x<480,"Invalid sparse coordinates",ErrorCode::InternalError);
        // Voxelize supplies nonnegative in-range coordinates. Padding=1,
        // kernel=3, stride=2: even inputs have one output, odd inputs two.
        const int z0=z/2,y0=y/2,x0=x/2;
        const int z1=std::min(20,z0+(z&1)),y1=std::min(159,y0+(y&1)),x1=std::min(239,x0+(x&1));
        for(int a=z0;a<=z1;++a)for(int b=y0;b<=y1;++b)for(int c=x0;c<=x1;++c) {
            const auto key=static_cast<std::size_t>((a*160+b)*240+c);
            auto& word=work.occupied[key/64];const auto bit=std::uint64_t{1}<<(key%64);
            if(!(word&bit)) {
                word|=bit;
                Require(++count<=limit,"Frozen sparse network active-point bound exceeded",ErrorCode::InferenceFailed);
            }
        }
    }
}
void CheckSparseCapacity(const Voxels& vox) {
    SparseCapacityWorkspace work;CheckSparseCapacity(vox,work);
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
PreprocessPlan MakePreprocessPlan(unsigned width,unsigned height) {
    Require(width>0 && height>0 && width<=16384 && height<=16384,"Invalid image dimensions");
    int cw,ch,left,top;double aspect=double(width)/height;
    if(std::abs(aspect-16./9)<.001) {cw=RoundEven(width*.9);ch=RoundEven(cw*224./384);left=(int(width)-cw)/2;top=(int(height)-ch)/2;}
    else {Require(std::abs(aspect-5./4)<.001,"Unsupported image aspect ratio");cw=width;ch=RoundEven(cw*224./384);left=top=0;}
    Require(cw>0 && ch>0 && left>=0 && top>=0 && left+cw<=int(width) && top+ch<=int(height),"Invalid crop");
    PreprocessPlan plan;plan.width=width;plan.height=height;
    plan.crop_width=cw;plan.crop_height=ch;plan.left=left;plan.top=top;
    plan.horizontal=Coefficients(cw,384);plan.vertical=Coefficients(ch,224);
    auto& aug=plan.augmentation;
    aug(0,0)=384.f/cw;aug(1,1)=224.f/ch;aug(0,3)=-left*aug(0,0);aug(1,3)=-top*aug(1,1);
    return plan;
}
void Preprocess(const ImageView& im,const PreprocessPlan& plan,ImageWorkspace& work,float* out,std::size_t size) {
    ValidateImageInput(im,plan.width,plan.height);
    const auto& p=im.planes[0];
    Require(out && size>=3*224*384,"Preprocess output buffer too short",ErrorCode::InternalError);
    const int ch=plan.crop_height,left=plan.left,top=plan.top;
    const auto& cx=plan.horizontal;const auto& cy=plan.vertical;
    auto& tmp=work.horizontal;auto& rgb=work.rgb;
    tmp.resize(ch*384*3);rgb.resize(224*384*3);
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
    const float mean[]={123.675f,116.28f,103.53f},stdv[]={58.395f,57.12f,57.375f};
    for(int c=0;c<3;++c) for(int i=0;i<224*384;++i) out[c*224*384+i]=(float(rgb[i*3+c])-mean[c])/stdv[c];
}
std::vector<float> Preprocess(const ImageView& im,Mat4& aug) {
    const auto plan=MakePreprocessPlan(im.width,im.height);ImageWorkspace work;
    std::vector<float> out(3*224*384);Preprocess(im,plan,work,out.data(),out.size());aug=plan.augmentation;return out;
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
void Queries(const std::vector<float>& scores,std::vector<std::int64_t>& ids) {
    Require(scores.size()==21600,"Invalid local score shape");
    for(float v:scores) Require(std::isfinite(v),"Nonfinite local score");
    ids.resize(21600);std::iota(ids.begin(),ids.end(),0);
    std::stable_sort(ids.begin(),ids.end(),[&](auto a,auto b){return scores[a]>scores[b];});ids.resize(200);
}
std::vector<std::int64_t> Queries(const std::vector<float>& scores) {
    std::vector<std::int64_t> ids;Queries(scores,ids);return ids;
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
        if(cfg.score_threshold==0.0f || d.score>=cfg.score_threshold) {
            const auto& box=d.box;
            Require(std::isfinite(box.center.x) && std::isfinite(box.center.y) && std::isfinite(box.center.z) &&
                    box.length>0 && box.width>0 && box.height>0 &&
                    box.yaw>=-float(M_PI) && box.yaw<float(M_PI) && d.class_id>=0 && d.class_id<9 &&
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
