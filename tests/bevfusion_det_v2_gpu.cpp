#include "bevfusion_det_fixture.hpp"
#include "algorithms/bevfusion_det/image_preprocess.hpp"
#include "algorithms/bevfusion_det/voxelize.hpp"
#include "algorithms/bevfusion_det/sparse_depth.hpp"
#include "algorithms/bevfusion_det/kernels.hpp"
#include "common/cuda.hpp"
#include <iostream>
#include <cstring>
#define CHECK(x) do{if(!(x))throw std::runtime_error(#x);}while(false)
using namespace perception;
using namespace perception::bevfusion_det;
int main(){
    int count=0;auto status=cudaGetDeviceCount(&count);if(status==cudaErrorNoDevice||status==cudaErrorInsufficientDriver||(status==cudaSuccess&&!count))return 77;
    cudaStream_t stream=nullptr;
    try{
        PERCEPTION_CUDA(status);gpu::DeviceScope device(0);PERCEPTION_CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        // Each resource scope completes before stream destruction, including errors.
        auto run=[&]{
            auto s=SmallSpec();StaticCameraPlan plan;plan.spec=s;plan.cameras.resize(2);plan.preprocess.resize(2);plan.sampling.resize(2);plan.mask={1,0};plan.cameras[0].valid=true;
            plan.preprocess[0]=MakePreprocessPlan(160,90,s);plan.cameras[0].aug=plan.preprocess[0].augmentation;plan.sampling[0]=BuildFusedSamplingPlan(plan.preprocess[0],true);
            CudaImagePreprocessor prep(plan,stream);gpu::DeviceBytes output;output.Reserve(2*3*s.ImagePixels()*4+16);
            std::vector<unsigned char> rgb(160*90*3);for(std::size_t i=0;i<rgb.size();++i)rgb[i]=(i*17)%256;
            ImageView im;im.width=160;im.height=90;im.planes={{{rgb.data(),rgb.size(),MemoryType::Host,-1},160*3}};
            std::vector<const ImageView*> images{&im,nullptr};prep.Forward(images,output.as<float>(),2*3*s.ImagePixels(),stream);
            std::vector<float> actual(2*3*s.ImagePixels());PERCEPTION_CUDA(cudaMemcpyAsync(actual.data(),output.data(),actual.size()*4,cudaMemcpyDeviceToHost,stream));PERCEPTION_CUDA(cudaStreamSynchronize(stream));
            std::vector<float> expected(3*s.ImagePixels());FusedImageReference(im,plan.preprocess[0],plan.sampling[0],expected.data(),expected.size());CHECK(std::equal(expected.begin(),expected.end(),actual.begin()));for(std::size_t i=expected.size();i<actual.size();++i)CHECK(actual[i]==0);
            const float points[]={1.1f,-2.9f,-.9f,11,1,1.2f,-2.8f,-.8f,12,0,1.4f,-2.9f,-.9f,21,1};
            PointCloudView cloud;cloud.buffer={points,sizeof(points),MemoryType::Host,-1};cloud.point_count=3;cloud.point_stride=20;
            const char* names[]={"x","y","z","intensity","has_intensity"};for(int i=0;i<5;++i)cloud.fields.push_back({names[i],ScalarType::Float32,std::size_t(i)*4});
            CudaVoxelizer voxelizer(s);auto vox=voxelizer.Forward(cloud,stream);Voxels host;voxelizer.Download(vox,host,stream);const auto ref=Voxelize(cloud,s);CHECK(host.coors==ref.coors&&host.counts==ref.counts&&host.means==ref.means&&host.points==ref.points);
            // Small image and two slots exercise dynamic projection destination IDs.
            plan.cameras[0].aug=Mat4::Identity();plan.cameras[0].lidar2img=Mat4::Zero();plan.cameras[0].lidar2img(0,3)=3;plan.cameras[0].lidar2img(1,3)=2;plan.cameras[0].lidar2img(2,3)=1;
            CudaSparseDepth depth(plan,stream);depth.Forward(vox.points,vox.point_count,output.as<float>(),2*s.ImagePixels(),stream);
            actual.resize(2*s.ImagePixels());PERCEPTION_CUDA(cudaMemcpyAsync(actual.data(),output.data(),actual.size()*4,cudaMemcpyDeviceToHost,stream));PERCEPTION_CUDA(cudaStreamSynchronize(stream));
            for(std::size_t i=0;i<actual.size();++i)CHECK(actual[i]==(i==27?1.f:0.f));
            std::vector<int> pixels;std::vector<float> values;depth.DownloadCandidates(pixels,values,stream);CHECK(pixels==std::vector<int>({27,27,27}));
            // Pool channel and pixel strides differ from the historical model.
            gpu::DeviceBytes features,prob,order,starts,ranks;features.Reserve(2*3*6*4);prob.Reserve(2*3*6*4);order.Reserve(2*4);starts.Reserve(2*4);ranks.Reserve(4);output.Reserve(3*s.PoolPixels()*4);
            std::vector<float> f(36),d(36,.5f);for(int i=0;i<36;++i)f[i]=i;const int ids[]={0,7},st[]={0,2},rk[]={5};
            PERCEPTION_CUDA(cudaMemcpyAsync(features.data(),f.data(),f.size()*4,cudaMemcpyHostToDevice,stream));PERCEPTION_CUDA(cudaMemcpyAsync(prob.data(),d.data(),d.size()*4,cudaMemcpyHostToDevice,stream));
            PERCEPTION_CUDA(cudaMemcpyAsync(order.data(),ids,sizeof(ids),cudaMemcpyHostToDevice,stream));PERCEPTION_CUDA(cudaMemcpyAsync(starts.data(),st,sizeof(st),cudaMemcpyHostToDevice,stream));PERCEPTION_CUDA(cudaMemcpyAsync(ranks.data(),rk,sizeof(rk),cudaMemcpyHostToDevice,stream));PERCEPTION_CUDA(cudaMemsetAsync(output.data(),0,3*s.PoolPixels()*4,stream));
            Pool(features.as<float>(),prob.as<float>(),order.as<int>(),starts.as<int>(),ranks.as<int>(),1,output.as<float>(),3,6,3,s.PoolPixels(),stream);
            actual.resize(3*s.PoolPixels());PERCEPTION_CUDA(cudaMemcpyAsync(actual.data(),output.data(),actual.size()*4,cudaMemcpyDeviceToHost,stream));PERCEPTION_CUDA(cudaStreamSynchronize(stream));for(int c=0;c<3;++c)CHECK(actual[c*s.PoolPixels()+5]==float(c*6)+.5f);
        };
        run();PERCEPTION_CUDA(cudaStreamDestroy(stream));std::cout<<"PASS nondefault N/HW/C voxel/image/depth/pool CUDA parity\n";return 0;
    }catch(const std::exception& e){if(stream){(void)cudaStreamSynchronize(stream);(void)cudaStreamDestroy(stream);}std::cerr<<e.what()<<'\n';return 1;}
}
