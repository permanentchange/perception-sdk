#include "voxelize_kernels.hpp"
#include <cuda_fp16.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

namespace perception::bevfusion_det::pointops {
cudaError_t Scan(void* temp,std::size_t& bytes,const int* in,int* out,int n,cudaStream_t s) {
    return cub::DeviceScan::InclusiveSum(temp,bytes,in,out,n,s);
}
cudaError_t Sort(void* temp,std::size_t& bytes,const std::uint32_t* kin,std::uint32_t* kout,
                 const int* vin,int* vout,int n,cudaStream_t s) {
    // Stable: equal voxel keys retain original point order.
    return cub::DeviceRadixSort::SortPairs(temp,bytes,kin,kout,vin,vout,n,0,32,s);
}
namespace {
__global__ void classify(const float* points,int n,int* keep,std::uint32_t* keys,
                         int* ids,Metadata* meta) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    const float* p=points+std::size_t(i)*5;
    ids[i]=i;keep[i]=0;keys[i]=UINT32_MAX;
    bool finite=true;for(int c=0;c<5;++c)finite=finite&&isfinite(p[c]);
    if(!finite){atomicOr(&meta->errors,1u);return;}
    if(p[4]!=0.f && p[4]!=1.f){atomicOr(&meta->errors,2u);return;}
    if(!(p[0]>-8.f && p[0]<16.f && p[1]>-8.f && p[1]<8.f && p[2]>-1.f && p[2]<3.f))return;
    keep[i]=1; // Depth retains points even if rounding excludes a voxel index.
    const int x=__float2int_rd(__fdiv_rn(__fadd_rn(p[0],8.f),.05f));
    const int y=__float2int_rd(__fdiv_rn(__fadd_rn(p[1],8.f),.05f));
    const int z=__float2int_rd(__fdiv_rn(__fadd_rn(p[2],1.f),.1f));
    if(x>=0&&x<480&&y>=0&&y<320&&z>=0&&z<40)keys[i]=(z*320+y)*480+x;
}
__global__ void compact(const float* points,int n,const int* keep,const int* prefix,
                        float* out,Metadata* meta) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    if(i==n-1)meta->points=prefix[i];
    if(keep[i])for(int c=0;c<5;++c)out[std::size_t(prefix[i]-1)*5+c]=points[std::size_t(i)*5+c];
}
__global__ void mark_first(int n,const std::uint32_t* keys,const int* ids,int* flags,int* starts) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    if(keys[i]!=UINT32_MAX && (i==0 || keys[i]!=keys[i-1])) {
        // The stable sort's first point is the smallest original index.
        flags[ids[i]]=1;starts[ids[i]]=i;
    }
}
__global__ void make_voxels(const float* points,int n,const std::uint32_t* keys,const int* ids,
                            const int* flags,const int* prefix,const int* starts,
                            float* means,half* features,int* coors,int* counts,Metadata* meta) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    if(i==n-1)meta->voxels=min(prefix[i],kMaxVoxels);
    if(!flags[i])return;
    const int voxel=prefix[i]-1;
    if(voxel>=kMaxVoxels)return; // Same first-occurrence capacity truncation.
    const int start=starts[i];const std::uint32_t key=keys[start];
    float sums[4][5]{};int count=0;
    for(int j=start;j<n && count<10 && keys[j]==key;++j,++count) {
        const float* p=points+std::size_t(ids[j])*5;
        for(int c=0;c<5;++c)sums[count%4][c]=__fadd_rn(sums[count%4][c],p[c]);
    }
    counts[voxel]=count;
    coors[voxel*4]=0;coors[voxel*4+1]=key/(480*320);
    coors[voxel*4+2]=(key/480)%320;coors[voxel*4+3]=key%480;
    for(int c=0;c<5;++c) {
        const float sum=__fadd_rn(__fadd_rn(__fadd_rn(sums[0][c],sums[1][c]),sums[2][c]),sums[3][c]);
        const float mean=__fdiv_rn(sum,float(count));
        means[voxel*5+c]=mean;features[voxel*5+c]=__float2half_rn(mean);
    }
}
__global__ void check_capacity(int limit,const int* coors,unsigned* bits,Metadata* meta) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=limit || i>=meta->voxels || meta->voxels<=kSparseLimit/8)return;
    const int z=coors[i*4+1],y=coors[i*4+2],x=coors[i*4+3];
    for(int oz=z/2;oz<=z/2+(z&1);++oz)
        for(int oy=y/2;oy<=y/2+(y&1);++oy)
            for(int ox=x/2;ox<=x/2+(x&1);++ox) {
                if(oz>=21 || oy>=160 || ox>=240)continue;
                const int key=(oz*160+oy)*240+ox;const unsigned mask=1u<<(key%32);
                if(!(atomicOr(bits+key/32,mask)&mask)) {
                    if(atomicAdd(&meta->active,1)>=kSparseLimit)atomicOr(&meta->errors,4u);
                }
            }
    // Later output grids are <=105600 cells; they cannot exceed 200000.
}
} // namespace
void Classify(const float* p,int n,int* k,std::uint32_t* keys,int* ids,Metadata* m,cudaStream_t s) {
    classify<<<(n+255)/256,256,0,s>>>(p,n,k,keys,ids,m);
}
void Compact(const float* p,int n,const int* k,const int* prefix,float* out,Metadata* m,cudaStream_t s) {
    compact<<<(n+255)/256,256,0,s>>>(p,n,k,prefix,out,m);
}
void MarkFirst(int n,const std::uint32_t* k,const int* ids,int* flags,int* starts,cudaStream_t s) {
    mark_first<<<(n+255)/256,256,0,s>>>(n,k,ids,flags,starts);
}
void MakeVoxels(const float* p,int n,const std::uint32_t* k,const int* ids,const int* flags,
                const int* prefix,const int* starts,float* means,void* features,int* coors,int* counts,
                Metadata* m,cudaStream_t s) {
    make_voxels<<<(n+255)/256,256,0,s>>>(p,n,k,ids,flags,prefix,starts,means,
                                     static_cast<half*>(features),coors,counts,m);
}
void CheckCapacity(int n,const int* coors,unsigned* bits,Metadata* m,cudaStream_t s) {
    check_capacity<<<(n+255)/256,256,0,s>>>(n,coors,bits,m);
}
} // namespace perception::bevfusion_det::pointops
