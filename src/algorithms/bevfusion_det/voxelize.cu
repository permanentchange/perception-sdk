#include "voxelize_kernels.hpp"
#include "ops/cuda/stable_compact.cuh"
#include <cuda_fp16.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>

namespace perception::bevfusion_det::pointops {
cudaError_t Sort(void* temp,std::size_t& bytes,const std::uint32_t* kin,std::uint32_t* kout,
                 const int* vin,int* vout,int n,cudaStream_t s) {
    // Stable: equal voxel keys retain original point order.
    return cub::DeviceRadixSort::SortPairs(temp,bytes,kin,kout,vin,vout,n,0,32,s);
}
namespace {
__global__ void classify(const float* points,int n,Parameters s,int* keep,std::uint32_t* keys,
                         int* ids,Metadata* meta) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    const float* p=points+std::size_t(i)*5;
    ids[i]=i;keep[i]=0;keys[i]=UINT32_MAX;
    bool finite=true;for(int c=0;c<5;++c)finite=finite&&isfinite(p[c]);
    if(!finite){atomicOr(&meta->errors,1u);return;}
    if(p[4]!=0.f && p[4]!=1.f){atomicOr(&meta->errors,2u);return;}
    if(!(p[0]>s.range[0] && p[0]<s.range[3] && p[1]>s.range[1] && p[1]<s.range[4] && p[2]>s.range[2] && p[2]<s.range[5]))return;
    keep[i]=1; // Depth retains points even if rounding excludes a voxel index.
    const int x=__float2int_rd(__fdiv_rn(__fsub_rn(p[0],s.range[0]),s.voxel[0]));
    const int y=__float2int_rd(__fdiv_rn(__fsub_rn(p[1],s.range[1]),s.voxel[1]));
    const int z=__float2int_rd(__fdiv_rn(__fsub_rn(p[2],s.range[2]),s.voxel[2]));
    if(x>=0&&x<s.grid[0]&&y>=0&&y<s.grid[1]&&z>=0&&z<s.grid[2])keys[i]=(z*s.grid[1]+y)*s.grid[0]+x;
}
__global__ void compact(const float* points,int n,const int* keep,const int* prefix,
                        float* out,Metadata* meta) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    const int slot=gpu::ops::StableCompactSlot(i,n,keep,prefix,&meta->points);
    if(slot>=0)for(int c=0;c<5;++c)out[std::size_t(slot)*5+c]=points[std::size_t(i)*5+c];
}
__global__ void mark_first(int n,const std::uint32_t* keys,const int* ids,int* flags,int* starts) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    if(keys[i]!=UINT32_MAX && (i==0 || keys[i]!=keys[i-1])) {
        // The stable sort's first point is the smallest original index.
        flags[ids[i]]=1;starts[ids[i]]=i;
    }
}
__global__ void make_voxels(const float* points,int n,Parameters s,const std::uint32_t* keys,const int* ids,
                            const int* flags,const int* prefix,const int* starts,
                            float* means,half* features,int* coors,int* counts,Metadata* meta) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    if(i==n-1)meta->voxels=min(prefix[i],s.max_voxels);
    if(!flags[i])return;
    const int voxel=prefix[i]-1;
    if(voxel>=s.max_voxels)return; // Same first-occurrence capacity truncation.
    const int start=starts[i];const std::uint32_t key=keys[start];
    float sums[4][5]{};int count=0;
    for(int j=start;j<n && count<s.max_points && keys[j]==key;++j,++count) {
        const float* p=points+std::size_t(ids[j])*5;
        for(int c=0;c<5;++c)sums[count%4][c]=__fadd_rn(sums[count%4][c],p[c]);
    }
    counts[voxel]=count;
    coors[voxel*4]=0;coors[voxel*4+1]=key/(s.grid[0]*s.grid[1]);
    coors[voxel*4+2]=(key/s.grid[0])%s.grid[1];coors[voxel*4+3]=key%s.grid[0];
    for(int c=0;c<5;++c) {
        const float sum=__fadd_rn(__fadd_rn(__fadd_rn(sums[0][c],sums[1][c]),sums[2][c]),sums[3][c]);
        const float mean=__fdiv_rn(sum,float(count));
        means[voxel*5+c]=mean;features[voxel*5+c]=__float2half_rn(mean);
    }
}
// Exact distinct output occupancy; the axis spans were built from the same
// legal coordinate formula as the CPU reference. No feature or coordinate is
// modified. All checks run before the existing metadata D2H fence.
__global__ void capacity(const int* coors,CapacityParameters p,const SparseAxisSpan* spans,
                         unsigned* bitmap,Metadata* meta) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    // This early exit is uniform for the entire block.
    if(meta->errors || meta->voxels<=p.safe_inputs)return;
    if(!spans) {
        if(i==0)atomicCAS(&meta->capacity_failure,0,p.check_id);
        return;
    }
    unsigned added=0;
    if(i<meta->voxels) {
        const int* c=coors+std::size_t(i)*4;
        const auto zs=spans[p.offsets[0]+c[1]];
        const auto ys=spans[p.offsets[1]+c[2]];
        const auto xs=spans[p.offsets[2]+c[3]];
        const int plane=p.shape[1]*p.shape[2];
        for(int zi=0,z=zs.first;zi<zs.count;++zi,z-=p.steps[0])
            for(int yi=0,y=ys.first;yi<ys.count;++yi,y-=p.steps[1])
                for(int xi=0,x=xs.first;xi<xs.count;++xi,x-=p.steps[2]) {
                    const int key=z*plane+y*p.shape[2]+x;
                    const unsigned bit=1u<<(key%32);
                    if(!(atomicOr(bitmap+key/32,bit)&bit))++added;
                }
    }
    // One counter atomic per block, rather than one per distinct output.
    using Reduce=cub::BlockReduce<unsigned,256>;
    __shared__ typename Reduce::TempStorage storage;
    const unsigned total=Reduce(storage).Sum(added);
    if(threadIdx.x==0 && total) {
        const unsigned before=atomicAdd(&meta->capacity_count,total);
        if(before<=static_cast<unsigned>(p.bound) && before+total>static_cast<unsigned>(p.bound))
            atomicCAS(&meta->capacity_failure,0,p.check_id);
    }
}
} // namespace
void CheckCapacity(const int* coors,int n,CapacityParameters p,const SparseAxisSpan* spans,
                   unsigned* bitmap,Metadata* m,cudaStream_t s) {
    capacity<<<spans?(n+255)/256:1,256,0,s>>>(coors,p,spans,bitmap,m);
}
void Classify(const float* p,int n,Parameters params,int* k,std::uint32_t* keys,int* ids,Metadata* m,cudaStream_t s) {
    classify<<<(n+255)/256,256,0,s>>>(p,n,params,k,keys,ids,m);
}
void Compact(const float* p,int n,const int* k,const int* prefix,float* out,Metadata* m,cudaStream_t s) {
    compact<<<(n+255)/256,256,0,s>>>(p,n,k,prefix,out,m);
}
void MarkFirst(int n,const std::uint32_t* k,const int* ids,int* flags,int* starts,cudaStream_t s) {
    mark_first<<<(n+255)/256,256,0,s>>>(n,k,ids,flags,starts);
}
void MakeVoxels(const float* p,int n,Parameters params,const std::uint32_t* k,const int* ids,const int* flags,
                const int* prefix,const int* starts,float* means,void* features,int* coors,int* counts,
                Metadata* m,cudaStream_t s) {
    make_voxels<<<(n+255)/256,256,0,s>>>(p,n,params,k,ids,flags,prefix,starts,means,
                                     static_cast<half*>(features),coors,counts,m);
}
} // namespace perception::bevfusion_det::pointops
