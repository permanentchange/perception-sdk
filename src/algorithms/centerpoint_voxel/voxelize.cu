/*
 * SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: MIT
 *
 * Adapted from lidar-inference-tool 9e7d2f7 / third_party/voxelize.
 * Reuses hash/scatter/mean voxelization. Removes the Pillar API and abort macros;
 * adds bounded probes, finite-value checks, checked capacity and RAII storage.
 * Full permission and warranty notice: third_party/licenses/NVIDIA-voxelize.LICENSE.
 */
#include "gpu.hpp"
#include "gpu_profiling.hpp"
#include <cuda_fp16.h>
#include <cstdint>

namespace perception::centerpoint {
namespace {
__device__ std::uint64_t hash_key(std::uint64_t k) {
    k^=k>>16; k*=0x85ebca6b; k^=k>>13; k*=0xc2b2ae35; k^=k>>16; return k;
}
__device__ bool position(const float* row,const VoxelParameters& p,int& x,int& y,int& z) {
    for(int f=0;f<p.features;++f) if(!isfinite(row[f]) || fabsf(row[f])>65504.0f) return false;
    int coord[3];
    for(int a=0;a<3;++a) {
        if(row[a]<p.minimum[a] || row[a]>=p.maximum[a]) return false;
        coord[a]=int(floorf((row[a]-p.minimum[a])/p.voxel[a]));
        if(coord[a]<0 || coord[a]>=p.grid[a]) return false;
    }
    x=coord[0]; y=coord[1]; z=coord[2]; return true;
}
__global__ void build_table(const float* points,int count,VoxelParameters p,std::uint32_t* table,
                             std::uint32_t slots,std::uint32_t* num_voxels) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=count) return;
    int x,y,z; if(!position(points+std::size_t(i)*p.features,p,x,y,z)) return;
    const std::uint32_t key=(std::uint32_t(z)*p.grid[1]+y)*p.grid[0]+x;
    std::uint32_t slot=hash_key(key)%slots;
    for(std::uint32_t probe=0;probe<slots;++probe) {
        const auto old=atomicCAS(table+slot,UINT32_MAX,key);
        if(old==UINT32_MAX) {table[slots+slot]=atomicAdd(num_voxels,1u); return;}
        if(old==key) return;
        slot=(slot+1)%slots;
    }
    // slots = 2 * point count: saturation is impossible for validated inputs.
}
__global__ void scatter(const float* points,int count,VoxelParameters p,const std::uint32_t* table,
                        std::uint32_t slots,std::uint32_t* counts,float* voxels,int4* indices) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=count) return;
    const float* row=points+std::size_t(i)*p.features;
    int x,y,z; if(!position(row,p,x,y,z)) return;
    const std::uint32_t key=(std::uint32_t(z)*p.grid[1]+y)*p.grid[0]+x;
    std::uint32_t slot=hash_key(key)%slots,id=UINT32_MAX;
    for(std::uint32_t probe=0;probe<slots;++probe) {
        if(table[slot]==key) {id=table[slots+slot]; break;}
        if(table[slot]==UINT32_MAX) return;
        slot=(slot+1)%slots;
    }
    if(id>=std::uint32_t(p.max_voxels)) return;
    const auto n=atomicAdd(counts+id,1u);
    if(n>=std::uint32_t(p.max_points_per_voxel)) return;
    for(int f=0;f<p.features;++f)
        voxels[(std::size_t(id)*p.max_points_per_voxel+n)*p.features+f]=row[f];
    if(n==0) indices[id]=make_int4(0,z,y,x);
}
__global__ void mean_features(const float* voxels,const std::uint32_t* counts,int count,VoxelParameters p,half* out) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x; if(id>=count) return;
    const auto n=min(counts[id],std::uint32_t(p.max_points_per_voxel));
    for(int f=0;f<p.features;++f) {
        float sum=0;
        for(std::uint32_t j=0;j<n;++j) sum+=voxels[(std::size_t(id)*p.max_points_per_voxel+j)*p.features+f];
        out[std::size_t(id)*p.features+f]=__float2half(n?sum/n:0);
    }
}
template<class T> __device__ float load_scalar(const unsigned char* data) {
    T value{}; auto* bytes=reinterpret_cast<unsigned char*>(&value);
    for(std::size_t b=0;b<sizeof(T);++b) bytes[b]=data[b];
    return static_cast<float>(value);
}
__device__ float load_value(const unsigned char* p,ScalarType t) {
    switch(t) {
    case ScalarType::Int8:return load_scalar<std::int8_t>(p);
    case ScalarType::UInt8:return load_scalar<std::uint8_t>(p);
    case ScalarType::Int16:return load_scalar<std::int16_t>(p);
    case ScalarType::UInt16:return load_scalar<std::uint16_t>(p);
    case ScalarType::Int32:return load_scalar<std::int32_t>(p);
    case ScalarType::UInt32:return load_scalar<std::uint32_t>(p);
    case ScalarType::Int64:return load_scalar<std::int64_t>(p);
    case ScalarType::UInt64:return load_scalar<std::uint64_t>(p);
    case ScalarType::Float32:return load_scalar<float>(p);
    case ScalarType::Float64:return load_scalar<double>(p);
    }
    return nanf("");
}
__global__ void pack(const unsigned char* src,std::size_t stride,int count,const FieldBinding* map,int fields,
                     float* dst,float tx,float ty,float tz,float c,float s) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=count) return;
    float* row=dst+std::size_t(i)*fields;
    for(int f=0;f<fields;++f) row[f]=map[f].constant?map[f].fill:load_value(src+std::size_t(i)*stride+map[f].offset,map[f].type);
    const float x=row[0]-tx,y=row[1]-ty;
    row[0]=c*x+s*y; row[1]=-s*x+c*y; row[2]-=tz;
}
} // namespace
Voxelizer::Voxelizer(const Model& m):capacity_(m.max_points) {
    const auto grid=GridSize(m);
    for(int a=0;a<3;++a) {p_.minimum[a]=m.range[a];p_.maximum[a]=m.range[a+3];p_.voxel[a]=m.voxel[a];p_.grid[a]=grid[a];}
    p_.features=static_cast<int>(m.features.size());p_.max_voxels=m.max_voxels;p_.max_points_per_voxel=m.max_points_per_voxel;
    table_.Reserve(std::size_t(m.max_points)*4*sizeof(std::uint32_t)); count_.Reserve(sizeof(std::uint32_t));
    points_per_voxel_.Reserve(std::size_t(m.max_voxels)*sizeof(std::uint32_t));
    voxels_.Reserve(std::size_t(m.max_voxels)*m.max_points_per_voxel*m.features.size()*sizeof(float));
    features_.Reserve(std::size_t(m.max_voxels)*m.features.size()*sizeof(half));
    indices_.Reserve(std::size_t(m.max_voxels)*sizeof(int4)); host_count_.Reserve(sizeof(std::uint32_t));
}
Status Voxelizer::Run(const float* points,int count,cudaStream_t stream,SparseInput& out,profiling::GpuProfiler* profile) {
    if(count<0 || count>capacity_ || (count && !points)) return {ErrorCode::InvalidArgument,"voxel input invalid"};
    if(count==0) {out={};return {};}
    const int build=profile?profile->Start("voxel_build_count_d2h",stream):-1;
    const auto slots=std::uint32_t(count)*2;
    CP_CUDA(cudaMemsetAsync(table_.data(),0xff,std::size_t(slots)*2*sizeof(std::uint32_t),stream));
    CP_CUDA(cudaMemsetAsync(count_.data(),0,sizeof(std::uint32_t),stream));
    build_table<<<(count+255)/256,256,0,stream>>>(points,count,p_,table_.as<std::uint32_t>(),slots,count_.as<std::uint32_t>());
    CP_CUDA(cudaGetLastError());
    CP_CUDA(cudaMemcpyAsync(host_count_.data(),count_.data(),sizeof(std::uint32_t),cudaMemcpyDeviceToHost,stream));
    if(profile) profile->Stop(build,stream);
    CP_CUDA(cudaStreamSynchronize(stream));
    const auto n=*host_count_.as<std::uint32_t>();
    if(n>std::uint32_t(p_.max_voxels)) return {ErrorCode::InvalidArgument,"voxel capacity exceeded; input not silently truncated"};
    if(!n) {out={}; return {};}
    const int vfe=profile?profile->Start("voxel_scatter_vfe",stream):-1;
    CP_CUDA(cudaMemsetAsync(points_per_voxel_.data(),0,std::size_t(n)*sizeof(std::uint32_t),stream));
    scatter<<<(count+255)/256,256,0,stream>>>(points,count,p_,table_.as<std::uint32_t>(),slots,
        points_per_voxel_.as<std::uint32_t>(),voxels_.as<float>(),indices_.as<int4>());
    CP_CUDA(cudaGetLastError());
    mean_features<<<(n+255)/256,256,0,stream>>>(voxels_.as<float>(),points_per_voxel_.as<std::uint32_t>(),n,p_,features_.as<half>());
    CP_CUDA(cudaGetLastError());
    if(profile) profile->Stop(vfe,stream);
    out={features_.data(),indices_.data(),static_cast<int>(n)};return {};
}
void PackDevice(const void* src,std::size_t stride,int count,const FieldBinding* bindings,int fields,float* dst,
                const std::array<float,4>& t,cudaStream_t stream) {
    if(!count) return;
    pack<<<(count+255)/256,256,0,stream>>>(static_cast<const unsigned char*>(src),stride,count,bindings,fields,dst,
        t[0],t[1],t[2],std::cos(t[3]),std::sin(t[3]));
    CP_CUDA(cudaGetLastError());
}
} // namespace perception::centerpoint
