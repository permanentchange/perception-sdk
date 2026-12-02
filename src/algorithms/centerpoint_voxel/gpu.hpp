#pragma once
namespace perception::profiling {class GpuProfiler;}
#include "core.hpp"
#include "decode_math.hpp"
#include <cuda_runtime_api.h>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace perception::centerpoint {
struct CudaFailure : std::runtime_error {
    ErrorCode code;
    CudaFailure(cudaError_t e,const char* op)
        : std::runtime_error(std::string(op)+": "+cudaGetErrorString(e)),
          code(e==cudaErrorMemoryAllocation?ErrorCode::OutOfMemory:
              (e==cudaErrorIllegalAddress || e==cudaErrorAssert || e==cudaErrorLaunchFailure ||
               e==cudaErrorLaunchTimeout || e==cudaErrorECCUncorrectable)?ErrorCode::DeviceLost:ErrorCode::CudaError) {}
};
inline void CudaCheck(cudaError_t e,const char* op) { if(e!=cudaSuccess) throw CudaFailure(e,op); }
#define CP_CUDA(expr) ::perception::centerpoint::CudaCheck((expr),#expr)
class DeviceScope {
public:
    explicit DeviceScope(int device) {
        CP_CUDA(cudaGetDevice(&previous_));
        if(previous_!=device) CP_CUDA(cudaSetDevice(device));
    }
    ~DeviceScope() { if(previous_>=0) (void)cudaSetDevice(previous_); }
    DeviceScope(const DeviceScope&)=delete;
    DeviceScope& operator=(const DeviceScope&)=delete;
private:
    int previous_{-1};
};
// Only used inside a DeviceScope. Destructors make a best effort after a fatal GPU error.
class DeviceBytes {
public:
    DeviceBytes()=default;
    ~DeviceBytes() { Release(); }
    DeviceBytes(const DeviceBytes&)=delete;
    DeviceBytes& operator=(const DeviceBytes&)=delete;
    DeviceBytes(DeviceBytes&& x) noexcept { swap(x); }
    DeviceBytes& operator=(DeviceBytes&& x) noexcept { if(this!=&x) {Release(); swap(x);} return *this; }
    void Reserve(std::size_t bytes) {
        if(bytes<=capacity_) return;
        void* next=nullptr; int device=-1;
        CP_CUDA(cudaGetDevice(&device)); CP_CUDA(cudaMalloc(&next,bytes));
        Release(); ptr_=next; capacity_=bytes; device_=device;
    }
    void* data() const noexcept { return ptr_; }
    template<class T> T* as() const noexcept { return static_cast<T*>(ptr_); }
    std::size_t capacity() const noexcept {return capacity_;}
private:
    void swap(DeviceBytes& x) noexcept {std::swap(ptr_,x.ptr_);std::swap(capacity_,x.capacity_);std::swap(device_,x.device_);}
    void Release() noexcept {
        if(!ptr_) return;
        int prev=-1;
        if(cudaGetDevice(&prev)==cudaSuccess && (prev==device_ || cudaSetDevice(device_)==cudaSuccess)) {
            (void)cudaFree(ptr_); if(prev!=device_) (void)cudaSetDevice(prev);
        }
        ptr_=nullptr; capacity_=0;
    }
    void* ptr_{nullptr}; std::size_t capacity_{0}; int device_{-1};
};
class PinnedBytes {
public:
    PinnedBytes()=default;
    ~PinnedBytes() {if(ptr_) (void)cudaFreeHost(ptr_);}
    PinnedBytes(const PinnedBytes&)=delete;
    PinnedBytes& operator=(const PinnedBytes&)=delete;
    void Reserve(std::size_t bytes) {
        if(bytes<=capacity_) return;
        void* p=nullptr; CP_CUDA(cudaMallocHost(&p,bytes));
        if(ptr_) (void)cudaFreeHost(ptr_);
        ptr_=p; capacity_=bytes;
    }
    void* data() const noexcept {return ptr_;}
    template<class T> T* as() const noexcept {return static_cast<T*>(ptr_);}
private:
    void* ptr_{nullptr}; std::size_t capacity_{0};
};
struct VoxelParameters {
    float minimum[3], maximum[3], voxel[3];
    int grid[3], features, max_voxels, max_points_per_voxel;
};
struct SparseInput {void* features{nullptr}; void* indices{nullptr}; int count{0};};
class Voxelizer {
public:
    explicit Voxelizer(const Model& model);
    Status Run(const float* points,int count,cudaStream_t stream,SparseInput& result,profiling::GpuProfiler* profile=nullptr);
private:
    VoxelParameters p_{}; int capacity_{0};
    DeviceBytes table_,count_,points_per_voxel_,voxels_,features_,indices_;
    PinnedBytes host_count_;
};
void PackDevice(const void* source,std::size_t stride,int count,const FieldBinding* bindings,
                int fields,float* target,const std::array<float,4>& transform,cudaStream_t stream);
void DecodeDevice(const DecodeParameters& params,const HeadPointers& head,const int* labels,
                  int classes,TopKPolicy policy,std::uint64_t ordinal,Candidate* workspace,cudaStream_t stream);

} // namespace perception::centerpoint
