#include "model.hpp"
#include "engine.hpp"
#include "kernels.hpp"
#include "static_plan.hpp"
#include "workspace.hpp"
#include "image_preprocess.hpp"
#include "voxelize.hpp"
#include "sparse_depth.hpp"
#include "branch_schedule.hpp"
#include "gpu_profiling.hpp"
#include "common/cuda.hpp"
#include <NvInfer.h>
#include <onnx-parser.hpp>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <numeric>
#include <set>

namespace perception::bevfusion_det {
using gpu::DeviceScope;
using gpu::DeviceBytes;
using gpu::CudaFailure;
namespace fs=std::filesystem;
namespace {
class Detector final : public IBEVFusionDet {
    profiling::GpuProfiler profile;
    BEVFusionDetConfig config;
    Model model;
    StaticCameraPlan camera_plan;
    Workspace workspace;
    SparseCapacityWorkspace sparse_capacity;
    std::vector<std::int32_t> sparse_coordinates;
    std::unique_ptr<BranchSchedule> branches;
    cudaStream_t stream{nullptr}; // Borrowed Main() handle; branches owns both streams.
    std::unique_ptr<Engine> camera,bev,query;
    std::unique_ptr<CudaImagePreprocessor> image_preprocessor;
    std::unique_ptr<CudaVoxelizer> voxelizer;
    std::unique_ptr<CudaSparseDepth> sparse_depth;
    std::shared_ptr<spconv::Engine> sparse;
    DeviceBytes pool_ids,pool_starts,pool_ranks;
    std::uint64_t calls{0};bool invalid{false},lost{false};
    fs::path diagnostic;
    void Drain() noexcept {
        if(branches)RecordDrainStatus(branches->Drain(),invalid,lost);
    }
    void RejectFrame(FramePhase phase) noexcept {
        if(branches)DrainRejectedFrame(*branches,phase,invalid,lost);
    }
    void Save(const std::string& name,const std::vector<float>& v,const std::vector<std::int64_t>& shape) {if(!diagnostic.empty())SaveNpy(diagnostic/(name+".npy"),v.data(),shape,"<f4");}
    void SaveEngine(Engine& e) {if(diagnostic.empty())return;for(auto& item:e.ports)if(!item.second.input){auto v=e.Download(item.first,stream);Save(item.first,v,item.second.shape);}}
    void Clear() noexcept {
        // A failure may occur before the camera-ready event was recorded, so
        // synchronizing only Main() is not sufficient on the cleanup path.
        Drain();
        try {DeviceScope d(config.device_id);query.reset();bev.reset();image_preprocessor.reset();camera.reset();sparse.reset();sparse_depth.reset();voxelizer.reset();}catch(...){}
        branches.reset();stream=nullptr;
    }
public:
    Detector(const BEVFusionDetConfig& c,Model m):config(c),model(std::move(m)) {
        const auto& s=model.spec;
        ValidateConfig(config,model);
        camera_plan=BuildStaticCameraPlan(config,model.slots,s);
        workspace.local_scores.resize(s.classes*s.BevPixels());workspace.query_ids.reserve(s.classes*s.BevPixels());
        try {
            int device_count=0;PERCEPTION_CUDA(cudaGetDeviceCount(&device_count));Require(config.device_id<device_count,"Configured CUDA device does not exist",ErrorCode::InvalidConfig);
            DeviceScope selected(config.device_id);
            branches=std::make_unique<BranchSchedule>();stream=branches->Main();
            // The backend uses TensorRT 10.3+ APIs. Let CUDA, libspconv and
            // TensorRT deserialization determine device/Engine compatibility.
            Require(getInferLibMajorVersion()==10&&getInferLibMinorVersion()>=3,
                    "BEVFusionDet requires TensorRT 10.3 or later within major 10",ErrorCode::ModelLoadFailed);
            EnsureTensorRTPlugins();
            camera=std::make_unique<Engine>(model.files.at("camera"),model.manifest["graphs"]["camera"]);
            bev=std::make_unique<Engine>(model.files.at("bev_features"),model.manifest["graphs"]["bev_features"]);
            query=std::make_unique<Engine>(model.files.at("query_decoder"),model.manifest["graphs"]["query_decoder"]);
            for(const auto& graph:ExpectedGraphs(s)) {
                auto* e=graph.first=="camera"?camera.get():graph.first=="bev_features"?bev.get():query.get();
                for(const auto& port:graph.second.inputs)e->Expect(port.first,true,port.second.dtype,port.second.shape);
                for(const auto& port:graph.second.outputs)e->Expect(port.first,false,port.second.dtype,port.second.shape);
            }
            Require(std::count_if(camera->ports.begin(),camera->ports.end(),[](const auto& p){return p.second.input;})==3&&
                    std::count_if(bev->ports.begin(),bev->ports.end(),[](const auto& p){return p.second.input;})==2,
                    "Unexpected inference inputs",ErrorCode::ModelLoadFailed);
            for(const auto& connection:model.query_inputs) {
                const auto& a=bev->ports.at(connection.second);const auto& b=query->ports.at(connection.first);
                Require(!a.input&&b.input&&a.shape==b.shape&&a.dtype==b.dtype,
                        "Incompatible query connection: "+connection.first,ErrorCode::ModelLoadFailed);
            }
            for(const auto& port:query->ports)if(!port.second.input)
                workspace.predictions[port.first].resize(port.second.bytes/4);
            sparse=spconv::load_engine_from_onnx(model.files.at("lidar_sparse"),spconv::Precision::Float16,false,false,false,10000,stream);
            Require(sparse && sparse->num_input()==1 && sparse->num_output()==1,"Sparse load failed",ErrorCode::ModelLoadFailed);
            image_preprocessor=std::make_unique<CudaImagePreprocessor>(camera_plan,stream);
            voxelizer=std::make_unique<CudaVoxelizer>(s,&model.sparse_contract,stream);
            sparse_depth=std::make_unique<CudaSparseDepth>(camera_plan,stream);
            // Static camera mask and pooling topology are uploaded once per instance.
            camera->Upload("camera_mask",camera_plan.mask.data(),stream);
            const auto& plan=camera_plan.pool;
            if(!plan.order.empty()) {
                pool_ids.Reserve(plan.order.size()*4);pool_starts.Reserve(plan.starts.size()*4);pool_ranks.Reserve(plan.ranks.size()*4);
                PERCEPTION_CUDA(cudaMemcpyAsync(pool_ids.data(),plan.order.data(),plan.order.size()*4,cudaMemcpyHostToDevice,stream));
                PERCEPTION_CUDA(cudaMemcpyAsync(pool_starts.data(),plan.starts.data(),plan.starts.size()*4,cudaMemcpyHostToDevice,stream));
                PERCEPTION_CUDA(cudaMemcpyAsync(pool_ranks.data(),plan.ranks.data(),plan.ranks.size()*4,cudaMemcpyHostToDevice,stream));
            }
            // Main() uploads are complete before Camera() can read static data.
            PERCEPTION_CUDA(cudaStreamSynchronize(stream));
            Require(std::string(sparse->input(0)->name())==model.sparse_contract.input_name && std::string(sparse->output(0)->name())==model.sparse_contract.output_name,"Sparse port identity mismatch",ErrorCode::ModelLoadFailed);
        }catch(...){Clear();throw;}
    }
    ~Detector() override{Clear();}
    const ClassTable& object_classes() const noexcept override{return model.classes;}
    const std::vector<std::string>& required_camera_ids() const noexcept override{return model.slots;}
    Status Infer(const FrameBundle& frame,DetectionResult& result) override {
        profiling::InferenceScope inference_profile("BEVFusionDet");
        if(lost)return {ErrorCode::DeviceLost,"Instance has lost CUDA device"};
        if(invalid)return {ErrorCode::InvalidState,"Recreate instance after execution failure"};
        FramePhase phase=FramePhase::Input;
        try {
            const auto& s=model.spec;
            const auto start=std::chrono::steady_clock::now();
            DeviceScope selected(config.device_id);
            profile.Begin();
            profiling::CpuStage cpu("input_validation");
            auto aligned=[&](std::int64_t t){return std::abs(static_cast<long double>(t)-frame.context.header.timestamp_ns)<=config.max_time_delta_ns;};
            Require(frame.context.header.timestamp_ns>=0 && frame.point_cloud.header.timestamp_ns>=0 && aligned(frame.point_cloud.header.timestamp_ns),"Point timestamp mismatch");
            Require(frame.point_cloud.header.frame_id==config.point_cloud_frame_id,"Point cloud header.frame_id must equal point_cloud_frame_id");
            Require(frame.context.header.frame_id==config.ego_frame_id,"Context header.frame_id must equal ego_frame_id");
            Require(frame.context.camera_alignments.empty(),"Per-frame camera alignment is unsupported; supply synchronized reference-frame calibration");
            std::vector<const ImageView*> images(s.views,nullptr);
            for(const auto& im:frame.images) {
                const auto slot=std::find(model.slots.begin(),model.slots.end(),im.camera_id);
                Require(slot!=model.slots.end(),"Unknown/duplicate image camera");
                const auto n=static_cast<std::size_t>(slot-model.slots.begin());
                Require(!images[n],"Unknown/duplicate image camera");images[n]=&im;
            }
            const auto& cams=camera_plan.cameras;const auto& mask=camera_plan.mask;
            for(int n=0;n<s.views;++n) {
                if(!cams[n].valid)continue;
                const auto& id=model.slots[n];const auto* im=images[n];
                Require(im,"Missing enabled camera: "+id);
                Require(aligned(im->timestamp_ns) && im->timestamp_ns>=0,"Camera timestamp mismatch: "+id);
            }
            image_preprocessor->Validate(images);
            cpu.Next("voxelization_vfe_submit_wait");
            // GPU validation/VFE drains internally before returning metadata.
            // Bad input remains retryable; no network work has been submitted.
            const auto vox=voxelizer->Forward(frame.point_cloud,stream,&profile);
            // GPU-proven graphs are already capacity-safe at the metadata
            // fence. Complex graphs retain the exact host reference path.
            const bool cpu_capacity=voxelizer->NeedsCpuSparseCapacity();
            if(cpu_capacity) {
                cpu.Next("sparse_coordinates_d2h_wait");
                sparse_coordinates.resize(std::size_t(vox.voxel_count)*4);
                const int coordinate_copy=profile.Start("sparse_coordinates_d2h",stream);
                PERCEPTION_CUDA(cudaMemcpyAsync(sparse_coordinates.data(),vox.coors,sparse_coordinates.size()*4,cudaMemcpyDeviceToHost,stream));
                profile.Stop(coordinate_copy,stream);
                PERCEPTION_CUDA(cudaStreamSynchronize(stream));
            }
            cpu.Next("branch_prepare");
            // Reserve point-count-dependent camera scratch before queuing work.
            // The completed voxel metadata/coordinate fence above permits
            // Camera() to read vox.points without another event or host wait.
            sparse_depth->Prepare(vox.point_count,stream);
            branches->BeginFrame();
            const auto camera_stream=branches->Camera();
            // Image/depth preprocessing is independent of sparse capacity.
            // Mark submission before the first call: even a partial submission
            // must be drained if it throws.
            phase=FramePhase::Preprocessing;
            cpu.Next("image_preprocess_submit");
            auto& image_port=camera->ports.at("images");
            image_preprocessor->Forward(images,image_port.storage.as<float>(),image_port.bytes/4,camera_stream,&profile);
            cpu.Next("sparse_depth_submit");
            auto& depth=camera->ports.at("sparse_depth");
            sparse_depth->Forward(vox.points,vox.point_count,depth.storage.as<float>(),depth.bytes/4,camera_stream,&profile);

            // On the CPU fallback, overlap occupancy propagation with queued camera preprocessing.
            // Neither network may run until the exact per-node check succeeds.
            // A host rejection here drains both streams before a retry, without
            // poisoning a healthy instance or publishing a partial result.
            phase=FramePhase::PreNetworkChecks;
            if(cpu_capacity) {
                cpu.Next("sparse_capacity_check");
                CheckSparseCapacity(sparse_coordinates,model.sparse_contract,sparse_capacity);
            }
            cpu.Next("diagnostic_prepare");
            diagnostic.clear();++calls;
            if(!config.diagnostic_directory.empty()) {
                diagnostic=fs::path(config.diagnostic_directory)/("infer_"+std::to_string(calls));
                Require(!fs::exists(diagnostic),"Diagnostic directory already exists",ErrorCode::InvalidArgument);fs::create_directories(diagnostic);
            }

            // Queue the rest of Camera() before the potentially blocking
            // libspconv host call. Camera stream order protects its inputs.
            phase=FramePhase::Networks;
            cpu.Next("camera_encoder_submit");
            int gpu=profile.Start("camera_encoder",camera_stream);
            camera->Run(camera_stream);
            profile.Stop(gpu,camera_stream);
            cpu.Next("bev_pooling_submit");
            gpu=profile.Start("bev_pooling",camera_stream);
            auto& pool=bev->ports.at("camera_bev");PERCEPTION_CUDA(cudaMemsetAsync(pool.storage.data(),0,pool.bytes,camera_stream));
            if(!camera_plan.pool.order.empty()) {
                Pool(camera->ports.at("camera_features").storage.as<float>(),camera->ports.at("depth_probabilities").storage.as<float>(),pool_ids.as<int>(),pool_starts.as<int>(),pool_ranks.as<int>(),camera_plan.pool.ranks.size(),pool.storage.as<float>(),s.camera_channels,s.FeaturePixels(),s.Depth(),s.PoolPixels(),camera_stream);
            }
            profile.Stop(gpu,camera_stream);PERCEPTION_CUDA(cudaPeekAtLastError());
            branches->RecordCameraReady();

            cpu.Next("lidar_sparse_encoder_submit");
            gpu=profile.Start("lidar_sparse_encoder",stream);
            auto* input=sparse->input(0);input->features().reference(const_cast<void*>(vox.features),{vox.voxel_count,5},spconv::DataType::Float16,true);
            input->indices().reference(const_cast<std::int32_t*>(vox.coors),{vox.voxel_count,4},spconv::DataType::Int32,true);input->set_grid_size({s.sparse_shape[0],s.sparse_shape[1],s.sparse_shape[2]});
            sparse->forward(stream);PERCEPTION_CUDA(cudaPeekAtLastError());auto& out=sparse->output(0)->features();
            Require(out.device()&&out.dtype()==spconv::DataType::Float16 && (out.shape==std::vector<std::int64_t>{1,s.lidar_channels,s.bev[0],s.bev[1]} || out.shape==std::vector<std::int64_t>(s.sparse_dense.begin(),s.sparse_dense.end())) && out.bytes()>=std::size_t(s.lidar_channels*s.BevPixels())*2,"Sparse output contract mismatch",ErrorCode::InferenceFailed);
            HalfToFloat(out.ptr(),bev->ports.at("lidar_bev").storage.as<float>(),s.lidar_channels*s.BevPixels(),stream);PERCEPTION_CUDA(cudaPeekAtLastError());
            profile.Stop(gpu,stream);

            cpu.Next("camera_branch_join_submit");
            gpu=profile.Start("camera_branch_join",stream);
            branches->JoinCamera(); // GPU dependency, not a host wait.
            profile.Stop(gpu,stream);
            // No camera-stream work is submitted after camera_ready. Main() now
            // covers both branches, including diagnostics and final completion.
            if(!diagnostic.empty()) {
                camera->Download("images",workspace.diagnostic_images,stream);
                Save("images",workspace.diagnostic_images,{s.views,3,s.image[0],s.image[1]});
                std::vector<float> reference(std::size_t(s.views)*3*s.ImagePixels(),0.f);
                for(int n=0;n<s.views;++n)if(cams[n].valid)
                    FusedImageReference(*images[n],camera_plan.preprocess[n],camera_plan.sampling[n],
                        reference.data()+std::size_t(n)*3*s.ImagePixels(),3*s.ImagePixels());
                Save("images_reference",reference,{s.views,3,s.image[0],s.image[1]});
                YAML::Node sampling_meta;
                for(int n=0;n<s.views;++n)if(cams[n].valid){
                    const auto& p=camera_plan.preprocess[n];const auto& map=camera_plan.sampling[n];
                    YAML::Node v;v["id"]=model.slots[n];v["source_size"]=std::vector<unsigned>{map.source_width,map.source_height};
                    v["rectified_size"]=std::vector<unsigned>{p.width,p.height};
                    v["crop"]=std::vector<int>{p.left,p.top,p.crop_width,p.crop_height};
                    v["output_size"]=std::vector<int>{p.output_width,p.output_height};
                    const auto& camera=cams[n];const auto& k=camera.K;const auto& a=camera.aug;
                    v["rectified_intrinsic"]=std::vector<float>{k(0,0),k(1,1),k(0,2),k(1,2)};
                    v["target_intrinsic"]=std::vector<float>{a(0,0)*k(0,0),a(1,1)*k(1,1),a(0,0)*k(0,2)+a(0,3),a(1,1)*k(1,2)+a(1,3)};
                    const auto pixels=double(s.ImagePixels());double border=0;
                    for(const auto& tap:map.taps)if(tap.index<0)border+=tap.weight;
                    v["sampling_bytes"]=map.offsets.size()*sizeof(int)+map.taps.size()*sizeof(SamplingTap);
                    v["mean_unique_taps"]=map.taps.size()/pixels;v["mean_border_weight"]=border/pixels;
                    sampling_meta.push_back(v);
                }
                {std::ofstream f(diagnostic/"image_sampling.yaml");f<<sampling_meta;Require(bool(f),"Could not write image sampling diagnostic",ErrorCode::InternalError);}
                auto& snapshot=workspace.diagnostic_voxels;voxelizer->Download(vox,snapshot,stream);
                Save("points",snapshot.points,{vox.point_count,5});
                Save("voxel_features",snapshot.means,{vox.voxel_count,5});
                SaveNpy(diagnostic/"coors.npy",snapshot.coors.data(),{vox.voxel_count,4},"<i4");
                SaveNpy(diagnostic/"num_points.npy",snapshot.counts.data(),{vox.voxel_count},"<i4");
                Save("camera_mask",mask,{s.views});
                auto lidar=bev->Download("lidar_bev",stream);Save("lidar_bev",lidar,{1,s.lidar_channels,s.bev[0],s.bev[1]});
                auto d=camera->Download("sparse_depth",stream);Save("sparse_depth",d,{s.views,1,s.image[0],s.image[1]});
                auto& px=workspace.depth_pixels;auto& ds=workspace.depth_values;
                sparse_depth->DownloadCandidates(px,ds,stream);
                SaveNpy(diagnostic/"depth_pixels.npy",px.data(),{static_cast<std::int64_t>(px.size())},"<i4");
                Save("depth_candidates",ds,{static_cast<std::int64_t>(ds.size())});
                SaveEngine(*camera);Save("geometry",camera_plan.geometry,{1,s.views,s.Depth(),s.feature[0],s.feature[1],3});
                auto v=bev->Download("camera_bev",stream);Save("camera_bev",v,{1,s.camera_channels,s.pool_grid[1],s.pool_grid[0]});
            }
            cpu.Next("bev_features_submit");
            gpu=profile.Start("bev_features",stream);
            bev->Run(stream);
            profile.Stop(gpu,stream);SaveEngine(*bev);
            cpu.Next("local_scores_d2h_wait");
            auto& scores=workspace.local_scores;bev->Download("local_scores",scores,stream,&profile,"local_scores_d2h");
            cpu.Next("query_selection");
            auto& ids=workspace.query_ids;Queries(scores,ids,s);
            if(!diagnostic.empty())SaveNpy(diagnostic/"query_ids.npy",ids.data(),{1,s.queries},"<i8");
            cpu.Next("query_inputs_submit");
            gpu=profile.Start("query_inputs_transfer",stream);
            for(const auto& connection:model.query_inputs)
                query->Connect(*bev,connection.second,connection.first,stream);
            query->Upload("query_ids",ids.data(),stream);
            profile.Stop(gpu,stream);
            cpu.Next("query_decoder_submit");
            gpu=profile.Start("query_decoder",stream);
            query->Run(stream);
            profile.Stop(gpu,stream);
            cpu.Next("predictions_d2h_wait");
            auto& predictions=workspace.predictions;
            for(auto& port:query->ports)if(!port.second.input){query->Download(port.first,predictions.at(port.first),stream,&profile);Save("prediction."+port.first,predictions.at(port.first),port.second.shape);}
            cpu.Next("box_decode_postprocess");
            auto next=Decode(predictions,config,frame.context.header,s);
            cpu.Next("final_gpu_wait");
            PERCEPTION_CUDA(cudaStreamSynchronize(stream));
            cpu.Stop();
            profile.Collect();
            if(!diagnostic.empty()) {
                int runtime_version=0,driver_version=0;PERCEPTION_CUDA(cudaRuntimeGetVersion(&runtime_version));PERCEPTION_CUDA(cudaDriverGetVersion(&driver_version));
                std::size_t free_bytes=0,total_bytes=0;PERCEPTION_CUDA(cudaMemGetInfo(&free_bytes,&total_bytes));
                std::ofstream info(diagnostic/"run.yaml");info<<"cuda_runtime: "<<runtime_version<<"\ncuda_driver_api: "<<driver_version<<"\ntensorrt: "<<getInferLibMajorVersion()<<'.'<<getInferLibMinorVersion()<<'.'<<getInferLibPatchVersion()<<'.'<<getInferLibBuildVersion()<<"\ncuda_free_bytes_observed: "<<free_bytes<<"\ncuda_total_bytes: "<<total_bytes<<"\n";info<<"complete: true\ncount: "<<next.objects.size()<<"\nelapsed_ms: "<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<"\n";
                Require(bool(info),"Diagnostic report failed",ErrorCode::InferenceFailed);
            }
            result=std::move(next);inference_profile.Success();return {};
        }catch(const CudaFailure& e){if(e.code==ErrorCode::DeviceLost)lost=true;else if(phase!=FramePhase::Input)invalid=true;Drain();return {e.code,e.what()};}
        catch(const Failure& e){RejectFrame(phase);return {e.code,e.what()};}
        catch(const std::bad_alloc&){RejectFrame(phase);return {ErrorCode::OutOfMemory,"BEVFusionDet allocation failed"};}
        catch(const std::exception& e){RejectFrame(phase);return {ErrorCode::InferenceFailed,e.what()};}
    }
};
}

} // namespace perception::bevfusion_det
namespace perception {
Status LoadBEVFusionDetConfig(const std::string& path,BEVFusionDetConfig& result) {
    try {auto next=bevfusion_det::ReadConfig(path);result=std::move(next);return {};}
    catch(const bevfusion_det::Failure& e){return {e.code,e.what()};}
    catch(const std::exception& e){return {ErrorCode::InvalidConfig,e.what()};}
}
Status CreateBEVFusionDet(const BEVFusionDetConfig& config,std::unique_ptr<IBEVFusionDet>& result) {
    try {auto model=bevfusion_det::LoadModel(config.model_config_path);auto next=std::make_unique<bevfusion_det::Detector>(config,std::move(model));result=std::move(next);return {};}
    catch(const bevfusion_det::Failure& e){return {e.code,e.what()};}
    catch(const gpu::CudaFailure& e){return {e.code,e.what()};}
    catch(const YAML::Exception& e){return {ErrorCode::InvalidConfig,e.what()};}
    catch(const std::bad_alloc&){return {ErrorCode::OutOfMemory,"BEVFusionDet initialization allocation failed"};}
    catch(const std::exception& e){return {ErrorCode::ModelLoadFailed,e.what()};}
}
}
