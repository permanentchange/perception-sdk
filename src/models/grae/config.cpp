#include "config.hpp"
#include <filesystem>
#include <utility>
namespace perception::grae {
namespace fs=std::filesystem;
Status ValidateModel(const Model& model) {
    try {
        for (const auto& entry : {std::pair<Profile,int>{model.n,kMaxDetections}, {model.m,kMaxTracks}}) {
            const auto& p=entry.first;
            Require(p.min==1 && p.min<=p.opt && p.opt<=p.max && p.max<=entry.second,
                    "Invalid GRAE profile (min must be 1)",ErrorCode::InvalidConfig);
        }
        Require(model.feature_dimension==kFeatureDimension,"GRAE feature dimension must be 128",ErrorCode::InvalidConfig);
        const std::vector<std::string> expected(kClasses.begin(),kClasses.end());
        Require(model.classes==expected,"GRAE class order mismatch",ErrorCode::InvalidConfig);
        for (const auto& file : {model.spatial_engine_path,model.temporal_engine_path}) {
            Require(!file.empty(),"Empty GRAE engine path",ErrorCode::InvalidConfig);
            Require(fs::is_regular_file(file) && fs::file_size(file)>0,
                    "Missing/empty GRAE engine: "+file,ErrorCode::ModelLoadFailed);
        }
        return {};
    } catch (const Failure& e) {return {e.code,e.what()};}
      catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"GRAE configuration allocation failed"};}
      catch (const std::exception& e) {return {ErrorCode::ModelLoadFailed,e.what()};}
}
} // namespace perception::grae
