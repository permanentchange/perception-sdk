#pragma once
#include "core.hpp"
#include <memory>
namespace perception::centerpoint {
class Runtime {
public:
    Runtime(const Model& model,int device);
    ~Runtime();
    Runtime(const Runtime&)=delete;
    Runtime& operator=(const Runtime&)=delete;
    Status Run(const PointCloudView& cloud,const InputPlan& plan,std::vector<Candidate>& result,
               std::vector<Head>* capture=nullptr);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace perception::centerpoint
