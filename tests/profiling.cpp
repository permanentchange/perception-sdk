#include "profiling.hpp"
#include <cmath>
#include <iostream>
#include <thread>
#define CHECK(x) do {if(!(x)){std::cerr<<__LINE__<<": "<<#x<<'\n';return 1;}}while(false)
using namespace perception;
int main() {
    {profiling::InferenceScope scope("disabled");profiling::CpuStage stage("cpu");scope.Success();}
    CHECK(GetLastInferenceProfile().algorithm.empty());
    SetInferenceProfilingEnabled(true);
    {
        profiling::InferenceScope scope("test");
        profiling::Add("repeat","gpu",1.25);profiling::Add("repeat","gpu",2.75);
        profiling::Add("repeat","cpu",3);
        {profiling::CpuStage stage("cpu");stage.Next("next");}
        scope.Success();
    }
    auto snapshot=GetLastInferenceProfile();
    CHECK(snapshot.success&&snapshot.complete&&snapshot.algorithm=="test"&&snapshot.wall_ms>0);
    CHECK(snapshot.stages.size()==4&&snapshot.stages[0].elapsed_ms==4&&snapshot.stages[1].elapsed_ms==3);
    bool isolated=false;
    std::thread worker([&] {
        isolated=GetLastInferenceProfile().algorithm.empty()&&!profiling::Active();
        SetInferenceProfilingEnabled(true);
        {profiling::InferenceScope scope("worker");scope.Success();}
        isolated=isolated&&GetLastInferenceProfile().algorithm=="worker";
    });worker.join();CHECK(isolated);
    CHECK(GetLastInferenceProfile().algorithm=="test");
    {profiling::InferenceScope failure("failed");profiling::Incomplete();}
    auto failed=GetLastInferenceProfile();CHECK(!failed.success&&!failed.complete&&failed.stages.empty());
    CHECK(snapshot.success&&snapshot.stages.size()==4); // owned snapshot
    SetInferenceProfilingEnabled(false);CHECK(GetLastInferenceProfile().algorithm.empty());
    std::cout<<"Profiling opt-in, aggregation, snapshots, failure reset and thread isolation passed\n";
}
