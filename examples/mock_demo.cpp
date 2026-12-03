// [EXAMPLE ONLY] Synthetic mock contract test, NOT real BEVFusionDet.
// [SDK API] IBEVFusion/ITracker and factories are declared publicly, but
// production Detection+OCC/Tracker implementations are not yet available.
#include "mock_fixture.hpp"
#include <iostream>

int main() {
    using namespace perception;
    std::cout << "TEST ONLY: synthetic mock results, not real perception\n";
    std::unique_ptr<IBEVFusion> fusion;
    auto s=CreateBEVFusion(mock_fixture::fusion_config(),fusion);
    if (!s.ok()) { std::cerr<<s.message<<'\n'; return 1; }
    std::unique_ptr<ITracker> tracker;
    s=CreateGRAETracker(mock_fixture::tracker_config(fusion->object_classes()),tracker);
    if (!s.ok()) { std::cerr<<s.message<<'\n'; return 1; }
    mock_fixture::Input input;
    for (std::uint64_t i=0;i<3;++i) {
        auto frame=input.frame(static_cast<std::int64_t>(i)*100000000,i,i==2);
        BEVFusionResult result; TrackingResult tracks;
        s=fusion->Infer(frame,result);
        if (!s.ok()) { std::cerr<<s.message<<'\n'; return 1; }
        s=tracker->Update(result.detection,frame.context,tracks);
        if (!s.ok()) { std::cerr<<s.message<<'\n'; return 1; }
        std::cout<<"frame="<<i<<" detection="<<result.detection.objects.size()
                 <<" occ_bytes="<<result.occupancy.labels.view().size_bytes
                 <<" tracks="<<tracks.objects.size();
        if (!tracks.objects.empty()) std::cout<<" id="<<tracks.objects.front().track_id;
        std::cout<<'\n';
    }
    return 0;
}
