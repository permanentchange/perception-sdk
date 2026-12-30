#include "common/tracking_history.hpp"
#include <iostream>
#include <stdexcept>
using namespace perception;
int main() {
    try {
        const auto check=[](bool value) {if (!value) throw std::runtime_error("history contract");};
        detail::TrackingHistory history(6);
        TrackingResult first;first.header={0,1,"ego"};first.objects.push_back({1,{},3,.8f,{}});
        EgoPose pose{0,"odom",{}};
        auto next=history.Prepare(first,pose);check(first.history.empty());history.Commit(next);
        TrackingResult empty;empty.header={1000000000,2,"ego"};pose.timestamp_ns=1000000000;
        next=history.Prepare(empty,pose);check(empty.history.size()==1);history.Commit(next);
        TrackingResult boundary;boundary.header={6000000000,3,"ego"};pose.timestamp_ns=6000000000;
        next=history.Prepare(boundary,pose);
        check(boundary.history.size()==2 && boundary.history[0].objects[0].track_id==1 &&
              boundary.history[0].ego_pose.timestamp_ns==0 && boundary.history[1].objects.empty());
        // Discard candidate: the next successful call must still see old history.
        TrackingResult retry;retry.header={6000000001,4,"ego"};pose.timestamp_ns=6000000001;
        next=history.Prepare(retry,pose);check(retry.history.size()==1 && retry.history[0].objects.empty());
        history.Commit(next);history.Reset();
        TrackingResult reset;reset.header={0,0,"ego"};pose.timestamp_ns=0;
        next=history.Prepare(reset,pose);check(reset.history.empty());
        detail::TrackingHistory disabled(0);next=disabled.Prepare(reset,pose);check(next.empty());
        check(!detail::ValidHistoryDuration(-1) && detail::ValidHistoryDuration(6));
        std::cout<<"PASS history window, full/empty snapshots, discarded candidates and Reset\n";return 0;
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
