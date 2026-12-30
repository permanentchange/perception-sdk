#pragma once
// Owning output snapshots shared by real and test-only trackers. No matching policy.
#include <perception/types/results.hpp>
#include <cmath>
#include <limits>
#include <utility>

namespace perception::detail {
inline bool ValidHistoryDuration(double seconds) noexcept {
    return std::isfinite(seconds) && seconds>=0 &&
        static_cast<long double>(seconds)*1e9L<=std::numeric_limits<std::int64_t>::max();
}
class TrackingHistory {
public:
    explicit TrackingHistory(double duration) : duration_ns_(static_cast<std::int64_t>(duration*1e9L)) {}
    // Complete all allocations before the caller commits algorithm state.
    std::vector<TrackingSnapshot> Prepare(TrackingResult& result,const EgoPose& pose) const {
        std::vector<TrackingSnapshot> next;
        if (!duration_ns_) return next;
        const auto now=result.header.timestamp_ns;
        const auto low=now<std::numeric_limits<std::int64_t>::min()+duration_ns_
            ? std::numeric_limits<std::int64_t>::min() : now-duration_ns_;
        for (const auto& frame:frames_)
            if (frame.header.timestamp_ns>=low && frame.header.timestamp_ns<now)
                result.history.push_back(frame);
        next=result.history;
        next.push_back({result.header,pose,result.objects});
        return next;
    }
    void Commit(std::vector<TrackingSnapshot>& next) noexcept {frames_.swap(next);}
    void Reset() noexcept {frames_.clear();}
private:
    std::int64_t duration_ns_;
    std::vector<TrackingSnapshot> frames_;
};
} // namespace perception::detail
