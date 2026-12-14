#pragma once
// Frozen test-only reference from f7f89fe (before association optimization).
// The original extended graph and two-stage association are intentionally
// retained here to compare exact match indices, ties and confidences.
#include "algorithms/grae_3dmot/assignment.hpp"
#include "algorithms/grae_3dmot/association.hpp"
#include "algorithms/grae_3dmot/config.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace perception::grae::test_reference {
inline Status SolveAssignmentReference(const std::vector<double>& costs, std::size_t rows, std::size_t columns,
                       double limit, Assignment& output) {
    try {
        Require(rows<=kMaxDetections && columns<=kMaxTracks && costs.size()==rows*columns && std::isfinite(limit) && limit>=0 && limit<=1,
                "Invalid GRAE assignment dimensions/cost limit",ErrorCode::InvalidArgument);
        for (auto c:costs) Require(!std::isnan(c) && c>=0,"Invalid assignment cost",ErrorCode::InvalidArgument);
        Assignment next{std::vector<int>(rows,-1),std::vector<int>(columns,-1)};
        // No real edge exists when either axis is empty. Keep the validated
        // unmatched maps, without solving a graph made entirely of dummy nodes.
        if (rows==0 || columns==0) {output=std::move(next);return {};}
        const int size=static_cast<int>(rows+columns);
        const double inf=std::numeric_limits<double>::infinity();
        auto cost=[&](int i,int j) {
            if (i<static_cast<int>(rows) && j<static_cast<int>(columns)) {
                const double c=costs[static_cast<std::size_t>(i)*columns+j];
                return c<=limit ? c : inf;
            }
            if (i>=static_cast<int>(rows) && j>=static_cast<int>(columns)) return 0.0;
            return limit/2;
        };
        // Original shortest augmenting-path Hungarian implementation. Ascending
        // row/column scans and strict comparisons make equal-cost ties repeatable.
        std::vector<double> u(size+1),v(size+1);
        std::vector<int> p(size+1),way(size+1);
        for (int i=1;i<=size;++i) {
            p[0]=i;
            int j0=0;
            std::vector<double> best(size+1,inf);
            std::vector<bool> used(size+1,false);
            do {
                used[j0]=true;
                const int i0=p[j0];
                int j1=0; double delta=inf;
                for (int j=1;j<=size;++j) if (!used[j]) {
                    const double candidate=cost(i0-1,j-1)-u[i0]-v[j];
                    if (candidate<best[j]) {best[j]=candidate;way[j]=j0;}
                    if (best[j]<delta) {delta=best[j];j1=j;}
                }
                Require(std::isfinite(delta),"Assignment dummy graph infeasible",ErrorCode::InternalError);
                for (int j=0;j<=size;++j) {
                    if (used[j]) {u[p[j]]+=delta;v[j]-=delta;}
                    else best[j]-=delta;
                }
                j0=j1;
            } while (p[j0]!=0);
            do {const int previous=way[j0];p[j0]=p[previous];j0=previous;} while (j0!=0);
        }
        for (int j=1;j<=static_cast<int>(columns);++j) {
            const int i=p[j]-1;
            if (i>=0 && i<static_cast<int>(rows)) {
                next.row_to_column[i]=j-1; next.column_to_row[j-1]=i;
            }
        }
        output=std::move(next); return {};
    } catch (const Failure& e) {return {e.code,e.what()};}
      catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Assignment allocation failed"};}
      catch (const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
}

inline Status AssociateReference(const GeometryFrame& detections,const std::vector<TrackSnapshot>& tracks,
                 const Tensor& logits,Association& output) {
    try {
        const auto n=detections.objects.size(),m=tracks.size();
        Require(n<=kMaxDetections && m<=kMaxTracks && logits.shape==std::vector<std::int64_t>({static_cast<std::int64_t>(n),static_cast<std::int64_t>(m)}) && logits.values.size()==n*m,
                "Invalid association logits shape/capacity",ErrorCode::InvalidArgument);
        auto validate=[&](const ObjectGeometry& g) {
            ValidateGeometry(g);
            Require(g.header.frame_id==detections.header.frame_id && g.header.timestamp_ns==detections.header.timestamp_ns &&
                    g.header.sequence_id==detections.header.sequence_id,"Association geometry header mismatch",ErrorCode::InvalidArgument);
        };
        for (const auto& g:detections.objects) validate(g);
        for (const auto& t:tracks) validate(t.predicted);
        std::vector<double> affinity(n*m);
        for (std::size_t i=0;i<n;++i) for (std::size_t j=0;j<m;++j) {
            const double x=logits.values[i*m+j];
            Require(std::isfinite(x),"Non-finite affinity logit",ErrorCode::InvalidArgument);
            const double z=std::exp(-std::abs(x));
            const double neural=x>=0 ? 1/(1+z) : z/(1+z);
            const auto& a=detections.objects[i].center; const auto& b=tracks[j].predicted.center;
            affinity[i*m+j]=0.5*neural+0.5*std::exp(-std::hypot(a.x-b.x,a.y-b.y));
        }
        Association next;
        std::vector<std::size_t> available(m); std::iota(available.begin(),available.end(),0);
        std::vector<bool> matched(n,false);
        for (int stage=0;stage<2;++stage) {
            std::vector<std::size_t> group;
            for (std::size_t i=0;i<n;++i) if ((detections.objects[i].score>0.24f)==(stage==0)) group.push_back(i);
            std::vector<double> costs;
            for (auto i:group) for (auto j:available)
                costs.push_back(detections.objects[i].model_class_index==tracks[j].predicted.model_class_index ?
                                1-affinity[i*m+j] : std::numeric_limits<double>::infinity());
            Assignment assignment;
            auto status=SolveAssignmentReference(costs,group.size(),available.size(),stage==0 ? 0.9 : 0.8,assignment);
            if (!status.ok()) return status;
            for (std::size_t i=0;i<group.size();++i) if (assignment.row_to_column[i]>=0) {
                const auto row=group[i],column=available[assignment.row_to_column[i]];
                next.matches.push_back({row,column,affinity[row*m+column]}); matched[row]=true;
            }
            std::vector<std::size_t> remaining;
            for (std::size_t j=0;j<available.size();++j) if (assignment.column_to_row[j]<0) remaining.push_back(available[j]);
            available=std::move(remaining);
        }
        for (std::size_t i=0;i<n;++i) if (!matched[i]) next.unmatched_detections.push_back(i);
        next.unmatched_tracks=std::move(available);
        std::sort(next.matches.begin(),next.matches.end(),[](const auto& a,const auto& b){return a.detection<b.detection;});
        output=std::move(next); return {};
    } catch (const Failure& e) {return {e.code,e.what()};}
      catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Association allocation failed"};}
      catch (const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
}

} // namespace perception::grae::test_reference
