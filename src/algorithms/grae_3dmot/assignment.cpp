#include "assignment.hpp"
#include "config.hpp"
#include <cmath>
#include <limits>

namespace perception::grae {
Status SolveAssignment(const std::vector<double>& costs, std::size_t rows, std::size_t columns,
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
} // namespace perception::grae
