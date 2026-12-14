#include "assignment.hpp"
#include "config.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace perception::grae {
Status SolveAssignment(const std::vector<double>& costs, std::size_t rows, std::size_t columns,
                       double limit, Assignment& output) {
    AssignmentWorkspace workspace;
    return SolveAssignment(costs,rows,columns,limit,output,workspace);
}
Status SolveAssignment(const std::vector<double>& costs, std::size_t rows, std::size_t columns,
                       double limit, Assignment& output, AssignmentWorkspace& workspace) {
    try {
        Require(rows<=kMaxDetections && columns<=kMaxTracks && costs.size()==rows*columns && std::isfinite(limit) && limit>=0 && limit<=1,
                "Invalid GRAE assignment dimensions/cost limit",ErrorCode::InvalidArgument);
        for (auto c:costs)
            if (std::isnan(c) || c<0) throw Failure(ErrorCode::InvalidArgument,"Invalid assignment cost");
        auto& next=workspace.candidate;
        next.row_to_column.assign(rows,-1);
        next.column_to_row.assign(columns,-1);
        // No real edge exists when either axis is empty.
        if (rows==0 || columns==0) {std::swap(output,next);return {};}
        const int size=static_cast<int>(rows+columns);
        const auto stride=static_cast<std::size_t>(size)+1;
        const double inf=std::numeric_limits<double>::infinity();
        // The original extended graph has rows real rows and columns
        // identical dummy rows. Store only one dummy row (index 0), and
        // precompute gated real costs once. Index 0 in each row is unused.
        auto& cost_rows=workspace.cost_rows;
        cost_rows.resize((rows+1)*stride);
        const double endpoint=limit/2;
        std::fill_n(cost_rows.data()+1,columns,endpoint);
        std::fill_n(cost_rows.data()+1+columns,rows,0.0);
        for (std::size_t i=0;i<rows;++i) {
            auto* row=cost_rows.data()+(i+1)*stride;
            for (std::size_t j=0;j<columns;++j) {
                const double c=costs[i*columns+j];
                row[j+1]=c<=limit ? c : inf;
            }
            std::fill_n(row+1+columns,rows,endpoint);
        }
        // Same shortest augmenting-path Hungarian algorithm, same ascending
        // scans, strict comparisons and floating-point subtraction order.
        auto& u=workspace.u;auto& v=workspace.v;auto& best=workspace.best;
        auto& p=workspace.p;auto& way=workspace.way;auto& used=workspace.used;
        u.assign(stride,0.0);v.assign(stride,0.0);
        p.assign(stride,0);way.assign(stride,0);
        best.resize(stride);used.resize(stride);
        for (int i=1;i<=size;++i) {
            p[0]=i;
            int j0=0;
            std::fill(best.begin(),best.end(),inf);
            std::fill(used.begin(),used.end(),0);
            do {
                used[j0]=1;
                const int i0=p[j0];
                const auto* row=cost_rows.data()+(i0<=static_cast<int>(rows) ? static_cast<std::size_t>(i0)*stride : 0);
                const double ui=u[i0];
                int j1=0; double delta=inf;
                for (int j=1;j<=size;++j) if (!used[j]) {
                    const double candidate=row[j]-ui-v[j];
                    if (candidate<best[j]) {best[j]=candidate;way[j]=j0;}
                    if (best[j]<delta) {delta=best[j];j1=j;}
                }
                if (!std::isfinite(delta))
                    throw Failure(ErrorCode::InternalError,"Assignment dummy graph infeasible");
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
        std::swap(output,next);return {};
    } catch (const Failure& e) {return {e.code,e.what()};}
      catch (const std::bad_alloc&) {return {ErrorCode::OutOfMemory,"Assignment allocation failed"};}
      catch (const std::exception& e) {return {ErrorCode::InternalError,e.what()};}
}
} // namespace perception::grae
