#pragma once
#include <perception/status.hpp>
#include <cstddef>
#include <vector>

namespace perception::grae {
struct Assignment {
    std::vector<int> row_to_column, column_to_row; // -1 = unmatched
};
// Private serial scratch; not part of the assignment result. Reused only
// by the owning tracker. Every active element is initialized on each solve.
struct AssignmentWorkspace {
    Assignment candidate;
    std::vector<double> cost_rows, u, v, best;
    std::vector<int> p, way;
    std::vector<unsigned char> used;
};
// Row-major nonnegative costs, +infinity forbids an edge. GRAE capacities.
// Dummy endpoint cost=limit/2: minimizes sum(real costs)+unmatched*limit/2,
// equivalent to lapjv(extend_cost=True, cost_limit=limit). Transactional.
Status SolveAssignment(const std::vector<double>& costs, std::size_t rows, std::size_t columns,
                       double limit, Assignment& output);
Status SolveAssignment(const std::vector<double>& costs, std::size_t rows, std::size_t columns,
                       double limit, Assignment& output, AssignmentWorkspace& workspace);
} // namespace perception::grae
