#pragma once

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <cstddef>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"

namespace pycanha::detail {

/// Calls visit(row, column, value) for every coupling that is not zero.
template <typename Visit>
void for_each_coupling(
    const Eigen::SparseMatrix<double, Eigen::RowMajor>& couplings,
    const Visit& visit) {
    for (Index row = 0; row < couplings.outerSize(); ++row) {
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(
                 couplings, row);
             it; ++it) {
            if (it.value() != 0.0) {
                visit(row, it.col(), it.value());
            }
        }
    }
}

/// The groups of diffusive nodes whose temperatures nothing sets, by internal
/// index: no path of couplings joins the group to a boundary node, and no node
/// of it has a positive `capacity` (empty: the capacities do not count). The
/// matrix of the solvers is then singular. Both matrices sized to the nodes
/// (see CouplingMatrices::synchronize_structure).
/**
 * From the couplings, because a factorization does not tell: rounding leaves a
 * pivot of about 1e-16 of the others instead of a zero, which a Cholesky
 * factorization and Eigen's sparse ones take as good.
 */
[[nodiscard]] std::vector<std::vector<Index>> isolated_groups(
    const CouplingMatrices& conductive, const CouplingMatrices& radiative,
    const Eigen::VectorXd& capacity);

/// Where the zeros are among the stored couplings and the capacities.
/// isolated_groups() gives the same answer until they change, and this is one
/// pass over the values. Both matrices compressed.
[[nodiscard]] std::vector<std::size_t> zero_positions(
    const CouplingMatrices& conductive, const CouplingMatrices& radiative,
    const Eigen::VectorXd& capacity);

}  // namespace pycanha::detail
