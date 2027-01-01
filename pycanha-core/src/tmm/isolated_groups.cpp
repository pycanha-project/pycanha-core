#include "isolated_groups.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <numeric>
#include <span>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"

namespace pycanha::detail {

std::vector<std::vector<Index>> isolated_groups(
    const CouplingMatrices& conductive, const CouplingMatrices& radiative,
    const Eigen::VectorXd& capacity) {
    const Index size = conductive.sparse_dd().rows();
    // The nodes joined by a coupling, each group known by one of its nodes.
    std::vector<Index> parent(to_sizet(size));
    std::ranges::iota(parent, Index{0});
    const auto group_of = [&parent](Index node) {
        while (parent[to_sizet(node)] != node) {
            const Index next = parent[to_sizet(node)];
            parent[to_sizet(node)] = parent[to_sizet(next)];
            node = parent[to_sizet(node)];
        }
        return node;
    };
    const auto join = [&parent, &group_of](Index row, Index column,
                                           double /*value*/) {
        parent[to_sizet(group_of(row))] = group_of(column);
    };
    for_each_coupling(conductive.sparse_dd(), join);
    for_each_coupling(radiative.sparse_dd(), join);
    std::vector<bool> held(to_sizet(size), false);
    const auto hold = [&held, &group_of](Index row, Index /*column*/,
                                         double /*value*/) {
        held[to_sizet(group_of(row))] = true;
    };
    for (Index node = 0; node < capacity.size(); ++node) {
        if (capacity[node] > 0.0) {
            held[to_sizet(group_of(node))] = true;
        }
    }
    for_each_coupling(conductive.sparse_db(), hold);
    for_each_coupling(radiative.sparse_db(), hold);

    std::vector<std::vector<Index>> groups;
    // For the node that names a group, the place of the group in `groups`.
    std::vector<Index> position;
    for (Index node = 0; node < size; ++node) {
        const Index group = group_of(node);
        if (held[to_sizet(group)]) {
            continue;
        }
        if (position.empty()) {
            position.assign(to_sizet(size), Index{-1});
        }
        if (position[to_sizet(group)] < 0) {
            position[to_sizet(group)] = to_idx(groups.size());
            groups.emplace_back();
        }
        groups[to_sizet(position[to_sizet(group)])].push_back(node);
    }
    return groups;
}

std::vector<std::size_t> zero_positions(const CouplingMatrices& conductive,
                                        const CouplingMatrices& radiative,
                                        const Eigen::VectorXd& capacity) {
    std::vector<std::size_t> zeros;
    // The position counts every value, block after block.
    std::size_t position = 0;
    const auto add = [&zeros, &position](std::span<const double> values) {
        for (const double value : values) {
            if (value == 0.0) {
                zeros.push_back(position);
            }
            ++position;
        }
    };
    for (const CouplingMatrices* matrices : {&conductive, &radiative}) {
        for (const auto* block :
             {&matrices->sparse_dd(), &matrices->sparse_db()}) {
            add({block->valuePtr(), to_sizet(block->nonZeros())});
        }
    }
    add({capacity.data(), to_sizet(capacity.size())});
    return zeros;
}

}  // namespace pycanha::detail
