#include "pycanha-core/tmm/couplingsources.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <ranges>
#include <span>
#include <stdexcept>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/origin.hpp"

namespace pycanha {

void CouplingSources::apply_pending(const SparseRowMatrix& block) {
    if (_pending.empty()) {
        return;
    }
    const auto same_position = [](const PendingInsert& lhs,
                                  const PendingInsert& rhs) {
        return lhs.row == rhs.row && lhs.col == rhs.col;
    };
    // By position; a pair recorded twice keeps the origin recorded last.
    std::ranges::stable_sort(_pending, [](const PendingInsert& lhs,
                                          const PendingInsert& rhs) {
        return lhs.row < rhs.row || (lhs.row == rhs.row && lhs.col < rhs.col);
    });
    std::size_t kept = 0;
    for (std::size_t next = 0; next < _pending.size(); ++next) {
        if (next + 1 < _pending.size() &&
            same_position(_pending[next], _pending[next + 1])) {
            continue;
        }
        _pending[kept] = _pending[next];
        ++kept;
    }
    _pending.resize(kept);

    // Eigen's nonZeros() reads the row pointers; the storage size is what
    // the values array holds.
    const auto stored = to_sizet(block.data().size());
    if (!block.isCompressed() || stored != _origins.size() + _pending.size()) {
        throw std::logic_error(
            "CouplingSources: the block does not hold the laid-out entries "
            "plus the pending inserts");
    }
    const std::span<const StorageIndex> outer(block.outerIndexPtr(),
                                              to_sizet(block.outerSize()) + 1U);
    const std::span<const StorageIndex> inner(block.innerIndexPtr(), stored);

    // From the last pending insert back: every source after an insert moves
    // up by the inserts after it, in runs, so nothing is overwritten before
    // it is read.
    std::size_t read_end = _origins.size();
    resize_to(stored);
    const std::span<Origin> origins(_origins);
    std::size_t write_end = stored;
    for (const PendingInsert& pending : std::views::reverse(_pending)) {
        const auto row_begin = to_sizet(outer[to_sizet(pending.row)]);
        const auto row_end = to_sizet(outer[to_sizet(pending.row) + 1U]);
        const std::span<const StorageIndex> row_cols =
            inner.subspan(row_begin, row_end - row_begin);
        const auto found = std::ranges::lower_bound(row_cols, pending.col);
        if (found == row_cols.end() || *found != pending.col) {
            throw std::logic_error(
                "CouplingSources: a pending insert is not stored in the block");
        }
        const std::size_t position = row_begin + to_sizet(std::ranges::distance(
                                                     row_cols.begin(), found));
        if (position >= write_end || write_end - position - 1U > read_end) {
            throw std::logic_error(
                "CouplingSources: the pending inserts do not match the block");
        }
        const std::size_t moved = write_end - position - 1U;
        std::ranges::copy_backward(origins.subspan(read_end - moved, moved),
                                   origins.first(write_end).end());
        read_end -= moved;
        write_end = position;
        origins[position] = pending.origin;
    }
    if (read_end != write_end) {
        throw std::logic_error(
            "CouplingSources: the pending inserts do not match the block");
    }
    _pending.clear();
}

}  // namespace pycanha
