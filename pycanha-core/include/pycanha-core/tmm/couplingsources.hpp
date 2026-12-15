#pragma once

#include <Eigen/Sparse>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "pycanha-core/parameters/origin.hpp"

namespace pycanha {

/**
 * Who made each stored coupling of one block (dd, db or bb) of a
 * CouplingMatrices.
 *
 * Only CouplingMatrices changes it: every path that moves the stored entries
 * of a block (bulk append and merge, single inserts, compress(), node
 * removal, reorder, copy) moves their sources with them. A path that only
 * writes values leaves the sources alone.
 *
 * The sources are dense: one Origin per stored entry, in the order of the
 * block's values once the block is compressed. A coupling inserted one at a
 * time (Eigen's insert, which leaves the block uncompressed) is only
 * recorded, as (row, column, origin), and laid into place at the next
 * compress, so that a single insert stays O(1) amortised instead of shifting
 * every source after it.
 */
class CouplingSources {
  public:
    using SparseRowMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;
    using StorageIndex = SparseRowMatrix::StorageIndex;

    /// How the sources of a block are stored. Internal: no API chooses it.
    enum class Form : std::uint8_t {
        /// One Origin per stored entry, aligned with the block's values.
        dense,
    };

    [[nodiscard]] Form form() const noexcept { return _form; }

    /// The sources laid out so far, one per stored entry of the compressed
    /// block; the pending single inserts are not among them.
    [[nodiscard]] std::span<const Origin> laid_out() const noexcept {
        return _origins;
    }

    /// Couplings inserted one at a time since the block was last compressed
    /// by CouplingMatrices, whose source is not laid out yet.
    [[nodiscard]] std::size_t pending_count() const noexcept {
        return _pending.size();
    }

    /// Bytes held, reserved capacity included.
    [[nodiscard]] std::size_t memory_bytes() const noexcept {
        return (_origins.capacity() * sizeof(Origin)) +
               (_pending.capacity() * sizeof(PendingInsert));
    }

  private:
    friend class CouplingMatrices;
    friend struct CouplingMatricesTestAccess;

    // A coupling inserted one at a time, in block coordinates.
    struct PendingInsert {
        StorageIndex row;
        StorageIndex col;
        Origin origin;
    };

    void record_insert(StorageIndex row, StorageIndex col, Origin origin) {
        _pending.push_back({.row = row, .col = col, .origin = origin});
    }

    // Lays the pending inserts into place. `block` must be compressed and
    // hold the entries laid out before, in the same relative order, plus
    // exactly the pending ones: inserting never removes or reorders a stored
    // entry. Throws std::logic_error when it does not.
    void apply_pending(const SparseRowMatrix& block);

    // Gives the origins one slot per entry the block stores. Grows to the
    // exact size, as Eigen grows the block's own arrays, so the sources hold
    // one byte per stored entry rather than a geometric reserve.
    void resize_to(std::size_t stored) {
        if (stored > _origins.capacity()) {
            _origins.reserve(stored);
        }
        _origins.resize(stored);
    }

    // The block holds no entry any more.
    void clear() noexcept {
        _origins.clear();
        _pending.clear();
    }

    Form _form = Form::dense;
    std::vector<Origin> _origins;
    std::vector<PendingInsert> _pending;
    // TODO(coupling sources): the generated value that a user or file value
    // hides, and the rule of which producer may overwrite an entry, are to
    // live here, next to the origins they depend on.
};

}  // namespace pycanha
