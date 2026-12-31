#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <utility>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/tmm/submodels.hpp"

namespace pycanha::gmm::detail {

// The nodes that one side of a ThermalMesh gives its face pairs, read from the
// mesh once so that a loop over the faces has only the arithmetic left. The
// mesh must outlive it.
class SideNodes {
  public:
    SideNodes() = default;
    // side 1 or 2.
    SideNodes(const ThermalMesh& mesh, unsigned side)
        : _face_pairs(mesh.get_number_of_pair_faces()),
          _start(side == 1U ? mesh.get_node1_start() : mesh.get_node2_start()),
          _step(side == 1U ? mesh.get_node1_step() : mesh.get_node2_step()),
          _list(side == 1U ? mesh.get_node1_numbers()
                           : mesh.get_node2_numbers()),
          _submodel(side == 1U ? mesh.get_node1_submodel()
                               : mesh.get_node2_submodel()),
          _key_offset(node_key::make(0, _submodel)) {}

    [[nodiscard]] std::size_t face_pairs() const noexcept {
        return _face_pairs;
    }
    [[nodiscard]] NodeNum start() const noexcept { return _start; }
    [[nodiscard]] NodeNum step() const noexcept { return _step; }
    // One number per face pair, or empty for a side with a start and a step.
    [[nodiscard]] std::span<const NodeNum> list() const noexcept {
        return _list;
    }
    [[nodiscard]] SubmodelId submodel() const noexcept { return _submodel; }

    // The node number of a face pair, or NO_NODE.
    [[nodiscard]] NodeNum number_of(std::size_t face_pair) const noexcept {
        return _list.empty()
                   ? _start + (static_cast<NodeNum>(face_pair) * _step)
                   : _list[face_pair];
    }
    // The key of that node (see submodels.hpp), or NO_NODE.
    [[nodiscard]] NodeKey key_of(std::size_t face_pair) const noexcept {
        const NodeNum number = number_of(face_pair);
        return number == NO_NODE ? NO_NODE : number + _key_offset;
    }

    // Whether some face pair has a node: every one when the numbers step,
    // unless the single face pair is the unassigned one.
    [[nodiscard]] bool has_nodes() const {
        if (_list.empty()) {
            return _start != NO_NODE || (_step != 0 && _face_pairs > 1U);
        }
        return std::ranges::any_of(
            _list, [](NodeNum number) { return number != NO_NODE; });
    }

    // The lowest and the highest key of the side, which has nodes. A start and
    // a step may count NO_NODE in.
    [[nodiscard]] std::pair<NodeKey, NodeKey> key_range() const {
        NodeNum lowest = std::numeric_limits<NodeNum>::max();
        NodeNum highest = std::numeric_limits<NodeNum>::min();
        if (_list.empty()) {
            const NodeNum last = number_of(_face_pairs - 1U);
            lowest = std::min(_start, last);
            highest = std::max(_start, last);
        }
        for (const NodeNum number : _list) {
            if (number != NO_NODE) {
                lowest = std::min(lowest, number);
                highest = std::max(highest, number);
            }
        }
        return {lowest + _key_offset, highest + _key_offset};
    }

    // Whether every number is one a node can have. A ThermalMesh checks its
    // lists itself.
    [[nodiscard]] bool has_valid_numbers() const noexcept {
        return !_list.empty() ||
               (is_valid_node_num(_start) &&
                is_valid_node_num(number_of(_face_pairs - 1U)));
    }

  private:
    std::size_t _face_pairs = 1;
    NodeNum _start = NO_NODE;
    NodeNum _step = 0;
    std::span<const NodeNum> _list;
    SubmodelId _submodel = ROOT_SUBMODEL;
    // What turns a number into the key of its node, 0 in the root.
    NodeKey _key_offset = 0;
};

}  // namespace pycanha::gmm::detail
