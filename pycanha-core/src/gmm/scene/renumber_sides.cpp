#include "renumber_sides.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/tmm/submodels.hpp"

namespace pycanha::gmm::detail {

namespace {

// The nodes of one side of a thermal mesh, which must outlive it.
class Side {
  public:
    Side(const ThermalMesh& mesh, unsigned side)
        : _side(side),
          _faces(mesh.get_number_of_pair_faces()),
          _start(side == 1U ? mesh.get_node1_start() : mesh.get_node2_start()),
          _step(side == 1U ? mesh.get_node1_step() : mesh.get_node2_step()),
          _list(side == 1U ? mesh.get_node1_numbers()
                           : mesh.get_node2_numbers()),
          _submodel(side == 1U ? mesh.get_node1_submodel()
                               : mesh.get_node2_submodel()) {}

    [[nodiscard]] SubmodelId submodel() const noexcept { return _submodel; }

    [[nodiscard]] bool has_nodes() const {
        if (_list.empty()) {
            return _start != NO_NODE || (_step != 0 && _faces > 1U);
        }
        return std::ranges::any_of(
            _list, [](NodeNum number) { return number != NO_NODE; });
    }

    // Calls visit(number) for the node of every face that has one.
    template <typename Visit>
    void for_each_number(const Visit& visit) const {
        // Without a list or a step, one face stands for all of them.
        const std::size_t faces = _list.empty() && _step == 0 ? 1U : _faces;
        for (std::size_t face = 0; face < faces; ++face) {
            if (const NodeNum number = number_of(face); number != NO_NODE) {
                visit(number);
            }
        }
    }

    // Writes this side into `mesh` with every number moved by `shift`, in
    // `submodel`. Faces without a node stay without one, so a start and a
    // step that skip a face become a list.
    void write_moved(ThermalMesh& mesh, NodeNum shift,
                     SubmodelId submodel) const {
        std::size_t with_node = 0;
        std::vector<NodeNum> moved(_faces, NO_NODE);
        for (std::size_t face = 0; face < _faces; ++face) {
            const NodeNum number = number_of(face);
            if (number == NO_NODE) {
                continue;
            }
            ++with_node;
            moved[face] = number + shift;
            if (!is_valid_node_num(moved[face]) || moved[face] == NO_NODE) {
                throw std::invalid_argument("flatten: a face of node " +
                                            std::to_string(number) +
                                            " cannot have the node number " +
                                            std::to_string(moved[face]));
            }
        }
        const bool stepped = _list.empty() && with_node == _faces;
        if (stepped || with_node == 0U) {
            moved.clear();
        }
        const NodeNum start = stepped ? _start + shift : _start;
        if (_side == 1U) {
            mesh.set_node1_start(start);
            mesh.set_node1_numbers(std::move(moved));
            mesh.set_node1_submodel(submodel);
        } else {
            mesh.set_node2_start(start);
            mesh.set_node2_numbers(std::move(moved));
            mesh.set_node2_submodel(submodel);
        }
    }

  private:
    [[nodiscard]] NodeNum number_of(std::size_t face) const {
        return _list.empty() ? _start + (to_idx(face) * _step) : _list[face];
    }

    unsigned _side;
    std::size_t _faces;
    NodeNum _start;
    NodeNum _step;
    std::span<const NodeNum> _list;
    SubmodelId _submodel;
};

// Calls visit(item, side) for both sides of every item.
template <typename Visit>
void for_each_side(const GeometryModel& model, const Visit& visit) {
    for (const auto& object : model.children_recursive()) {
        const auto item = std::dynamic_pointer_cast<GeometryItem>(object);
        if (item == nullptr) {
            continue;
        }
        for (const unsigned side : {1U, 2U}) {
            visit(item, Side(item->thermal_mesh(), side));
        }
    }
}

// Moves the sides that `where_to(side)` gives a shift and a submodel for.
template <typename WhereTo>
[[nodiscard]] SideRenumbering plan(const GeometryModel& model,
                                   const WhereTo& where_to) {
    SideRenumbering result;
    for_each_side(model, [&](const std::shared_ptr<GeometryItem>& item,
                             const Side& side) {
        const SubmodelId from = side.submodel();
        const std::optional<std::pair<NodeNum, SubmodelId>> move =
            where_to(side);
        const auto [shift, to] = move.value_or(std::pair{NodeNum{0}, from});
        side.for_each_number([&](NodeNum number) {
            result.keys.emplace_back(node_key::make(number + shift, to),
                                     node_key::make(number, from));
        });
        if (move.has_value()) {
            if (result.meshes.empty() || result.meshes.back().first != item) {
                result.meshes.emplace_back(item, item->thermal_mesh());
            }
            side.write_moved(result.meshes.back().second, shift, to);
        }
    });
    std::ranges::sort(result.keys);
    const auto repeated = std::ranges::unique(result.keys);
    result.keys.erase(repeated.begin(), repeated.end());
    return result;
}

}  // namespace

void SideRenumbering::apply() {
    for (auto& [item, mesh] : meshes) {
        item->set_thermal_mesh(std::move(mesh));
    }
    meshes.clear();
}

bool has_submodel_sides(const GeometryModel& model) {
    bool found = false;
    for_each_side(model, [&found](const auto& /*item*/, const Side& side) {
        found = found || side.submodel() != ROOT_SUBMODEL;
    });
    return found;
}

NodeNum largest_node_number(const GeometryModel& model) {
    NodeNum largest = 0;
    for_each_side(model, [&largest](const auto& /*item*/, const Side& side) {
        side.for_each_number([&largest](NodeNum number) {
            largest = std::max(largest, number < 0 ? -number : number);
        });
    });
    return largest;
}

SideRenumbering plan_flatten(const GeometryModel& model,
                             std::span<const std::optional<NodeNum>> offsets) {
    return plan(
        model,
        [offsets, &model](
            const Side& side) -> std::optional<std::pair<NodeNum, SubmodelId>> {
            const SubmodelId id = side.submodel();
            if (id == ROOT_SUBMODEL || !side.has_nodes()) {
                return std::nullopt;
            }
            const auto& offset = offsets[std::to_underlying(id)];
            if (!offset.has_value()) {
                throw std::invalid_argument(
                    "flatten: submodel '" +
                    (model.submodels().contains(id)
                         ? model.submodels().name(id)
                         : "#" + std::to_string(std::to_underlying(id))) +
                    "' has nodes in the geometry but no offset");
            }
            return std::pair{*offset, ROOT_SUBMODEL};
        });
}

SideRenumbering plan_unflatten(const GeometryModel& model,
                               const FlattenMapping& mapping) {
    std::size_t sides_left = 0;
    SideRenumbering result = plan(
        model,
        [&](const Side& side) -> std::optional<std::pair<NodeNum, SubmodelId>> {
            if (side.submodel() != ROOT_SUBMODEL) {
                return std::nullopt;
            }
            // The one move of all its faces, if there is one.
            std::optional<std::pair<NodeNum, SubmodelId>> move;
            bool first = true;
            bool one = true;
            side.for_each_number([&](NodeNum number) {
                std::optional<std::pair<NodeNum, SubmodelId>> found;
                const auto at =
                    std::ranges::lower_bound(mapping.numbers, number);
                if (at != mapping.numbers.end() && *at == number) {
                    const NodeKey key = mapping.keys[to_sizet(
                        std::distance(mapping.numbers.begin(), at))];
                    if (model.submodels().contains(node_key::submodel(key))) {
                        found = std::pair{node_key::number(key) - number,
                                          node_key::submodel(key)};
                    }
                }
                one = one && (first || found == move);
                move = first ? found : move;
                first = false;
            });
            if (!one) {
                ++sides_left;
                return std::nullopt;
            }
            return move;
        });
    result.sides_left = sides_left;
    return result;
}

}  // namespace pycanha::gmm::detail
