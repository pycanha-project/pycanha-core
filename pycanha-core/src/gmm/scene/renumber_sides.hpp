#pragma once

#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/tmm/submodels.hpp"

namespace pycanha::gmm::detail {

// New nodes for the sides of a geometry, planned before anything changes.
struct SideRenumbering {
    // The thermal mesh each of these items gets.
    std::vector<std::pair<std::shared_ptr<GeometryItem>, ThermalMesh>> meshes;
    // The (new key, old key) of the node of every face of the geometry, faces
    // of sides that do not change included; sorted, each pair once.
    std::vector<std::pair<NodeKey, NodeKey>> keys;
    // Sides whose faces do not all go back to one submodel, which stay as
    // they are (see plan_unflatten).
    std::size_t sides_left = 0;

    void apply();
};

// Whether some side of the geometry has its nodes in a submodel.
[[nodiscard]] bool has_submodel_sides(const GeometryModel& model);

// The largest absolute value of a node number of the geometry.
[[nodiscard]] NodeNum largest_node_number(const GeometryModel& model);

// Every side of submodel id to the root, its numbers moved by offsets[id]. A
// side without nodes stays as it is: no node of it could bring it back.
// Throws std::invalid_argument when a submodel has no offset, or when a face
// would get a number no node can have, or that of a face without a node.
[[nodiscard]] SideRenumbering plan_flatten(
    const GeometryModel& model,
    std::span<const std::optional<NodeNum>> offsets);

// Every side of the root whose nodes `mapping` lists back to their submodel.
[[nodiscard]] SideRenumbering plan_unflatten(const GeometryModel& model,
                                             const FlattenMapping& mapping);

}  // namespace pycanha::gmm::detail
