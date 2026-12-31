#pragma once

#include <Eigen/Dense>
#include <stdexcept>
#include <utility>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/gmm/mesh/side_nodes.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/mesh/trimesh.hpp"

namespace pycanha::gmm::mesh {

// Fills the node of each face of the mesh (indexed directly by face_id) from
// the ThermalMesh per-side node assignment. face_ids encode face_pair k =
// face_id / 2, side = face_id % 2 (even = side 1, odd = side 2). For every face
// pair touched by a face_id, both side faces [2k] and [2k+1] are filled. Faces
// for face pairs not present in the mesh (holes left by cuts) stay NO_NODE ("no
// node assigned").
inline void fill_node_numbers(TriMeshD& mesh, const ThermalMesh& thermal_mesh) {
    const gmm::detail::SideNodes side_1(thermal_mesh, 1U);
    const gmm::detail::SideNodes side_2(thermal_mesh, 2U);
    if (!side_1.has_valid_numbers() || !side_2.has_valid_numbers()) {
        throw std::invalid_argument(
            "ThermalMesh: a node start and step give a number that no node "
            "can have");
    }
    TriMeshD::NodeKeyVector node_keys = TriMeshD::NodeKeyVector::Constant(
        static_cast<Eigen::Index>(mesh.nf()), NO_NODE);
    for (Eigen::Index tri_idx = 0; tri_idx < mesh.face_ids.rows(); ++tri_idx) {
        const pycanha::MeshIndex face_pair = mesh.face_ids(tri_idx) / 2U;
        node_keys(static_cast<Eigen::Index>(2U * face_pair)) =
            side_1.key_of(face_pair);
        node_keys(static_cast<Eigen::Index>((2U * face_pair) + 1U)) =
            side_2.key_of(face_pair);
    }
    mesh.set_node_keys(std::move(node_keys));
}

}  // namespace pycanha::gmm::mesh
