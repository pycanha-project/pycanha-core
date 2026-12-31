#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/conduction/builder.hpp"
#include "pycanha-core/conduction/network_part.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/networkmerge.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

using Catch::Matchers::ContainsSubstring;
using pycanha::NodeNum;
using pycanha::ROOT_SUBMODEL;
using pycanha::SubmodelId;
using pycanha::ThermalModel;
using pycanha::gmm::BulkMaterial;
using pycanha::gmm::CoordinateTransformation;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::NO_NODE;
using pycanha::gmm::Rectangle;
using pycanha::gmm::ThermalMesh;

namespace {

// 3 x 2 face pairs, nodes from `start_1` on side 1 and `start_2` on side 2.
[[nodiscard]] ThermalMesh shell(NodeNum start_1, NodeNum start_2) {
    static const auto material =
        std::make_shared<BulkMaterial>("alu", 2700.0, 160.0, 900.0);
    ThermalMesh mesh({0.0, 0.25, 0.5, 1.0}, {0.0, 0.5, 1.0});
    mesh.set_side1_material(material);
    mesh.set_side2_material(material);
    mesh.set_side1_thick(0.001);
    mesh.set_side2_thick(0.002);
    mesh.set_node1_start(start_1);
    mesh.set_node1_step(1);
    mesh.set_node2_start(start_2);
    mesh.set_node2_step(1);
    return mesh;
}

void add_plate(ThermalModel& model, const std::string& name, ThermalMesh mesh,
               double height) {
    model.gmm().add(std::make_shared<GeometryItem>(
        name, Rectangle({0, 0, 0}, {1, 0, 0}, {0, 1, 0}), std::move(mesh),
        CoordinateTransformation::from_translation({0, 0, height})));
}

// The submodels of the sides of the second plate.
struct Sides {
    SubmodelId side_1{ROOT_SUBMODEL};
    SubmodelId side_2{ROOT_SUBMODEL};
};

// Two plates. The second one has the numbers of the first one again, side 1
// in "ctr" and side 2 in "plm".
[[nodiscard]] std::unique_ptr<ThermalModel> plates_in_submodels(Sides& ids) {
    auto model = std::make_unique<ThermalModel>("plates");
    ids.side_1 = model->submodels().add("ctr");
    ids.side_2 = model->submodels().add("plm");
    add_plate(*model, "first", shell(1, 101), 0.0);
    ThermalMesh second = shell(1, 1);
    second.set_node1_submodel(ids.side_1);
    second.set_node2_submodel(ids.side_2);
    add_plate(*model, "second", std::move(second), 1.0);
    return model;
}

// The same plates, the second one with numbers of its own in the root, in the
// same order.
[[nodiscard]] std::unique_ptr<ThermalModel> plates_in_root() {
    auto model = std::make_unique<ThermalModel>("plates");
    add_plate(*model, "first", shell(1, 101), 0.0);
    add_plate(*model, "second", shell(1001, 2001), 1.0);
    return model;
}

// The whole network in storage order, without the names of its nodes.
void require_same_values(ThermalModel& a, ThermalModel& b) {
    REQUIRE(a.tmm().nodes().C_vector == b.tmm().nodes().C_vector);
    REQUIRE(a.tmm().nodes().T_vector == b.tmm().nodes().T_vector);
    REQUIRE(a.tmm().nodes().get_values(pycanha::NodeAttribute::FZ) ==
            b.tmm().nodes().get_values(pycanha::NodeAttribute::FZ));
    REQUIRE(a.tmm().nodes().get_values(pycanha::NodeAttribute::A) ==
            b.tmm().nodes().get_values(pycanha::NodeAttribute::A));
    REQUIRE(a.tmm().conductive_couplings().to_arrays_sm().values ==
            b.tmm().conductive_couplings().to_arrays_sm().values);
}

}  // namespace

TEST_CASE("geometry submodels: the network of the same plates in the root",
          "[submodels][conduction][gmm]") {
    Sides ids;
    const auto model = plates_in_submodels(ids);
    const auto plain = plates_in_root();
    REQUIRE(model->build_tmm_from_gmm().nodes_created == 24U);
    REQUIRE(plain->build_tmm_from_gmm().nodes_created == 24U);
    REQUIRE(pycanha::conduction::assign_node_areas(*model).accepted == 24U);
    REQUIRE(pycanha::conduction::assign_node_areas(*plain).accepted == 24U);
    require_same_values(*model, *plain);

    // In-plane in a submodel, and through the thickness between two.
    auto& couplings = model->tmm().conductive_couplings();
    auto& plain_couplings = plain->tmm().conductive_couplings();
    REQUIRE(couplings.get_coupling_value(1, 2, ids.side_1, ids.side_1) ==
            plain_couplings.get_coupling_value(1001, 1002));
    REQUIRE(couplings.get_coupling_value(3, 3, ids.side_1, ids.side_2) ==
            plain_couplings.get_coupling_value(1003, 2003));
}

TEST_CASE("geometry submodels: a face without a node has none in a submodel",
          "[submodels][conduction][gmm]") {
    // Numbers from -1 on: the first face of each side has no node.
    ThermalModel model("plate");
    const SubmodelId ctr = model.submodels().add("ctr");
    ThermalMesh mesh = shell(NO_NODE, 101);
    mesh.set_node1_submodel(ctr);
    mesh.set_node2_numbers({101, 102, NO_NODE, 104, 105, 106});
    mesh.set_node2_submodel(ctr);
    add_plate(model, "plate", std::move(mesh), 0.0);

    REQUIRE(model.build_tmm_from_gmm().nodes_created == 10U);
    REQUIRE(model.tmm().nodes().is_node(4, ctr));
    REQUIRE_FALSE(model.tmm().nodes().is_node(NO_NODE, ctr));
    const auto [numbers, submodels] = model.gmm().mesh().node_numbers_sm();
    REQUIRE(std::pair{numbers[0], submodels[0]} ==
            std::pair{NO_NODE, ROOT_SUBMODEL});
    REQUIRE(std::pair{numbers[5], submodels[5]} ==
            std::pair{NO_NODE, ROOT_SUBMODEL});
}

TEST_CASE("geometry submodels: a rebuild after a rename is in place",
          "[submodels][conduction][gmm]") {
    Sides ids;
    const auto model = plates_in_submodels(ids);
    static_cast<void>(model->build_tmm_from_gmm());
    REQUIRE(model->tmm().nodes().set_T(2, 300.0, ids.side_1));
    model->submodels().rename(ids.side_1, "controller");

    const auto report = model->build_tmm_from_gmm();
    REQUIRE(report.existing.in_place);
    REQUIRE(model->tmm().nodes().get_T(2, ids.side_1) == 300.0);
    REQUIRE(model->tmm().submodel_id("controller") == ids.side_1);

    // A remesh of the shell in a submodel adds and removes nodes there only.
    auto item = model->gmm().get_item("second");
    ThermalMesh mesh = item->thermal_mesh();
    mesh.set_dir2_mesh({0.0, 1.0});
    item->set_thermal_mesh(std::move(mesh));
    const auto remeshed = model->build_tmm_from_gmm();
    REQUIRE(remeshed.existing.nodes_removed == 6U);
    REQUIRE(model->tmm().nodes().is_node(6));
    REQUIRE_FALSE(model->tmm().nodes().is_node(6, ids.side_1));
    REQUIRE(model->tmm().nodes().get_T(2, ids.side_1) == 300.0);
}

TEST_CASE("geometry submodels: replace_all writes over the user's values",
          "[submodels][conduction][gmm][rebuild]") {
    Sides ids;
    const auto model = plates_in_submodels(ids);
    static_cast<void>(model->build_tmm_from_gmm());
    auto& tmm = model->tmm();
    const double coupling = tmm.conductive_couplings().get_coupling_value(
        1, 2, ids.side_1, ids.side_1);
    tmm.conductive_couplings().set_coupling_value(1, 2, 9.0, ids.side_1,
                                                  ids.side_1);
    REQUIRE(tmm.nodes().set_C(1, 9.0, ids.side_2));
    model->parameters().add_parameter("c", 5.0);
    model->formulas().add_formula(tmm.entities().capacity(1, ids.side_1), "c");

    pycanha::conduction::TmmBuildOptions options;
    options.existing.values = pycanha::ExistingValues::replace_all;
    const auto report = model->build_tmm_from_gmm(options);
    REQUIRE(report.existing.values_replaced == 2U);
    REQUIRE(report.existing.formulas_deleted == 1U);
    REQUIRE(tmm.conductive_couplings().get_coupling_value(
                1, 2, ids.side_1, ids.side_1) == coupling);
}

TEST_CASE("geometry submodels: a removed submodel stops the build",
          "[submodels][conduction][gmm]") {
    Sides ids;
    const auto model = plates_in_submodels(ids);
    static_cast<void>(model->build_tmm_from_gmm());
    model->tmm().remove_submodel(ids.side_1);
    const auto nodes = model->tmm().nodes().num_nodes();

    REQUIRE_THROWS_WITH(model->build_tmm_from_gmm(),
                        ContainsSubstring("'second' side 1"));
    REQUIRE(model->tmm().nodes().num_nodes() == nodes);

    // A part on its own, into a network without the submodel.
    const auto part = pycanha::conduction::build_network_part(
        *model->gmm().get_item("second"), {});
    pycanha::ThermalMathematicalModel other("other");
    REQUIRE_THROWS_AS(
        pycanha::conduction::commit_network_parts(other, std::span(&part, 1U)),
        std::invalid_argument);
    REQUIRE(other.nodes().num_nodes() == 0);
}

TEST_CASE("geometry submodels: numbers alone are refused",
          "[submodels][conduction][gmm]") {
    Sides ids;
    const auto model = plates_in_submodels(ids);
    const auto& mesh = model->gmm().mesh();
    REQUIRE_THROWS_AS(mesh.node_numbers(), std::logic_error);
    const auto [numbers, submodels] = mesh.node_numbers_sm();
    REQUIRE(numbers.size() == 24U);
    REQUIRE(std::pair{numbers[1], submodels[1]} ==
            std::pair{NodeNum{101}, ROOT_SUBMODEL});
    REQUIRE(std::pair{numbers[14], submodels[14]} ==
            std::pair{NodeNum{2}, ids.side_1});
    REQUIRE(std::pair{numbers[15], submodels[15]} ==
            std::pair{NodeNum{2}, ids.side_2});

    const auto part = pycanha::conduction::build_network_part(
        *model->gmm().get_item("second"), {});
    REQUIRE_THROWS_AS(part.node_numbers(), std::logic_error);
    REQUIRE(part.node_numbers_sm().first.size() == 12U);
}

TEST_CASE("geometry submodels: the faces of a node of a submodel",
          "[submodels][gmm][mapping]") {
    Sides ids;
    const auto model = plates_in_submodels(ids);
    const auto first = [&](NodeNum node, SubmodelId submodel) {
        const auto faces = model->gmm().faces_of_node(node, submodel);
        REQUIRE(faces.size() == 1U);
        return static_cast<pycanha::MeshIndex>(faces.front());
    };
    REQUIRE(first(1, ROOT_SUBMODEL) == 0U);
    REQUIRE(first(1, ids.side_1) == 12U);
    REQUIRE(first(1, ids.side_2) == 13U);
    REQUIRE(model->gmm().faces_of_node(101, ids.side_1).empty());
}

namespace {

// The numbers and the submodel of side 1 of an item.
[[nodiscard]] std::pair<std::vector<NodeNum>, SubmodelId> side_1(
    ThermalModel& model, const std::string& name) {
    const ThermalMesh& mesh = model.gmm().get_item(name)->thermal_mesh();
    std::vector<NodeNum> numbers;
    numbers.reserve(mesh.get_number_of_pair_faces());
    for (pycanha::MeshIndex face = 0; face < mesh.get_number_of_pair_faces();
         ++face) {
        numbers.push_back(mesh.node_of(face % 3U, face / 3U, 1U));
    }
    return {numbers, mesh.get_node1_submodel()};
}

}  // namespace

TEST_CASE("geometry submodels: flatten moves the geometry with the network",
          "[submodels][gmm][flatten]") {
    Sides ids;
    const auto model = plates_in_submodels(ids);
    static_cast<void>(model->build_tmm_from_gmm());
    const auto mapping = model->flatten();

    // The largest number is 106, so ctr:1 is 1001 and plm:1 is 2001.
    REQUIRE(mapping.numbers.size() == 12U);
    REQUIRE_FALSE(model->gmm().mesh().has_submodel_nodes());
    REQUIRE(model->gmm().faces_of_node(2001).size() == 1U);
    REQUIRE(model->build_tmm_from_gmm().existing.in_place);
    REQUIRE(model->tmm().nodes().node_numbers().back() == 2006);

    model->unflatten(mapping);
    REQUIRE(side_1(*model, "second") ==
            std::pair{std::vector<NodeNum>{1, 2, 3, 4, 5, 6}, ids.side_1});
    REQUIRE(model->tmm().nodes().is_node(1, ids.side_1));
    REQUIRE(model->build_tmm_from_gmm().existing.in_place);
}

TEST_CASE("geometry submodels: flatten a geometry without a network",
          "[submodels][gmm][flatten]") {
    // A start and a step that skip a face, and a list.
    Sides ids;
    const auto model = plates_in_submodels(ids);
    const auto item = model->gmm().get_item("second");
    ThermalMesh mesh = item->thermal_mesh();
    mesh.set_node1_start(-2);
    mesh.set_node2_numbers({5, 5, NO_NODE, 7, 8, 9});
    item->set_thermal_mesh(std::move(mesh));
    ThermalMesh without_nodes;
    without_nodes.set_node1_submodel(ids.side_1);
    add_plate(*model, "without nodes", std::move(without_nodes), 2.0);

    const std::vector<SubmodelId> submodels{ids.side_1, ids.side_2};
    const std::vector<NodeNum> offsets{500, 600};
    const auto mapping = model->flatten(submodels, offsets);
    REQUIRE(side_1(*model, "second").first ==
            std::vector<NodeNum>{498, NO_NODE, 500, 501, 502, 503});
    REQUIRE(model->gmm().faces_of_node(605).size() == 2U);
    REQUIRE(model->gmm().faces_of_node(599).empty());

    model->unflatten(mapping);
    REQUIRE(
        side_1(*model, "second") ==
        std::pair{std::vector<NodeNum>{-2, NO_NODE, 0, 1, 2, 3}, ids.side_1});
    REQUIRE(model->gmm().faces_of_node(5, ids.side_2).size() == 2U);
    REQUIRE(model->gmm()
                .get_item("without nodes")
                ->thermal_mesh()
                .get_node1_submodel() == ids.side_1);
}

TEST_CASE("geometry submodels: a refused flatten changes nothing",
          "[submodels][gmm][flatten]") {
    Sides ids;
    const auto model = plates_in_submodels(ids);
    // ctr:1 on node 101 of the root, with no network yet; then plm without an
    // offset.
    REQUIRE_THROWS_AS(model->flatten(std::vector{ids.side_1, ids.side_2},
                                     std::vector<NodeNum>{100, 600}),
                      std::invalid_argument);
    static_cast<void>(model->build_tmm_from_gmm());
    REQUIRE_THROWS_AS(
        model->flatten(std::vector{ids.side_1}, std::vector<NodeNum>{500}),
        std::invalid_argument);
    REQUIRE(side_1(*model, "second").second == ids.side_1);
    REQUIRE(model->tmm().nodes().is_node(1, ids.side_1));
}

TEST_CASE("geometry submodels: numbers no node can have are refused",
          "[submodels][conduction][gmm]") {
    // In the root, the key of node 1 of submodel 1 would name that node.
    ThermalModel model("model");
    static_cast<void>(model.submodels().add("ctr"));
    add_plate(model, "plate",
              shell(pycanha::node_key::make(1, SubmodelId{1}), NO_NODE), 0.0);
    REQUIRE_THROWS_AS(model.build_tmm_from_gmm(), std::invalid_argument);
    REQUIRE_THROWS_AS(model.gmm().mesh(), std::invalid_argument);
}
