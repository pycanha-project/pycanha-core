#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/model_changed_error.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/couplingsources.hpp"
#include "pycanha-core/tmm/networkmerge.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/nodesources.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

namespace {

using pycanha::BulkReport;
using pycanha::CouplingBlock;
using pycanha::CouplingMerge;
using pycanha::EntitiesHelper;
using pycanha::ExistingDataReport;
using pycanha::ExistingValues;
using pycanha::GeneratedFormula;
using pycanha::LostItems;
using pycanha::NodeAttribute;
using pycanha::NodeBatch;
using pycanha::NodeNum;
using pycanha::NodeOwners;
using pycanha::Origin;
using pycanha::SharedNodes;
using pycanha::ThermalMathematicalModel;
using pycanha::ThermalModel;
using pycanha::conduction::TmmBuildOptions;
using pycanha::gmm::ActiveSide;
using pycanha::gmm::BulkMaterial;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::Rectangle;
using pycanha::gmm::ThermalMesh;

constexpr double third = 1.0 / 3.0;

// A unit plate of unit bulk (conductivity, density, heat capacity and
// thickness 1) cut along its first direction at `dir1` and its second at
// `dir2`; nodes 1, 2, ... direction 1 fastest. A conductance reads as the
// shape factor and a capacity as the area.
[[nodiscard]] ThermalMesh plate_mesh(std::vector<double> dir1,
                                     std::vector<double> dir2 = {0.0, 1.0}) {
    ThermalMesh mesh(std::move(dir1), std::move(dir2));
    mesh.set_side1_material(
        std::make_shared<BulkMaterial>("unit", 1.0, 1.0, 1.0));
    mesh.set_side1_thick(1.0);
    mesh.set_node1_start(1);
    mesh.set_node1_step(1);
    mesh.set_conductive_active_side(ActiveSide::Side1);
    return mesh;
}

// A model whose geometry is one plate, meshed as given.
struct PlateModel {
    std::shared_ptr<ThermalMathematicalModel> tmm;
    std::unique_ptr<ThermalModel> model;
    std::shared_ptr<GeometryItem> plate;

    explicit PlateModel(ThermalMesh mesh)
        : tmm(std::make_shared<ThermalMathematicalModel>("plate")),
          model(std::make_unique<ThermalModel>(
              "plate", tmm,
              std::make_shared<pycanha::gmm::GeometryModel>("plate"))),
          plate(std::make_shared<GeometryItem>(
              "plate",
              Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
              std::move(mesh))) {
        model->gmm().add(plate);
    }

    [[nodiscard]] pycanha::conduction::TmmBuildReport build(
        const TmmBuildOptions& options = {}) const {
        return model->build_tmm_from_gmm(options);
    }
    pycanha::conduction::TmmBuildReport remesh(
        ThermalMesh mesh, const TmmBuildOptions& options = {}) {
        plate->set_thermal_mesh(std::move(mesh));
        return build(options);
    }
    pycanha::ConductiveCouplings& gl() { return tmm->conductive_couplings(); }
    pycanha::Nodes& nodes() { return tmm->nodes(); }
    pycanha::Formulas& formulas() { return tmm->formulas(); }
};

// The counts of a merge, in one comparable value.
struct Counts {
    std::size_t nodes_added = 0;
    std::size_t nodes_removed = 0;
    std::size_t nodes_released = 0;
    std::size_t nodes_shared = 0;
    std::size_t couplings_added = 0;
    std::size_t couplings_removed = 0;
    std::size_t user_values_kept = 0;
    std::size_t file_values_kept = 0;
    std::size_t values_replaced = 0;
    std::size_t formulas_removed = 0;
    std::size_t formulas_deleted = 0;
    std::size_t lost_items_dropped = 0;

    [[nodiscard]] bool operator==(const Counts&) const = default;
};

[[nodiscard]] Counts counts(const ExistingDataReport& report) {
    return {.nodes_added = report.nodes_added,
            .nodes_removed = report.nodes_removed,
            .nodes_released = report.nodes_released,
            .nodes_shared = report.nodes_shared,
            .couplings_added = report.couplings_added,
            .couplings_removed = report.couplings_removed,
            .user_values_kept = report.user_values_kept,
            .file_values_kept = report.file_values_kept,
            .values_replaced = report.values_replaced,
            .formulas_removed = report.formulas_removed,
            .formulas_deleted = report.formulas_deleted,
            .lost_items_dropped = report.lost_items_dropped};
}

// Adds nodes of one type, as `source`, at temperature `temperature`.
BulkReport add_nodes(pycanha::Nodes& nodes, char type,
                     const std::vector<NodeNum>& numbers, double temperature,
                     Origin source = Origin::user) {
    const std::vector<double> temperatures(numbers.size(), temperature);
    return nodes.add_nodes(NodeBatch{.type = type,
                                     .numbers = numbers,
                                     .temperature = temperatures,
                                     .source = source});
}

// One conductive coupling written as `source`.
BulkReport add_coupling(pycanha::ConductiveCouplings& couplings, NodeNum first,
                        NodeNum second, double value, Origin source) {
    const std::array<NodeNum, 1> firsts{first};
    const std::array<NodeNum, 1> seconds{second};
    const std::array<double, 1> values{value};
    return couplings.add_couplings(firsts, seconds, values,
                                   CouplingMerge::OVERWRITE, source);
}

// The same model built from a 3-node chain, then given data of the user and
// of a file: a user boundary node 100 coupled to node 2, a file node 200
// coupled to node 1, a user value on the builder's coupling (1, 2), and a
// user and a file formula.
[[nodiscard]] std::unique_ptr<PlateModel> chain_with_user_data() {
    auto plate = std::make_unique<PlateModel>(plate_mesh({0.0, 0.5, 1.0}));
    static_cast<void>(plate->build());
    static_cast<void>(add_nodes(plate->nodes(), 'B', {100}, 10.0));
    const std::vector<NodeNum> file_node{200};
    const std::vector<double> file_temperature{20.0};
    const std::vector<double> file_capacity{4.0};
    static_cast<void>(plate->nodes().add_nodes(
        NodeBatch{.type = 'D',
                  .numbers = file_node,
                  .temperature = file_temperature,
                  .capacity = file_capacity,
                  .source = Origin::esatan_tmm_reader}));
    static_cast<void>(
        add_coupling(plate->gl(), 1, 200, 0.3, Origin::esatan_tmm_reader));
    plate->gl().add_coupling(2, 100, 0.5);
    plate->gl().set_coupling_value(1, 2, 7.0);
    plate->tmm->parameters().add_parameter("k", 0.25);
    plate->formulas().add_formula("GL(2,100)", "2 * k");
    const EntitiesHelper entities(*plate->tmm);
    const std::array<GeneratedFormula, 1> file_formula{GeneratedFormula{
        .target = entities.conductive_coupling(1, 200), .expression = "k"}};
    static_cast<void>(plate->formulas().add_generated_formulas(
        Origin::esatan_tmm_reader, file_formula));
    return plate;
}

// Every stored value, source and node of two models, compared exactly.
[[nodiscard]] bool same_blocks(ThermalMathematicalModel& first,
                               ThermalMathematicalModel& second) {
    for (const auto block :
         {CouplingBlock::dd, CouplingBlock::db, CouplingBlock::bb}) {
        auto& a = first.conductive_couplings().matrices();
        auto& b = second.conductive_couplings().matrices();
        a.compress();
        b.compress();
        const auto& left = a.sparse(block);
        const auto& right = b.sparse(block);
        const auto stored = static_cast<std::size_t>(left.nonZeros());
        if (left.rows() != right.rows() || left.cols() != right.cols() ||
            left.nonZeros() != right.nonZeros()) {
            return false;
        }
        const std::span<const int> outer_a(
            left.outerIndexPtr(), static_cast<std::size_t>(left.rows()) + 1U);
        const std::span<const int> outer_b(
            right.outerIndexPtr(), static_cast<std::size_t>(right.rows()) + 1U);
        const std::span<const int> inner_a(left.innerIndexPtr(), stored);
        const std::span<const int> inner_b(right.innerIndexPtr(), stored);
        const std::span<const double> values_a(left.valuePtr(), stored);
        const std::span<const double> values_b(right.valuePtr(), stored);
        const auto sources_a = a.sources(block).laid_out();
        const auto sources_b = b.sources(block).laid_out();
        if (!std::ranges::equal(outer_a, outer_b) ||
            !std::ranges::equal(inner_a, inner_b) ||
            !std::ranges::equal(values_a, values_b) ||
            !std::ranges::equal(sources_a, sources_b)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool same_nodes(ThermalMathematicalModel& first,
                              ThermalMathematicalModel& second) {
    const pycanha::Nodes& a = first.nodes();
    const pycanha::Nodes& b = second.nodes();
    if (a.node_numbers() != b.node_numbers() ||
        a.get_num_diff_nodes() != b.get_num_diff_nodes()) {
        return false;
    }
    const std::array<NodeAttribute, 7> values{
        NodeAttribute::T, NodeAttribute::C,  NodeAttribute::QI,
        NodeAttribute::A, NodeAttribute::FX, NodeAttribute::FY,
        NodeAttribute::FZ};
    const std::array<NodeAttribute, 5> makers{
        NodeAttribute::T, NodeAttribute::C, NodeAttribute::A, NodeAttribute::FX,
        NodeAttribute::QI};
    const auto same_values = [&a, &b](NodeAttribute attribute) {
        return a.get_values(attribute) == b.get_values(attribute);
    };
    const auto same_makers = [&a, &b, &makers](NodeNum number) {
        return a.owners(number) == b.owners(number) &&
               std::ranges::all_of(makers, [&](NodeAttribute attribute) {
                   return a.source(number, attribute) ==
                          b.source(number, attribute);
               });
    };
    return std::ranges::all_of(values, same_values) &&
           std::ranges::all_of(a.node_numbers(), same_makers);
}

[[nodiscard]] pycanha::solvers::Settings steady_settings() {
    pycanha::solvers::Settings settings;
    settings.max_iterations = 100;
    settings.tolerance = 1e-9;
    return settings;
}

}  // namespace

// ---------------------------------------------------------------------------
// A remesh with data of the user and of a file
// ---------------------------------------------------------------------------

TEST_CASE("rebuild: a remesh adds the new nodes and couplings",
          "[conduction][rebuild]") {
    auto plate = chain_with_user_data();
    const auto report = plate->remesh(plate_mesh({0.0, third, 2 * third, 1.0}));

    REQUIRE(report.existing.merged);
    REQUIRE(counts(report.existing) == Counts{.nodes_added = 1,
                                              .couplings_added = 1,
                                              .user_values_kept = 1});
    REQUIRE(report.nodes_created == 3U);
    REQUIRE(report.conductors_created == 2U);
    REQUIRE(plate->nodes().get_C(3) == Catch::Approx(third));
    REQUIRE(plate->gl().get_coupling_value(2, 3) == Catch::Approx(3.0));
    REQUIRE(plate->gl().source(2, 3) == Origin::conduction_builder);
}

TEST_CASE("rebuild: a remesh keeps the user's and the file's values",
          "[conduction][rebuild]") {
    auto plate = chain_with_user_data();
    static_cast<void>(plate->remesh(plate_mesh({0.0, third, 2 * third, 1.0})));

    REQUIRE(plate->gl().get_coupling_value(1, 2) == 7.0);
    REQUIRE(plate->gl().source(1, 2) == Origin::user);
    REQUIRE(plate->gl().get_coupling_value(1, 200) == 0.3);
    REQUIRE(plate->gl().source(1, 200) == Origin::esatan_tmm_reader);
    REQUIRE(plate->gl().get_coupling_value(2, 100) == 0.5);
    REQUIRE(plate->nodes().get_C(200) == 4.0);
    REQUIRE(plate->nodes().get_type(100) == 'B');
    REQUIRE(plate->nodes().get_T(100) == 10.0);
}

TEST_CASE("rebuild: a remesh keeps the user's and the file's formulas",
          "[conduction][rebuild]") {
    auto plate = chain_with_user_data();
    static_cast<void>(plate->remesh(plate_mesh({0.0, third, 2 * third, 1.0})));

    REQUIRE(plate->formulas().size() == 2U);
    REQUIRE(plate->formulas().contains("GL(2,100)"));
    REQUIRE(plate->formulas().contains("GL(1,200)"));
    plate->formulas().apply_formulas();
    REQUIRE(plate->gl().get_coupling_value(2, 100) == Catch::Approx(0.5));
    REQUIRE(plate->gl().get_coupling_value(1, 200) == Catch::Approx(0.25));
}

TEST_CASE("rebuild: the nodes made again keep their temperature",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    TmmBuildOptions options;
    options.initial_temperature = 280.0;
    static_cast<void>(plate.build(options));
    REQUIRE(plate.nodes().set_T(1, 300.0));
    options.initial_temperature = 250.0;
    static_cast<void>(
        plate.remesh(plate_mesh({0.0, third, 2 * third, 1.0}), options));

    REQUIRE(plate.nodes().get_T(1) == 300.0);
    REQUIRE(plate.nodes().get_T(2) == 280.0);
    REQUIRE(plate.nodes().get_T(3) == 250.0);
    REQUIRE(plate.nodes().get_C(1) == Catch::Approx(third));
    REQUIRE(plate.nodes().get_fx(1) == Catch::Approx(third / 2.0));
}

// ---------------------------------------------------------------------------
// What the builder no longer makes
// ---------------------------------------------------------------------------

TEST_CASE("rebuild: stale generated nodes, couplings and formulas go",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, third, 2 * third, 1.0}));
    static_cast<void>(plate.build());
    static_cast<void>(plate.tmm->add_radiative_couplings(
        std::vector<NodeNum>{2}, std::vector<NodeNum>{3},
        std::vector<double>{0.1}, CouplingMerge::OVERWRITE, Origin::radiative));
    const std::array<GeneratedFormula, 1> builder_formula{GeneratedFormula{
        .target = EntitiesHelper(*plate.tmm).conductive_coupling(1, 2),
        .expression = "3.0"}};
    static_cast<void>(plate.formulas().add_generated_formulas(
        Origin::conduction_builder, builder_formula));

    const auto report = plate.remesh(plate_mesh({0.0, 0.5, 1.0}));
    REQUIRE(counts(report.existing) == Counts{.nodes_removed = 1,
                                              .couplings_removed = 2,
                                              .formulas_removed = 1});
    REQUIRE_FALSE(plate.nodes().is_node(3));
    REQUIRE(plate.formulas().size() == 0U);
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(2.0));
    REQUIRE(
        plate.tmm->radiative_couplings().matrices().get_num_total_couplings() ==
        0);
}

TEST_CASE("rebuild: a coupling the builder no longer makes goes",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    static_cast<void>(plate.build());
    TmmBuildOptions options;
    options.intra_primitive_conductors = false;
    const auto report = plate.build(options);

    REQUIRE(counts(report.existing) == Counts{.couplings_removed = 1});
    REQUIRE_FALSE(plate.gl().source(1, 2).has_value());
    REQUIRE(plate.nodes().get_num_nodes() == 2);
}

TEST_CASE("rebuild: builder nodes in both blocks go in one pass",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.25, 0.5, 0.75, 1.0}));
    static_cast<void>(plate.build());
    REQUIRE(plate.nodes().set_type(4, 'B'));
    static_cast<void>(add_nodes(plate.nodes(), 'B', {100}, 5.0));
    plate.gl().add_coupling(1, 100, 0.4);
    plate.gl().add_coupling(2, 100, 0.6);
    static_cast<void>(plate.tmm->add_radiative_couplings(
        std::vector<NodeNum>{2}, std::vector<NodeNum>{4},
        std::vector<double>{0.1}, CouplingMerge::OVERWRITE, Origin::radiative));

    const auto report = plate.remesh(plate_mesh({0.0, 0.5, 1.0}));
    REQUIRE(counts(report.existing) ==
            Counts{.nodes_removed = 2, .couplings_removed = 3});
    REQUIRE(plate.nodes().node_numbers() == std::vector<NodeNum>{1, 2, 100});
    REQUIRE(plate.gl().get_coupling_value(1, 100) == 0.4);
    REQUIRE(plate.gl().get_coupling_value(2, 100) == 0.6);
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(2.0));
}

// ---------------------------------------------------------------------------
// The values option
// ---------------------------------------------------------------------------

namespace {

// A 3-node chain where the user set the builder's coupling (1, 2) to 0, its
// coupling (2, 3) to 5 with a formula, the capacity of node 1 to 0 and the
// capacity of node 2 to 9; then rebuilt unchanged with `values`.
[[nodiscard]] std::pair<std::unique_ptr<PlateModel>, ExistingDataReport>
rebuilt_over_user_values(ExistingValues values) {
    auto plate =
        std::make_unique<PlateModel>(plate_mesh({0.0, third, 2 * third, 1.0}));
    static_cast<void>(plate->build());
    plate->gl().set_coupling_value(1, 2, 0.0);
    plate->gl().set_coupling_value(2, 3, 5.0);
    plate->tmm->parameters().add_parameter("k", 5.0);
    plate->formulas().add_formula("GL(2,3)", "k");
    REQUIRE(plate->nodes().set_C(1, 0.0));
    REQUIRE(plate->nodes().set_C(2, 9.0));
    TmmBuildOptions options;
    options.existing.values = values;
    const auto report = plate->build(options);
    return {std::move(plate), report.existing};
}

}  // namespace

TEST_CASE("rebuild: keep leaves every user value and formula",
          "[conduction][rebuild]") {
    auto [plate, report] = rebuilt_over_user_values(ExistingValues::keep);
    REQUIRE(counts(report) == Counts{.user_values_kept = 4});
    REQUIRE(plate->gl().get_coupling_value(1, 2) == 0.0);
    REQUIRE(plate->gl().get_coupling_value(2, 3) == 5.0);
    REQUIRE(plate->nodes().get_C(1) == 0.0);
    REQUIRE(plate->nodes().get_C(2) == 9.0);
    REQUIRE(plate->formulas().contains("GL(2,3)"));
}

TEST_CASE("rebuild: replace_zero replaces the zeros only",
          "[conduction][rebuild]") {
    auto [plate, report] =
        rebuilt_over_user_values(ExistingValues::replace_zero);
    REQUIRE(counts(report) ==
            Counts{.user_values_kept = 2, .values_replaced = 2});
    REQUIRE(plate->gl().get_coupling_value(1, 2) == Catch::Approx(3.0));
    REQUIRE(plate->gl().source(1, 2) == Origin::conduction_builder);
    REQUIRE(plate->gl().get_coupling_value(2, 3) == 5.0);
    REQUIRE(plate->nodes().get_C(1) == Catch::Approx(third));
    REQUIRE(plate->nodes().get_C(2) == 9.0);
    REQUIRE(plate->formulas().contains("GL(2,3)"));
}

TEST_CASE("rebuild: replace_all replaces every value and deletes formulas",
          "[conduction][rebuild]") {
    auto [plate, report] =
        rebuilt_over_user_values(ExistingValues::replace_all);
    REQUIRE(counts(report) ==
            Counts{.values_replaced = 4, .formulas_deleted = 1});
    REQUIRE(plate->gl().get_coupling_value(1, 2) == Catch::Approx(3.0));
    REQUIRE(plate->gl().get_coupling_value(2, 3) == Catch::Approx(3.0));
    REQUIRE(plate->gl().source(2, 3) == Origin::conduction_builder);
    REQUIRE(plate->nodes().get_C(2) == Catch::Approx(third));
    REQUIRE(plate->nodes().source(2, NodeAttribute::C) ==
            Origin::conduction_builder);
    REQUIRE_FALSE(plate->formulas().contains("GL(2,3)"));
}

TEST_CASE("rebuild: the values option treats file values as user values",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    static_cast<void>(plate.build());
    static_cast<void>(
        add_coupling(plate.gl(), 1, 2, 0.0, Origin::esatan_tmm_reader));
    TmmBuildOptions options;
    REQUIRE(counts(plate.build(options).existing) ==
            Counts{.file_values_kept = 1});
    options.existing.values = ExistingValues::replace_zero;
    REQUIRE(counts(plate.build(options).existing) ==
            Counts{.values_replaced = 1});
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(2.0));
}

// ---------------------------------------------------------------------------
// Lost items
// ---------------------------------------------------------------------------

namespace {

// A 3-node chain with a user boundary node 100 coupled to node 3, a user
// formula that reads T3 and one on the builder's coupling (2, 3): all lost
// when a remesh to two nodes removes node 3.
[[nodiscard]] std::unique_ptr<PlateModel> chain_with_lost_items() {
    auto plate =
        std::make_unique<PlateModel>(plate_mesh({0.0, third, 2 * third, 1.0}));
    static_cast<void>(plate->build());
    static_cast<void>(add_nodes(plate->nodes(), 'B', {100}, 5.0));
    plate->gl().add_coupling(3, 100, 0.5);
    plate->formulas().add_formula("QI100", "0.1 * T3");
    plate->formulas().add_formula("GL(2,3)", "4.0");
    return plate;
}

}  // namespace

TEST_CASE("rebuild: a lost item raises and nothing is written",
          "[conduction][rebuild]") {
    auto plate = chain_with_lost_items();
    REQUIRE_THROWS_AS(plate->remesh(plate_mesh({0.0, 0.5, 1.0})),
                      std::invalid_argument);
    REQUIRE(plate->nodes().is_node(3));
    REQUIRE(plate->nodes().get_C(1) == Catch::Approx(third));
    REQUIRE(plate->gl().get_coupling_value(3, 100) == 0.5);
    REQUIRE(plate->formulas().size() == 2U);
    REQUIRE(plate->gl().get_coupling_value(1, 2) == Catch::Approx(3.0));
}

TEST_CASE("rebuild: drop removes the lost items", "[conduction][rebuild]") {
    auto plate = chain_with_lost_items();
    TmmBuildOptions options;
    options.existing.lost_items = LostItems::drop;
    const auto report = plate->remesh(plate_mesh({0.0, 0.5, 1.0}), options);

    REQUIRE(counts(report.existing) == Counts{.nodes_removed = 1,
                                              .couplings_removed = 1,
                                              .lost_items_dropped = 3});
    REQUIRE_FALSE(plate->nodes().is_node(3));
    REQUIRE(plate->formulas().size() == 0U);
    REQUIRE(plate->nodes().is_node(100));
    REQUIRE_FALSE(plate->gl().source(2, 100).has_value());
}

TEST_CASE(
    "rebuild: a formula on a coupling the builder no longer makes is lost",
    "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    static_cast<void>(plate.build());
    plate.formulas().add_formula("GL(1,2)", "4.0");
    TmmBuildOptions options;
    options.intra_primitive_conductors = false;
    REQUIRE_THROWS_AS(plate.build(options), std::invalid_argument);
    REQUIRE(plate.gl().source(1, 2).has_value());

    options.existing.lost_items = LostItems::drop;
    REQUIRE(counts(plate.build(options).existing) ==
            Counts{.couplings_removed = 1, .lost_items_dropped = 1});
    REQUIRE(plate.formulas().size() == 0U);
}

// ---------------------------------------------------------------------------
// Shared and released nodes
// ---------------------------------------------------------------------------

TEST_CASE("rebuild: a node the user also made raises by default",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    static_cast<void>(add_nodes(plate.nodes(), 'B', {2}, 3.0));
    REQUIRE_THROWS_AS(plate.build(), std::invalid_argument);
    REQUIRE(plate.nodes().get_num_nodes() == 1);
    REQUIRE(plate.gl().matrices().get_num_total_couplings() == 0);
}

TEST_CASE("rebuild: a shared node keeps its type and the user's values",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    static_cast<void>(add_nodes(plate.nodes(), 'B', {2}, 3.0));
    TmmBuildOptions options;
    options.existing.shared_nodes = SharedNodes::share;
    const auto report = plate.build(options);

    REQUIRE(counts(report.existing) ==
            Counts{.nodes_added = 1, .nodes_shared = 1, .couplings_added = 1});
    REQUIRE(plate.nodes().get_type(2) == 'B');
    REQUIRE(plate.nodes().get_T(2) == 3.0);
    REQUIRE(plate.nodes().owners(2) ==
            NodeOwners{.geometry = true, .user = true});
    REQUIRE(plate.nodes().get_C(2) == Catch::Approx(0.5));
    REQUIRE(plate.gl().matrices().get_num_diff_bound_couplings() == 1);
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(2.0));
}

TEST_CASE("rebuild: a node the builder leaves stays as the user's",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    static_cast<void>(add_nodes(plate.nodes(), 'B', {2}, 3.0));
    TmmBuildOptions options;
    options.existing.shared_nodes = SharedNodes::share;
    static_cast<void>(plate.build(options));
    const auto report = plate.remesh(plate_mesh({0.0, 1.0}), options);

    REQUIRE(counts(report.existing) ==
            Counts{.nodes_released = 1, .couplings_removed = 1});
    REQUIRE(plate.nodes().owners(2) == NodeOwners{.user = true});
    REQUIRE(plate.nodes().get_C(2) == 0.0);
    REQUIRE(plate.nodes().get_fx(2) == 0.0);
    REQUIRE(plate.nodes().source(2, NodeAttribute::C) == Origin::none);
    REQUIRE(plate.nodes().source(2, NodeAttribute::FX) == Origin::none);
    REQUIRE(plate.nodes().get_T(2) == 3.0);
}

TEST_CASE("rebuild: a first build merges with a file network",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    static_cast<void>(add_nodes(plate.nodes(), 'D', {10, 11}, 20.0,
                                Origin::esatan_tmm_reader));
    static_cast<void>(
        add_coupling(plate.gl(), 10, 11, 0.7, Origin::esatan_tmm_reader));
    const auto report = plate.build();

    REQUIRE(counts(report.existing) ==
            Counts{.nodes_added = 2, .couplings_added = 1});
    REQUIRE(plate.nodes().node_numbers() == std::vector<NodeNum>{1, 2, 10, 11});
    REQUIRE(plate.gl().get_coupling_value(10, 11) == 0.7);
    REQUIRE(plate.gl().source(10, 11) == Origin::esatan_tmm_reader);
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(2.0));
}

// ---------------------------------------------------------------------------
// Solvers and exactness
// ---------------------------------------------------------------------------

TEST_CASE("rebuild: a solver needs initialize() again after a rebuild",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    static_cast<void>(plate.build());
    static_cast<void>(add_nodes(plate.nodes(), 'B', {100}, 300.0));
    plate.gl().add_coupling(2, 100, 1.0);
    pycanha::solvers::steady::SteadyState solver(plate.tmm);
    solver.set_settings(steady_settings());
    solver.initialize();
    solver.solve();

    static_cast<void>(plate.remesh(plate_mesh({0.0, third, 2 * third, 1.0})));
    REQUIRE_THROWS_AS(solver.solve(), pycanha::solvers::ModelChangedError);
    solver.initialize();
    solver.solve();
    REQUIRE(plate.nodes().get_T(3) == Catch::Approx(300.0));
}

TEST_CASE("rebuild: an unchanged gmm without user data is a fresh build",
          "[conduction][rebuild]") {
    const auto mesh = [] {
        return plate_mesh({0.0, 0.25, 0.5, 0.75, 1.0}, {0.0, 0.5, 1.0});
    };
    const PlateModel rebuilt(mesh());
    static_cast<void>(rebuilt.build());
    const auto report = rebuilt.build();
    const PlateModel fresh(mesh());
    static_cast<void>(fresh.build());

    REQUIRE(counts(report.existing) == Counts{});
    REQUIRE(same_blocks(*rebuilt.tmm, *fresh.tmm));
    REQUIRE(same_nodes(*rebuilt.tmm, *fresh.tmm));
}

TEST_CASE("rebuild: with user values it is a fresh build plus the same writes",
          "[conduction][rebuild]") {
    const auto mesh = [] {
        return plate_mesh({0.0, 0.25, 0.5, 0.75, 1.0}, {0.0, 0.5, 1.0});
    };
    const auto write = [](PlateModel& plate) {
        plate.gl().set_coupling_value(1, 2, 9.0);
        plate.gl().set_coupling_value(6, 7, 0.0);
        static_cast<void>(add_nodes(plate.nodes(), 'B', {100}, 250.0));
        plate.gl().add_coupling(3, 100, 0.8);
        REQUIRE(plate.nodes().set_C(5, 2.0));
        REQUIRE(plate.nodes().set_qi(4, 1.5));
    };
    PlateModel rebuilt(mesh());
    static_cast<void>(rebuilt.build());
    write(rebuilt);
    const auto report = rebuilt.build();
    PlateModel fresh(mesh());
    static_cast<void>(fresh.build());
    write(fresh);

    REQUIRE(counts(report.existing) == Counts{.user_values_kept = 3});
    REQUIRE(same_blocks(*rebuilt.tmm, *fresh.tmm));
    REQUIRE(same_nodes(*rebuilt.tmm, *fresh.tmm));
}

// ---------------------------------------------------------------------------
// Refused calls
// ---------------------------------------------------------------------------

TEST_CASE("rebuild: refused during a solve", "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    static_cast<void>(plate.build());
    plate.nodes().enter_solve();
    REQUIRE_THROWS_AS(plate.build(), std::logic_error);
    plate.nodes().leave_solve();
    REQUIRE(plate.nodes().get_num_nodes() == 2);
}

TEST_CASE("rebuild: a malformed network is refused before any write",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    static_cast<void>(plate.build());
    const std::vector<NodeNum> numbers{3, 2};
    const std::vector<double> zeros(2, 0.0);
    const std::array<NodeBatch, 1> batches{
        NodeBatch{.numbers = numbers,
                  .temperature = zeros,
                  .capacity = zeros,
                  .fx = zeros,
                  .fy = zeros,
                  .fz = zeros,
                  .source = Origin::conduction_builder}};
    const std::array<pycanha::CouplingChunk, 1> chunks{};
    REQUIRE_THROWS_AS(pycanha::detail::merge_generated_network(
                          *plate.tmm, batches, chunks,
                          Origin::conduction_builder, {}, "test"),
                      std::logic_error);
    REQUIRE(plate.nodes().node_numbers() == std::vector<NodeNum>{1, 2});
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(2.0));
}
