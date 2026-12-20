#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <memory>
#include <span>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/model_changed_error.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "solver_test_models.hpp"

namespace {

using pycanha::Entity;
using pycanha::GeneratedFormula;
using pycanha::Origin;
using pycanha::solvers::ModelChangedError;
using pycanha::solvers::steady::SteadyState;
using pycanha::solvers::transient::CrankNicolson;
using pycanha::test_models::Model;
namespace models = pycanha::test_models;
using Catch::Matchers::ContainsSubstring;

// A 4 x 4 plate whose node 6 dissipates the parameter `power`, plus a
// coupling GL(1,6) the builder made.
Model make_model() {
    auto model = models::make_plate(4, /*radiation=*/false);
    model->parameters().add_parameter("power", 5.0);
    model->formulas().add_formula("QI6", "power");
    const std::vector<pycanha::NodeNum> first{1};
    const std::vector<pycanha::NodeNum> second{6};
    const std::vector<double> value{0.25};
    static_cast<void>(model->conductive_couplings().add_couplings(
        std::span<const pycanha::NodeNum>(first),
        std::span<const pycanha::NodeNum>(second), value,
        pycanha::CouplingMerge::OVERWRITE, Origin::conduction_builder));
    return model;
}

// A transient solver of ten steps.
std::unique_ptr<CrankNicolson> make_transient(const Model& model) {
    auto solver = std::make_unique<CrankNicolson>(model);
    pycanha::solvers::Settings settings;
    settings.start_time = 0.0;
    settings.end_time = 100.0;
    settings.time_step = 10.0;
    settings.output_interval = 20.0;
    solver->set_settings(settings);
    return solver;
}

}  // namespace

TEST_CASE("initialize() compiles the formulas", "[formulas][initialize]") {
    const auto model = make_model();
    REQUIRE_FALSE(model->formulas().is_compiled_current());
    SteadyState steady(model);
    steady.initialize();
    REQUIRE(model->formulas().is_compiled_current());

    const auto transient_model = make_model();
    const auto transient = make_transient(transient_model);
    transient->initialize();
    REQUIRE(transient_model->formulas().is_compiled_current());
}

TEST_CASE("A formula added after initialize() runs without a compile",
          "[formulas][initialize]") {
    const auto model = make_model();
    SteadyState solver(model);
    solver.initialize();
    model->formulas().add_formula("QI7", "2 * power");
    REQUIRE(model->formulas().is_compiled_current());
    solver.solve();
    REQUIRE(model->nodes().get_qi(7) == Catch::Approx(10.0));

    REQUIRE(model->formulas().remove_formula("QI6"));
    static_cast<void>(model->nodes().set_qi(6, 1.0));
    solver.solve();
    REQUIRE(model->nodes().get_qi(6) == 1.0);
}

TEST_CASE("A change that is not an edit makes solve() ask for initialize()",
          "[formulas][initialize]") {
    const auto model = make_model();
    model->formulas().add_formula("QI7", "QI6 + 1");
    SteadyState solver(model);
    solver.initialize();
    solver.solve();

    SECTION("a formula moved") {
        REQUIRE(model->formulas().move_formula_to_end("QI6"));
    }
    SECTION("a parameter added") {
        model->parameters().add_parameter("other", 1.0);
    }
    SECTION("a formula whose target does not exist") {
        model->formulas().add_formula("GL(1,16)", "1.0");
        REQUIRE(model->formulas().remove_formula("GL(1,16)"));
    }
    REQUIRE_THROWS_AS(solver.solve(), ModelChangedError);
    REQUIRE_THROWS_WITH(solver.solve(), ContainsSubstring("formulas") &&
                                            ContainsSubstring("initialize()"));
    solver.initialize();
    solver.solve();
    REQUIRE(model->nodes().get_qi(6) == Catch::Approx(5.0));
}

TEST_CASE("A user value on a builder formula's target needs no compile",
          "[formulas][initialize]") {
    const auto model = make_model();
    auto& network = model->network();
    const std::vector<GeneratedFormula> generated{
        {.target = Entity::qr(network, 3), .expression = "2 * power"},
        {.target = Entity::gl(network, 1, 6), .expression = "power / 10"},
    };
    const auto report = model->formulas().add_generated_formulas(
        Origin::conduction_builder, generated);
    REQUIRE(report.added == 2U);
    const auto solver = make_transient(model);
    solver->initialize();

    static_cast<void>(model->nodes().set_qr(3, 4.0));
    model->conductive_couplings().set_coupling_value(1, 6, 0.75);
    REQUIRE(model->formulas().is_compiled_current());
    REQUIRE(model->formulas().size() == 1U);
    solver->solve();
    REQUIRE(model->nodes().get_qr(3) == 4.0);
    REQUIRE(model->conductive_couplings().get_coupling_value(1, 6) == 0.75);
}

TEST_CASE("A callback may edit the formulas during a solve",
          "[formulas][initialize]") {
    const auto model = make_model();
    SteadyState solver(model);
    solver.initialize();
    bool added = false;
    model->python_extern_callback_solver_loop = [&model, &added] {
        if (!added) {
            added = true;
            model->formulas().add_formula("QI8", "3 * power");
        }
    };
    model->python_callbacks_active = true;
    solver.solve();
    REQUIRE(added);
    REQUIRE(model->nodes().get_qi(8) == Catch::Approx(15.0));
}

TEST_CASE("A callback that changes the formulas otherwise stops the solve",
          "[formulas][initialize]") {
    const auto model = make_model();
    model->formulas().add_formula("QI7", "QI6 + 1");
    const auto solver = make_transient(model);
    solver->initialize();
    model->python_extern_callback_solver_loop = [&model] {
        static_cast<void>(model->formulas().move_formula_to_end("QI6"));
    };
    model->python_callbacks_active = true;
    REQUIRE_THROWS_AS(solver->solve(), ModelChangedError);

    model->python_callbacks_active = false;
    solver->initialize();
    solver->solve();
    REQUIRE(model->nodes().get_qi(7) == Catch::Approx(6.0));
}
