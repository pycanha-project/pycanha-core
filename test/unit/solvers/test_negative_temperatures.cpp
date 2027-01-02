#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

// No solve ends below 0 K. The equations have such solutions: T^4 is the same
// for a temperature and its negative, and a load can ask for them.

namespace {

using pycanha::Node;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::Settings;
using pycanha::solvers::Solver;
using pycanha::solvers::SolveStatus;
using pycanha::solvers::steady::SteadyState;
using pycanha::solvers::transient::CrankNicolson;

using Model = std::shared_ptr<ThermalMathematicalModel>;

// Node 3 with a load and 0.5 W/K to a boundary node.
Model make_node(double load, double sink_temperature) {
    auto model = std::make_shared<ThermalMathematicalModel>("node");
    Node node(3);
    node.set_T(300.0);
    node.set_C(10.0);
    model->add_node(node);
    Node sink(4);
    sink.set_type(pycanha::BOUNDARY_NODE);
    sink.set_T(sink_temperature);
    model->add_node(sink);
    model->nodes().set_qi(3, load);
    model->add_conductive_coupling(3, 4, 0.5);
    return model;
}

// The message of the std::runtime_error of solve(), empty without one.
std::string solve_error(Solver& solver) {
    solver.initialize();
    try {
        solver.solve();
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return {};
}

}  // namespace

TEST_CASE("A steady state below 0 K is an error", "[solver][steady]") {
    SteadyState solver(make_node(/*load=*/-200.0, /*sink_temperature=*/280.0));
    REQUIRE(solve_error(solver).contains("node 3 ends at -120 K"));
    REQUIRE_FALSE(solver.converged());
    REQUIRE(solver.report().status == SolveStatus::FAILED);
}

TEST_CASE("The negative root of a radiative model is an error",
          "[solver][steady]") {
    // The iteration stays on the side it starts from: without a load the node
    // goes to -3 K, which balances the 3 K of space as well as 3 K does.
    auto model = std::make_shared<ThermalMathematicalModel>("radiator");
    Node node(3);
    node.set_T(-200.0);
    model->add_node(node);
    Node space(4);
    space.set_type(pycanha::BOUNDARY_NODE);
    space.set_T(3.0);
    model->add_node(space);
    model->add_radiative_coupling(3, 4, 0.5);
    SteadyState solver(model);
    solver.set("max_iterations", 100);
    REQUIRE(solve_error(solver).contains("below absolute zero"));
    REQUIRE_FALSE(solver.converged());
}

TEST_CASE("A transient stops at the first step that ends below 0 K",
          "[solver][transient]") {
    const Model model = make_node(/*load=*/-200.0, /*sink_temperature=*/280.0);
    CrankNicolson solver(model);
    Settings settings;
    settings.end_time = 100.0;
    settings.time_step = 10.0;
    settings.output_interval = 10.0;
    solver.set_settings(settings);
    REQUIRE(solve_error(solver).contains("node 3 ends at"));
    REQUIRE_FALSE(solver.converged());
    REQUIRE(solver.report().status == SolveStatus::FAILED);

    // C dT/dt = G (T_balance - T), by steps: -120 K plus 420 K times 0.6^n.
    REQUIRE(model->time == 30.0);
    const auto& output = solver.output_model().T().values();
    REQUIRE(output(1, 0) == Catch::Approx(132.0));
    REQUIRE(output(2, 0) == Catch::Approx(31.2));
}

TEST_CASE("A temperature that is not a number is an error", "[solver]") {
    // Node 5 has a path of its own, so node 3 converges without it.
    const Model model = make_node(/*load=*/1.0, /*sink_temperature=*/280.0);
    Node node(5);
    node.set_T(300.0);
    node.set_C(10.0);
    model->add_node(node);
    model->add_conductive_coupling(5, 4, 0.5);
    model->nodes().set_qi(5, std::numeric_limits<double>::quiet_NaN());

    std::unique_ptr<Solver> solver;
    SECTION("Steady state") { solver = std::make_unique<SteadyState>(model); }
    SECTION("Transient") {
        solver = std::make_unique<CrankNicolson>(model);
        solver->set("end_time", 100.0);
        solver->set("time_step", 10.0);
    }
    REQUIRE(solve_error(*solver).contains(
        "the temperature of node 5 is not a finite number"));
    REQUIRE_FALSE(solver->converged());
    REQUIRE(solver->report().status == SolveStatus::FAILED);
}

TEST_CASE("A temperature of 0 K is no error", "[solver]") {
    SteadyState solver(make_node(/*load=*/0.0, /*sink_temperature=*/0.0));
    REQUIRE(solve_error(solver).empty());
    REQUIRE(solver.converged());
}
