#include <Eigen/Core>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <cmath>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

// Groups of nodes whose temperatures nothing sets. Their couplings are 0.1 and
// 0.3 W/K: rounding then leaves a tiny pivot and not a zero, so a Cholesky
// factorization does not see that the matrix is singular.

namespace {

using pycanha::LookupTable1D;
using pycanha::Node;
using pycanha::NodeNum;
using pycanha::ROOT_SUBMODEL;
using pycanha::SubmodelId;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::Backend;
using pycanha::solvers::Factorization;
using pycanha::solvers::Settings;
using pycanha::solvers::Solver;
using pycanha::solvers::Storage;
using pycanha::solvers::steady::SteadyState;
using pycanha::solvers::transient::CrankNicolson;

using Model = std::shared_ptr<ThermalMathematicalModel>;
using Group = std::vector<std::pair<NodeNum, SubmodelId>>;

void add_node(const Model& model, int number, double capacity,
              double load = 0.0) {
    Node node(number);
    node.set_T(300.0);
    node.set_C(capacity);
    model->add_node(node);
    model->nodes().set_qi(number, load);
}

// Nodes 1, 2 and 3 in a chain, with 1 W in node 1 and `path` W/K from node 3
// to a boundary node at 280 K. Node 4 has a path of its own.
Model make_chain(double path, double capacity) {
    auto model = std::make_shared<ThermalMathematicalModel>("chain");
    add_node(model, 1, capacity, 1.0);
    add_node(model, 2, capacity);
    add_node(model, 3, capacity);
    add_node(model, 4, 50.0, 1.0);
    Node sink(9);
    sink.set_type(pycanha::BOUNDARY_NODE);
    sink.set_T(280.0);
    model->add_node(sink);
    model->add_conductive_coupling(1, 2, 0.1);
    model->add_conductive_coupling(2, 3, 0.3);
    model->add_conductive_coupling(3, 9, path);
    model->add_conductive_coupling(4, 9, 1.0);
    return model;
}

// Every configuration of this build for a model without radiative couplings.
std::vector<Settings> configurations() {
    std::vector<Settings> all;
    const auto add = [&all](Storage storage, Backend backend, bool reuse) {
        for (const auto form : {Factorization::LU, Factorization::CHOLESKY}) {
            Settings settings;
            settings.storage = storage;
            settings.backend = backend;
            settings.factorization = form;
            settings.reuse_factors = reuse;
            all.push_back(settings);
        }
    };
    for (const auto storage : {Storage::SPARSE, Storage::DENSE}) {
        add(storage, Backend::EIGEN, false);
    }
    if (pycanha::MKL_ENABLED) {
        for (const bool reuse : {false, true}) {
            add(Storage::SPARSE, Backend::PARDISO, reuse);
            add(Storage::DENSE, Backend::LAPACK, reuse);
        }
    }
    if (pycanha::solvers::accelerate_available()) {
        add(Storage::SPARSE, Backend::ACCELERATE, false);
    }
    return all;
}

std::unique_ptr<Solver> make_solver(const Model& model, bool transient,
                                    Settings settings = {}) {
    std::unique_ptr<Solver> solver;
    if (transient) {
        settings.end_time = 100.0;
        settings.time_step = 10.0;
        solver = std::make_unique<CrankNicolson>(model);
    } else {
        solver = std::make_unique<SteadyState>(model);
    }
    solver->set_settings(settings);
    return solver;
}

// The message of the std::runtime_error of solve(), empty without one.
std::string solve_error(Solver& solver) {
    try {
        solver.solve();
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return {};
}

// GL(3,9) as a table of the time: open until 40 s and closed from 50 s on.
void close_path_at_50_s(const Model& model) {
    model->parameters().add_table(
        "path", LookupTable1D(Eigen::Vector3d(0.0, 40.0, 50.0),
                              Eigen::Vector3d(0.5, 0.5, 0.0)));
    model->formulas().add_formula("GL(3,9)", "path(time)");
}

}  // namespace

TEST_CASE("A network lists its isolated groups", "[tmm][isolated]") {
    const Model model = make_chain(/*path=*/0.0, /*capacity=*/0.0);
    auto& network = model->network();
    const Group chain{
        {1, ROOT_SUBMODEL}, {2, ROOT_SUBMODEL}, {3, ROOT_SUBMODEL}};
    REQUIRE(network.isolated_groups() == std::vector<Group>{chain});

    // A coupling of 0 is no path, whichever its kind.
    model->add_radiative_coupling(2, 9, 0.0);
    REQUIRE(network.isolated_groups().size() == 1);
    model->radiative_couplings().set_coupling_value(2, 9, 0.01);
    REQUIRE(network.isolated_groups().empty());
    model->radiative_couplings().set_coupling_value(2, 9, 0.0);

    // A node with capacity holds its group in a transient only.
    model->nodes().set_C(2, 5.0);
    REQUIRE(network.isolated_groups(/*transient=*/true).empty());
    REQUIRE(network.isolated_groups() == std::vector<Group>{chain});

    // Nodes without any coupling, also right after they are added.
    add_node(model, 7, 0.0);
    REQUIRE(network.isolated_groups(/*transient=*/true) ==
            std::vector<Group>{{{7, ROOT_SUBMODEL}}});
    REQUIRE(network.isolated_groups().size() == 2);
}

TEST_CASE("Isolated groups name the submodel of their nodes",
          "[tmm][isolated][submodel]") {
    const Model model = make_chain(/*path=*/1.0, /*capacity=*/0.0);
    const SubmodelId panel = model->nodes().add_submodel("panel");
    Node node(1);
    node.set_T(300.0);
    model->network().add_node(node, panel);
    REQUIRE(model->network().isolated_groups() ==
            std::vector<Group>{{{1, panel}}});
}

TEST_CASE("initialize() warns about isolated nodes", "[solver][isolated]") {
    const bool transient = GENERATE(false, true);
    INFO((transient ? "transient" : "steady"));
    const Model model = make_chain(/*path=*/0.0, /*capacity=*/0.0);
    const auto solver = make_solver(model, transient);
    REQUIRE_NOTHROW(solver->initialize());
    REQUIRE(solver->report().warnings.size() == 1);
    const std::string& warning = solver->report().warnings.front();
    INFO(warning);
    REQUIRE(warning.contains("3 of 4 nodes"));
    REQUIRE(warning.contains("node 1)"));

    // None in the good model.
    model->conductive_couplings().set_coupling_value(3, 9, 0.5);
    solver->initialize();
    REQUIRE(solver->report().warnings.empty());
    solver->solve();
    REQUIRE(solver->converged());
    REQUIRE(model->nodes().get_T(3) == Catch::Approx(282.0));
}

TEST_CASE("initialize() looks for isolated nodes after the formulas",
          "[solver][isolated][formulas]") {
    SECTION("a coupling") {
        const bool transient = GENERATE(false, true);
        const Model model = make_chain(/*path=*/0.0, /*capacity=*/0.0);
        model->parameters().add_parameter("path", 0.5);
        model->formulas().add_formula("GL(3,9)", "path");
        const auto solver = make_solver(model, transient);
        solver->initialize();
        REQUIRE(solver->report().warnings.empty());
        REQUIRE(model->conductive_couplings().get_coupling_value(3, 9) == 0.5);
        model->parameters().set_parameter("path", 0.0);
        solver->initialize();
        REQUIRE(solver->report().warnings.size() == 1);
    }
    SECTION("a capacity") {
        const Model model = make_chain(/*path=*/0.0, /*capacity=*/0.0);
        model->parameters().add_parameter("mass", 20.0);
        model->formulas().add_formula("C2", "mass");
        const auto solver = make_solver(model, /*transient=*/true);
        solver->initialize();
        REQUIRE(solver->report().warnings.empty());
    }
    SECTION("at the start time of a transient") {
        const Model model = make_chain(/*path=*/0.0, /*capacity=*/0.0);
        close_path_at_50_s(model);
        model->time = 80.0;
        const auto solver = make_solver(model, /*transient=*/true);
        solver->initialize();
        REQUIRE(solver->report().warnings.empty());
    }
}

TEST_CASE("A callback can open the path of isolated nodes",
          "[solver][transient][isolated]") {
    Settings settings = GENERATE(from_range(configurations()));
    settings.check_isolated_nodes = GENERATE(false, true);
    INFO(settings.to_string());
    const Model model = make_chain(/*path=*/0.0, /*capacity=*/0.0);
    model->python_extern_callback_solver_loop = [tmm = model.get()]() {
        tmm->conductive_couplings().set_coupling_value(3, 9, 0.5);
    };
    model->python_callbacks_active = true;
    const auto solver = make_solver(model, /*transient=*/true, settings);
    solver->initialize();
    REQUIRE(solver->report().warnings.size() == 1);
    solver->solve();
    REQUIRE(solver->converged());
    REQUIRE(model->nodes().get_T(1) ==
            Catch::Approx(280.0 + 2.0 + (1.0 / 0.3) + 10.0));
}

TEST_CASE("check_isolated_nodes stops a solve with isolated nodes",
          "[solver][isolated]") {
    Settings settings = GENERATE(from_range(configurations()));
    settings.check_isolated_nodes = true;
    const bool transient = GENERATE(false, true);
    INFO(settings.to_string());
    const Model model = make_chain(/*path=*/0.5, /*capacity=*/0.0);
    const auto solver = make_solver(model, transient, settings);
    solver->initialize();
    REQUIRE(solve_error(*solver).empty());
    REQUIRE(solver->converged());

    // The same solver, after the path closed and after it opened again.
    model->conductive_couplings().set_coupling_value(3, 9, 0.0);
    REQUIRE(solve_error(*solver).contains("the matrix is singular: node 1"));
    REQUIRE_FALSE(solver->converged());
    model->conductive_couplings().set_coupling_value(3, 9, 0.5);
    // Node 4 too: a solve that stops can leave any temperature in every node.
    for (const int number : {1, 2, 3, 4}) {
        model->nodes().set_T(number, 300.0);
    }
    REQUIRE(solve_error(*solver).empty());
    REQUIRE(model->nodes().get_T(3) == Catch::Approx(282.0));
}

TEST_CASE("A solve that isolated nodes stop leaves finite temperatures",
          "[solver][isolated]") {
    Settings settings = GENERATE(from_range(configurations()));
    settings.check_isolated_nodes = true;
    const bool transient = GENERATE(false, true);
    INFO(settings.to_string());
    // Rounding decides how an iteration on old factors ends on a singular
    // matrix, so one chain would prove nothing.
    for (int chain = 0; chain < 20; ++chain) {
        const Model model = make_chain(/*path=*/0.5, /*capacity=*/0.0);
        model->conductive_couplings().set_coupling_value(1, 2,
                                                         0.1 + (0.01 * chain));
        const auto solver = make_solver(model, transient, settings);
        solver->initialize();
        REQUIRE(solve_error(*solver).empty());
        model->conductive_couplings().set_coupling_value(3, 9, 0.0);
        REQUIRE(
            solve_error(*solver).contains("the matrix is singular: node 1"));
        for (const int number : {1, 2, 3, 4}) {
            REQUIRE(std::isfinite(model->nodes().get_T(number)));
        }
    }
}

TEST_CASE("check_isolated_nodes finds a path that closes in the run",
          "[solver][transient][isolated]") {
    Settings settings = GENERATE(from_range(configurations()));
    settings.check_isolated_nodes = true;
    INFO(settings.to_string());
    const Model model = make_chain(/*path=*/0.5, /*capacity=*/0.0);
    close_path_at_50_s(model);
    const auto solver = make_solver(model, /*transient=*/true, settings);
    solver->initialize();
    REQUIRE(solver->report().warnings.empty());
    REQUIRE(solve_error(*solver).contains("the matrix is singular: node 1"));
    REQUIRE(model->time == 50.0);
}

TEST_CASE("check_isolated_nodes accepts a weak path", "[solver][isolated]") {
    constexpr double weak = 1e-3;
    Settings settings;
    settings.check_isolated_nodes = true;
    const Model model = make_chain(weak, /*capacity=*/0.0);
    const auto solver = make_solver(model, /*transient=*/false, settings);
    solver->initialize();
    REQUIRE(solver->report().warnings.empty());
    solver->solve();
    REQUIRE(solver->converged());
    REQUIRE(model->nodes().get_T(3) == Catch::Approx(280.0 + (1.0 / weak)));
}
