#include <Eigen/Core>
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "solver_test_models.hpp"

namespace {

using pycanha::NodeNum;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::Backend;
using pycanha::solvers::CapacityScheme;
using pycanha::solvers::Factorization;
using pycanha::solvers::Settings;
using pycanha::solvers::Storage;
using pycanha::solvers::transient::CrankNicolson;

// C(T) = a + b T [J/K], the capacity of every node of these tests.
constexpr double cap_a = 27.5;
constexpr double cap_b = 0.075;
constexpr double conductance = 0.5;

double capacity(double t) { return cap_a + (cap_b * t); }

// The integral of C dT from 0 [J].
double enthalpy(double t) { return (cap_a * t) + (0.5 * cap_b * t * t); }

Settings converged_settings(CapacityScheme scheme) {
    Settings settings;
    settings.capacity_scheme = scheme;
    settings.tolerance = 1e-12;
    settings.max_iterations = 100;
    return settings;
}

// One diffusive node at t0 coupled to a boundary at tb, its capacity a
// formula of its temperature.
std::shared_ptr<ThermalMathematicalModel> make_cooling_node(double t0,
                                                            double tb) {
    auto model = std::make_shared<ThermalMathematicalModel>("cooling");
    const std::vector<NodeNum> diffusive{1};
    const std::vector<double> t_diffusive{t0};
    const std::vector<double> c_diffusive{capacity(t0)};
    model->nodes().add_nodes({.type = 'D',
                              .numbers = diffusive,
                              .temperature = t_diffusive,
                              .capacity = c_diffusive});
    const std::vector<NodeNum> boundary{2};
    const std::vector<double> t_boundary{tb};
    model->nodes().add_nodes(
        {.type = 'B', .numbers = boundary, .temperature = t_boundary});
    model->add_conductive_coupling(1, 2, conductance);
    model->formulas().add_formula("C1", "27.5 + 0.075 * T1");
    return model;
}

// The exact temperature of make_cooling_node() at `time`: C(T) dT/dt =
// G (tb - T) integrates to G t = -(a + b tb) ln((tb - T)/(tb - t0)) -
// b (T - t0), solved for T by bisection.
double exact_cooling(double t0, double tb, double time) {
    const auto elapsed = [&](double t) {
        return ((-(cap_a + (cap_b * tb)) * std::log((tb - t) / (tb - t0))) -
                (cap_b * (t - t0))) /
               conductance;
    };
    double near = t0;
    double far = tb;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (near + far);
        (elapsed(mid) < time ? near : far) = mid;
    }
    return 0.5 * (near + far);
}

double cooling_error(CapacityScheme scheme, double dt) {
    constexpr double t0 = 300.0;
    constexpr double tb = 200.0;
    constexpr double end = 100.0;
    const auto model = make_cooling_node(t0, tb);
    CrankNicolson solver(model);
    solver.set_settings(converged_settings(scheme));
    solver.set_simulation_time(0.0, end, dt, end);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    return model->nodes().get_T(1) - exact_cooling(t0, tb, end);
}

}  // namespace

TEST_CASE("A temperature-dependent capacity is integrated to second order",
          "[solver][transient][capacity]") {
    const auto scheme = GENERATE(CapacityScheme::AVERAGE_RATE,
                                 CapacityScheme::AVERAGE_CAPACITY);
    INFO(pycanha::solvers::to_string(scheme));
    const double coarse = cooling_error(scheme, 2.0);
    const double fine = cooling_error(scheme, 1.0);
    // Integrating d(C T)/dt instead of C dT/dt leaves 13 K here.
    REQUIRE(std::abs(fine) < 1e-3);
    REQUIRE(std::abs(coarse / fine) > 3.5);
    REQUIRE(std::abs(coarse / fine) < 4.5);
}

TEST_CASE("AVERAGE_CAPACITY conserves the energy of a capacity linear in T",
          "[solver][transient][capacity]") {
    // Two nodes that only see each other: the enthalpy sum is constant.
    const auto run = [](CapacityScheme scheme) {
        auto model = std::make_shared<ThermalMathematicalModel>("closed");
        const std::vector<NodeNum> diffusive{1, 2};
        const std::vector<double> t0{350.0, 150.0};
        const std::vector<double> c0{capacity(t0[0]), capacity(t0[1])};
        model->nodes().add_nodes({.type = 'D',
                                  .numbers = diffusive,
                                  .temperature = t0,
                                  .capacity = c0});
        const std::vector<NodeNum> boundary{3};
        const std::vector<double> t_boundary{300.0};
        model->nodes().add_nodes(
            {.type = 'B', .numbers = boundary, .temperature = t_boundary});
        model->add_conductive_coupling(1, 2, conductance);
        model->formulas().add_formula("C1", "27.5 + 0.075 * T1");
        model->formulas().add_formula("C2", "27.5 + 0.075 * T2");
        CrankNicolson solver(model);
        solver.set_settings(converged_settings(scheme));
        solver.set_simulation_time(0.0, 1000.0, 50.0, 1000.0);
        solver.initialize();
        solver.solve();
        REQUIRE(solver.converged());
        const double before = enthalpy(t0[0]) + enthalpy(t0[1]);
        const double after = enthalpy(model->nodes().get_T(1)) +
                             enthalpy(model->nodes().get_T(2));
        return std::abs(after - before) / before;
    };
    REQUIRE(run(CapacityScheme::AVERAGE_CAPACITY) < 1e-10);
    // AVERAGE_RATE is second order but not conservative.
    REQUIRE(run(CapacityScheme::AVERAGE_RATE) > 1e-6);
}

TEST_CASE("Both capacity schemes give the same steps for constant capacities",
          "[solver][transient][capacity]") {
    const auto run = [](CapacityScheme scheme) {
        const auto model =
            pycanha::test_models::make_plate(4, /*radiation=*/true);
        CrankNicolson solver(model);
        Settings settings;
        settings.capacity_scheme = scheme;
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 100.0, 10.0, 10.0);
        solver.initialize();
        solver.solve();
        return Eigen::MatrixXd(solver.output_model().T().values());
    };
    const Eigen::MatrixXd rate = run(CapacityScheme::AVERAGE_RATE);
    const Eigen::MatrixXd mean = run(CapacityScheme::AVERAGE_CAPACITY);
    REQUIRE((rate - mean).cwiseAbs().maxCoeff() < 1e-9);
}

TEST_CASE("AVERAGE_RATE is the default capacity scheme",
          "[solver][transient][capacity]") {
    const auto model = make_cooling_node(300.0, 200.0);
    CrankNicolson solver(model);
    solver.set_simulation_time(0.0, 10.0, 1.0, 10.0);
    REQUIRE(solver.resolved_settings().capacity_scheme ==
            CapacityScheme::AVERAGE_RATE);
}

namespace {

using Model = std::shared_ptr<ThermalMathematicalModel>;

void add_node(const Model& model, int number, double temperature,
              double capacity_value, double load = 0.0) {
    pycanha::Node added(number);
    added.set_T(temperature);
    added.set_C(capacity_value);
    added.set_qi(load);
    model->add_node(added);
}

void add_boundary(const Model& model, int number, double temperature) {
    pycanha::Node added(number);
    added.set_type(pycanha::BOUNDARY_NODE);
    added.set_T(temperature);
    model->add_node(added);
}

// Runs `solver` from 0 to `end` and returns every temperature of every step,
// the start in the first row.
Eigen::MatrixXd run(CrankNicolson& solver, Settings settings, double end,
                    double dt) {
    settings.end_time = end;
    settings.time_step = dt;
    settings.output_interval = dt;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    return solver.output_model().T().values();
}

// Node 1 (50 J/K) - 0.5 W/K - node 2 (no capacity, 30 W) - 1 W/K - boundary
// node at 250 K. Node 2 is in balance at (0.5 T1 + 280) / 1.5, so node 1 sees
// 1/3 W/K to 280 K: T1 = 280 + (T1(0) - 280) exp(-t / 150).
constexpr double chain_start = 350.0;

double chain_balance(double t1) { return ((0.5 * t1) + 280.0) / 1.5; }

double chain_exact(double time) {
    return 280.0 + ((chain_start - 280.0) * std::exp(-time / 150.0));
}

Model make_chain(double t2_start) {
    auto model = std::make_shared<ThermalMathematicalModel>("chain");
    add_node(model, 1, chain_start, 50.0);
    add_node(model, 2, t2_start, 0.0, 30.0);
    add_boundary(model, 3, 250.0);
    model->add_conductive_coupling(1, 2, 0.5);
    model->add_conductive_coupling(2, 3, 1.0);
    return model;
}

// One node on a boundary node at 250 K through 1 W/K, its load a ramp of
// 0.1 W/s.
Model make_ramp_node(double capacity_value) {
    auto model = std::make_shared<ThermalMathematicalModel>("ramp");
    add_node(model, 1, 250.0, capacity_value);
    add_boundary(model, 2, 250.0);
    model->add_conductive_coupling(1, 2, 1.0);
    model->formulas().add_formula("QI1", "0.1 * time");
    return model;
}

// Node 1 has capacity and a path to the boundary node. Nodes 2, 3 and 4 have
// no capacity and see each other only, but for a coupling between 1 and 2 that
// is the table `contact` of the time, with its values at 0, 10, 50 and 60 s.
Model make_contact_group(const Eigen::Vector4d& contact, bool radiation) {
    auto model = std::make_shared<ThermalMathematicalModel>("contact");
    add_node(model, 1, 300.0, 100.0);
    for (const int number : {2, 3, 4}) {
        add_node(model, number, 300.0, 0.0, 1.0);
    }
    add_boundary(model, 5, 280.0);
    model->add_conductive_coupling(1, 5, 1.1);
    model->add_conductive_coupling(1, 2, 1.0);
    // Their sums are not exact: rounding leaves a tiny pivot and not a zero.
    model->add_conductive_coupling(2, 3, 0.1);
    model->add_conductive_coupling(3, 4, 0.7);
    model->add_conductive_coupling(2, 4, 0.3);
    if (radiation) {
        model->add_radiative_coupling(2, 3, 0.013);
        model->add_radiative_coupling(1, 5, 0.05);
    }
    model->parameters().add_table(
        "contact", pycanha::LookupTable1D(
                       Eigen::Vector4d(0.0, 10.0, 50.0, 60.0), contact));
    model->formulas().add_formula("GL(1,2)", "contact(time)");
    return model;
}

Settings configuration(Storage storage, Backend backend,
                       Factorization factorization, bool reuse = false) {
    Settings settings;
    settings.storage = storage;
    settings.backend = backend;
    settings.factorization = factorization;
    settings.reuse_factors = reuse;
    return settings;
}

// Every configuration of this build that a model without radiative couplings
// can take.
std::vector<Settings> configurations() {
    std::vector<Settings> all;
    for (const auto form : {Factorization::LU, Factorization::CHOLESKY}) {
        all.push_back(configuration(Storage::SPARSE, Backend::EIGEN, form));
        all.push_back(configuration(Storage::DENSE, Backend::EIGEN, form));
        if (pycanha::MKL_ENABLED) {
            for (const bool reuse : {false, true}) {
                all.push_back(configuration(Storage::SPARSE, Backend::PARDISO,
                                            form, reuse));
                all.push_back(configuration(Storage::DENSE, Backend::LAPACK,
                                            form, reuse));
            }
        }
        if (pycanha::solvers::accelerate_available()) {
            all.push_back(
                configuration(Storage::SPARSE, Backend::ACCELERATE, form));
        }
    }
    return all;
}

// The message of the std::runtime_error that ten steps of 10 s throw, empty
// when they throw none.
std::string solve_error(const Model& model, Settings settings) {
    CrankNicolson solver(model);
    settings.end_time = 100.0;
    settings.time_step = 10.0;
    solver.set_settings(settings);
    solver.initialize();
    try {
        solver.solve();
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return {};
}

}  // namespace

TEST_CASE("A node without capacity keeps the second order of its neighbour",
          "[solver][transient][capacity]") {
    const auto scheme = GENERATE(CapacityScheme::AVERAGE_RATE,
                                 CapacityScheme::AVERAGE_CAPACITY);
    INFO(pycanha::solvers::to_string(scheme));
    constexpr double end = 300.0;
    const auto error = [scheme](double dt) {
        CrankNicolson solver(make_chain(chain_balance(chain_start)));
        const Eigen::MatrixXd t =
            run(solver, converged_settings(scheme), end, dt);
        return Eigen::Vector2d(
            t(t.rows() - 1, 0) - chain_exact(end),
            t(t.rows() - 1, 1) - chain_balance(chain_exact(end)));
    };
    const Eigen::Vector2d coarse = error(10.0);
    const Eigen::Vector2d fine = error(5.0);
    REQUIRE(coarse.cwiseAbs().maxCoeff() < 0.05);
    REQUIRE(coarse[0] / fine[0] == Catch::Approx(4.0).margin(0.05));
    REQUIRE(coarse[1] / fine[1] == Catch::Approx(4.0).margin(0.05));
}

TEST_CASE("A node without capacity is in balance after every step",
          "[solver][transient][capacity]") {
    // It starts far from its balance. The average of the two ends of the step
    // would only change the sign of its heat flow in each step.
    const auto scheme = GENERATE(CapacityScheme::AVERAGE_RATE,
                                 CapacityScheme::AVERAGE_CAPACITY);
    INFO(pycanha::solvers::to_string(scheme));
    CrankNicolson solver(make_chain(400.0));
    const Eigen::MatrixXd t =
        run(solver, converged_settings(scheme), 100.0, 10.0);
    double largest = 0.0;
    for (Eigen::Index row = 1; row < t.rows(); ++row) {
        largest =
            std::max(largest, std::abs(t(row, 1) - chain_balance(t(row, 0))));
    }
    REQUIRE(largest < 1e-9);
}

TEST_CASE("A capacity that leaves zero during a run",
          "[solver][transient][capacity]") {
    // The load is constant, so the node stays at its balance, 290 K, while
    // its capacity grows from 0 to 100 J/K within one step.
    const auto scheme = GENERATE(CapacityScheme::AVERAGE_RATE,
                                 CapacityScheme::AVERAGE_CAPACITY);
    INFO(pycanha::solvers::to_string(scheme));
    auto model = std::make_shared<ThermalMathematicalModel>("growing");
    add_node(model, 1, 300.0, 0.0, 20.0);
    add_boundary(model, 2, 250.0);
    model->add_conductive_coupling(1, 2, 0.5);
    model->parameters().add_table(
        "growing",
        pycanha::LookupTable1D(Eigen::Vector4d(0.0, 50.0, 60.0, 200.0),
                               Eigen::Vector4d(0.0, 0.0, 100.0, 100.0)));
    model->formulas().add_formula("C1", "growing(time)");
    CrankNicolson solver(model);
    const Eigen::MatrixXd t =
        run(solver, converged_settings(scheme), 200.0, 10.0);
    REQUIRE((t.col(0).tail(t.rows() - 1).array() - 290.0).abs().maxCoeff() <
            1e-9);
}

TEST_CASE("A node under the capacity threshold keeps its heat",
          "[solver][transient][capacity]") {
    // Against a ramp of 0.1 K/s it lags C/G 0.1 K/s = 0.2 K behind the
    // temperature a node without capacity would have. The step is 20 times
    // C/G.
    const auto scheme = GENERATE(CapacityScheme::AVERAGE_RATE,
                                 CapacityScheme::AVERAGE_CAPACITY);
    INFO(pycanha::solvers::to_string(scheme));
    constexpr double lag = 0.2;
    Settings settings = converged_settings(scheme);
    settings.zero_capacity_threshold = 5.0;
    CrankNicolson solver(make_ramp_node(2.0));
    const Eigen::MatrixXd t = run(solver, settings, 400.0, 40.0);
    // Not after the first step, which still carries the start.
    for (Eigen::Index row = 3; row < t.rows(); ++row) {
        const double balance = 250.0 + (0.1 * 40.0 * static_cast<double>(row));
        REQUIRE(balance - t(row, 0) == Catch::Approx(lag).epsilon(0.05));
    }
}

TEST_CASE("A capacity that crosses the threshold in a step converges",
          "[solver][transient][capacity]") {
    // From 350 K the plain step ends under the threshold and the implicit one
    // above it: choosing the equation of the node again in every iteration
    // would never settle.
    auto model = std::make_shared<ThermalMathematicalModel>("crossing");
    add_node(model, 1, 350.0, 3.0);
    add_boundary(model, 2, 250.0);
    model->add_conductive_coupling(1, 2, 1.0);
    model->formulas().add_formula("C1", "2 + 0.01 * (T1 - 250)");
    Settings settings;
    settings.tolerance = 1e-9;
    settings.max_iterations = 100;
    settings.zero_capacity_threshold = 2.0;
    CrankNicolson solver(model);
    const Eigen::MatrixXd t = run(solver, settings, 200.0, 10.0);
    REQUIRE(t(1, 0) < 250.0);
    REQUIRE(t(t.rows() - 1, 0) == Catch::Approx(250.0).margin(1e-6));
}

TEST_CASE("A model without any capacity follows its balance",
          "[solver][transient][capacity]") {
    const Model model = make_ramp_node(0.0);
    model->nodes().set_T(1, 300.0);
    CrankNicolson solver(model);
    const Eigen::MatrixXd t = run(solver, Settings{}, 50.0, 10.0);
    REQUIRE(t(1, 0) == Catch::Approx(251.0).margin(1e-9));
    REQUIRE(t(5, 0) == Catch::Approx(255.0).margin(1e-9));
    REQUIRE(solver.report().warnings.empty());
}

TEST_CASE("A group of nodes without capacity needs a path to the rest",
          "[solver][transient][capacity]") {
    Settings settings = GENERATE(from_range(configurations()));
    settings.zero_capacity_handling = GENERATE(true, false);
    INFO(settings.to_string());
    const bool radiation = settings.factorization == Factorization::LU;
    const std::string never = solve_error(
        make_contact_group(Eigen::Vector4d::Zero(), radiation), settings);
    REQUIRE(never.contains("the matrix is singular: node 2 has no capacity"));
    // Zero at the start, but not in the first step.
    REQUIRE(solve_error(make_contact_group(Eigen::Vector4d(0.0, 1.0, 1.0, 1.0),
                                           radiation),
                        settings)
                .empty());
}

TEST_CASE("A group of nodes without capacity loses its path during a run",
          "[solver][transient][capacity]") {
    // Found by the factorization: a zero pivot in dense storage, one that
    // PARDISO replaced in sparse.
    std::vector<Settings> all{
        configuration(Storage::DENSE, Backend::EIGEN, Factorization::LU)};
    if (pycanha::MKL_ENABLED) {
        all.emplace_back();
    }
    for (const Settings& settings : all) {
        const std::string message =
            solve_error(make_contact_group(Eigen::Vector4d(1.0, 1.0, 1.0, 0.0),
                                           /*radiation=*/true),
                        settings);
        REQUIRE(
            message.contains("the matrix is singular: node 2 has no capacity"));
    }
}

TEST_CASE("A solve says which share of the capacity the threshold takes",
          "[solver][transient][capacity][report]") {
    // Node 2 holds 1 or 0.1 J/K, node 1 holds 50 J/K.
    const auto warnings = [](double light, const Settings& settings) {
        auto model = make_chain(chain_balance(chain_start));
        model->nodes().set_C(2, light);
        CrankNicolson solver(model);
        static_cast<void>(run(solver, settings, 100.0, 10.0));
        solver.solve();
        return solver.report().warnings;
    };
    Settings settings;
    REQUIRE(warnings(0.0, settings).empty());
    settings.zero_capacity_threshold = 2.0;
    REQUIRE(warnings(0.1, settings).empty());
    const auto large = warnings(1.0, settings);
    REQUIRE(large.size() == 1);
    REQUIRE(large.front().contains("1 of 2 nodes"));
    REQUIRE(large.front().contains("1.96 %"));

    Settings plain;
    plain.zero_capacity_handling = false;
    REQUIRE(warnings(0.1, plain).empty());
    const auto alternating = warnings(0.0, plain);
    REQUIRE(alternating.size() == 1);
    REQUIRE(alternating.front().contains("zero_capacity_handling = false"));
}

TEST_CASE("estimate_memory() counts the zero-capacity nodes",
          "[solver][transient][capacity][memory]") {
    const auto matrix_bytes = [](double light) {
        const Model model = make_chain(300.0);
        model->nodes().set_C(2, light);
        CrankNicolson solver(model);
        solver.set_simulation_time(0.0, 100.0, 10.0, 10.0);
        return solver.estimate_memory().matrix;
    };
    // One index for node 2.
    REQUIRE(matrix_bytes(0.0) - matrix_bytes(1.0) ==
            static_cast<std::int64_t>(sizeof(pycanha::Index)));
}
