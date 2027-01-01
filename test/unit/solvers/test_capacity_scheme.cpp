#include <Eigen/Core>
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/jacobian_propagation.hpp"
#include "pycanha-core/solvers/report.hpp"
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
using pycanha::solvers::SolverType;
using pycanha::solvers::Storage;
using pycanha::solvers::sensitivity::JacobianPropagation;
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
        Settings settings = converged_settings(scheme);
        settings.energy_balance = true;
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 1000.0, 50.0, 1000.0);
        solver.initialize();
        solver.solve();
        REQUIRE(solver.converged());
        const double before = enthalpy(t0[0]) + enthalpy(t0[1]);
        const double after = enthalpy(model->nodes().get_T(1)) +
                             enthalpy(model->nodes().get_T(2));
        return std::pair(std::abs(after - before) / before,
                         solver.report().energy_balance);
    };
    // The energy balance of the report [W] sees the same.
    const auto [mean_error, mean_balance] =
        run(CapacityScheme::AVERAGE_CAPACITY);
    REQUIRE(mean_error < 1e-10);
    REQUIRE(mean_balance < 1e-9);
    // AVERAGE_RATE is second order but not conservative.
    const auto [rate_error, rate_balance] = run(CapacityScheme::AVERAGE_RATE);
    REQUIRE(rate_error > 1e-6);
    REQUIRE(rate_balance > 1e-3);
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

// Calls `write` after every time step with the number of the step, from 1.
void after_step(const Model& model,
                std::function<void(ThermalMathematicalModel&, int)> write) {
    model->python_extern_callback_transient_after_timestep =
        [write = std::move(write), tmm = model.get(), step = 0]() mutable {
            write(*tmm, ++step);
        };
    model->python_callbacks_active = true;
}

// make_chain() in balance, with `light` J/K in node 2.
Model make_light_chain(double light) {
    Model model = make_chain(chain_balance(chain_start));
    model->nodes().set_C(2, light);
    return model;
}

// make_light_chain() after the step at 50 s writes 90 W more on node 2, or a
// boundary node 90 K hotter, which moves the balance of node 2 as much: node 1
// then sees 1/3 W/K to 370 K.
constexpr int write_step = 5;
constexpr double write_time = 50.0;
constexpr double written_target = 370.0;

double written_exact(double time) {
    if (time <= write_time) {
        return chain_exact(time);
    }
    return written_target + ((chain_exact(write_time) - written_target) *
                             std::exp(-(time - write_time) / 150.0));
}

double written_balance(double t1, double time) {
    return ((0.5 * t1) + (time <= write_time ? 280.0 : written_target)) / 1.5;
}

// The damped steps of make_light_chain() when `extra` W more are written on
// node 2 after the third of six steps of 10 s.
int damped_steps_after(double light, double extra, const Settings& settings) {
    const Model model = make_light_chain(light);
    after_step(model, [extra](ThermalMathematicalModel& tmm, int step) {
        if (step == 3) {
            tmm.nodes().set_qi(2, 30.0 + extra);
        }
    });
    CrankNicolson solver(model);
    static_cast<void>(run(solver, settings, 60.0, 10.0));
    return solver.report().damped_steps;
}

// The report of `steps` steps with a load that jumps after each of the first
// `jumps`.
pycanha::solvers::SolverReport jumping_report(int steps, int jumps,
                                              const Settings& settings) {
    const Model model = make_light_chain(0.0);
    after_step(model, [jumps](ThermalMathematicalModel& tmm, int step) {
        if (step <= jumps) {
            tmm.nodes().set_qi(2, step % 2 == 0 ? 30.0 : 120.0);
        }
    });
    CrankNicolson solver(model);
    static_cast<void>(run(solver, settings, 10.0 * steps, 10.0));
    return solver.report();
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
    // Also from a start out of balance, a jump at the start of the first step.
    const double t2_start = GENERATE(chain_balance(chain_start), 400.0);
    INFO("node 2 starts at " << t2_start);
    constexpr double end = 300.0;
    const auto error = [scheme, t2_start](double dt) {
        CrankNicolson solver(make_chain(t2_start));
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
    // Also with plain steps only: a damped first step would hide it.
    const bool damping = GENERATE(true, false);
    INFO(pycanha::solvers::to_string(scheme) << ", damping " << damping);
    Settings settings = converged_settings(scheme);
    settings.cn_oscillation_damping = damping;
    CrankNicolson solver(make_chain(400.0));
    const Eigen::MatrixXd t = run(solver, settings, 100.0, 10.0);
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
    const bool damping = GENERATE(true, false);
    INFO(pycanha::solvers::to_string(scheme) << ", damping " << damping);
    Settings settings = converged_settings(scheme);
    settings.cn_oscillation_damping = damping;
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
    const Eigen::MatrixXd t = run(solver, settings, 200.0, 10.0);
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
    settings.cn_oscillation_damping = false;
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
    settings.check_isolated_nodes = true;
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

TEST_CASE("A jump does not leave a light node oscillating",
          "[solver][transient][capacity][damping]") {
    const auto scheme = GENERATE(CapacityScheme::AVERAGE_RATE,
                                 CapacityScheme::AVERAGE_CAPACITY);
    const double light = GENERATE(0.0, 0.01);
    const bool load = GENERATE(true, false);
    INFO(pycanha::solvers::to_string(scheme)
         << ", " << light << " J/K, "
         << (load ? "a load" : "a boundary temperature"));
    const Model model = make_light_chain(light);
    after_step(model, [load](ThermalMathematicalModel& tmm, int step) {
        if (step == write_step && load) {
            tmm.nodes().set_qi(2, 120.0);
        } else if (step == write_step) {
            tmm.nodes().set_T(3, 340.0);
        }
    });
    CrankNicolson solver(model);
    const Eigen::MatrixXd t =
        run(solver, converged_settings(scheme), 150.0, 10.0);
    // A plain step leaves 60 K in a node 2 with capacity, which change sign in
    // every step, and 3 K in the neighbour of one without.
    double light_error = 0.0;
    double neighbour_error = 0.0;
    for (Eigen::Index row = 1; row < t.rows(); ++row) {
        const double time = 10.0 * static_cast<double>(row);
        light_error =
            std::max(light_error,
                     std::abs(t(row, 1) - written_balance(t(row, 0), time)));
        neighbour_error = std::max(neighbour_error,
                                   std::abs(t(row, 0) - written_exact(time)));
    }
    REQUIRE(light_error < 0.01);
    REQUIRE(neighbour_error < 0.2);
    // The first step and the one after the jump.
    REQUIRE(solver.report().damped_steps == 2);
}

TEST_CASE("What damps a step", "[solver][transient][capacity][damping]") {
    // The couplings of node 2 add up to 1.5 W/K, so it is light up to 7.5 J/K
    // with steps of 10 s, and 1.5 W move its balance by 1 K.
    Settings settings;
    settings.tolerance = 1e-9;
    REQUIRE(damped_steps_after(7.4, 1.6, settings) == 2);
    REQUIRE(damped_steps_after(7.6, 1.6, settings) == 0);
    REQUIRE(damped_steps_after(0.0, -1.6, settings) == 2);
    REQUIRE(damped_steps_after(0.0, 1.4, settings) == 1);
    settings.cn_oscillation_tolerance = 0.5;
    REQUIRE(damped_steps_after(0.0, 1.4, settings) == 2);
    settings.cn_oscillation_damping = false;
    settings.cn_oscillation_tolerance.reset();
    REQUIRE(damped_steps_after(0.0, 90.0, settings) == 0);
}

TEST_CASE("What follows the time is not a jump",
          "[solver][transient][capacity][damping]") {
    // A load that rises by 20 W per step, and a capacity that halves within
    // the sixth one while 8 W go into the node.
    const auto scheme = GENERATE(CapacityScheme::AVERAGE_RATE,
                                 CapacityScheme::AVERAGE_CAPACITY);
    INFO(pycanha::solvers::to_string(scheme));
    auto model = std::make_shared<ThermalMathematicalModel>("following");
    add_node(model, 1, 250.0, 4.0);
    add_boundary(model, 2, 250.0);
    model->add_conductive_coupling(1, 2, 1.0);
    model->parameters().add_table(
        "halving",
        pycanha::LookupTable1D(Eigen::Vector4d(0.0, 50.0, 60.0, 200.0),
                               Eigen::Vector4d(4.0, 4.0, 2.0, 2.0)));
    model->formulas().add_formula("C1", "halving(time)");
    model->formulas().add_formula("QI1", "2 * time");
    CrankNicolson solver(model);
    static_cast<void>(run(solver, converged_settings(scheme), 200.0, 10.0));
    REQUIRE(solver.report().damped_steps == 1);
}

TEST_CASE("A capacity that falls at once leaves no oscillation",
          "[solver][transient][capacity][damping]") {
    // The load and the couplings do not change, but the node is 100 K away
    // from its balance and suddenly follows it within a step.
    const auto scheme = GENERATE(CapacityScheme::AVERAGE_RATE,
                                 CapacityScheme::AVERAGE_CAPACITY);
    INFO(pycanha::solvers::to_string(scheme));
    auto model = std::make_shared<ThermalMathematicalModel>("falling");
    add_node(model, 1, 350.0, 1.0e5);
    add_boundary(model, 2, 250.0);
    model->add_conductive_coupling(1, 2, 1.0);
    after_step(model, [](ThermalMathematicalModel& tmm, int step) {
        if (step == 3) {
            tmm.nodes().set_C(1, 0.1);
        }
    });
    CrankNicolson solver(model);
    const Eigen::MatrixXd t =
        run(solver, converged_settings(scheme), 60.0, 10.0);
    REQUIRE(t(3, 0) > 349.0);
    // 100 K (0.02 / 1.02)^2 are left after the two halves.
    REQUIRE(t(4, 0) - 250.0 == Catch::Approx(0.0384).epsilon(0.01));
    REQUIRE(solver.report().damped_steps == 1);
}

TEST_CASE("The callbacks of a damped step",
          "[solver][transient][capacity][damping]") {
    const Model model = make_light_chain(0.0);
    std::vector<double> change_times;
    std::vector<double> change_t1;
    std::vector<double> after_times;
    after_step(model, [&after_times](ThermalMathematicalModel& tmm, int step) {
        after_times.push_back(tmm.time);
        if (step == 2) {
            tmm.nodes().set_qi(2, 120.0);
        }
    });
    model->python_extern_callback_transient_time_change =
        [&change_times, &change_t1, tmm = model.get()]() {
            change_times.push_back(tmm->time);
            change_t1.push_back(tmm->nodes().get_T(1));
        };
    CrankNicolson solver(model);
    const Eigen::MatrixXd t = run(solver, Settings{}, 30.0, 10.0);
    REQUIRE(change_times == std::vector<double>{0, 5, 10, 20, 25, 30});
    REQUIRE(after_times == std::vector<double>{10, 20, 30});
    // The temperatures at the start of the step, then those at its middle.
    const std::vector<double> starts{change_t1.at(1), change_t1.at(3),
                                     change_t1.at(4)};
    REQUIRE(starts == std::vector<double>{t(0, 0), t(1, 0), t(2, 0)});
    REQUIRE((change_t1.at(2) < t(0, 0) && change_t1.at(2) > t(1, 0)));
    REQUIRE((change_t1.at(5) > t(2, 0) && change_t1.at(5) < t(3, 0)));
}

TEST_CASE("The report counts the damped steps",
          "[solver][transient][capacity][damping][report]") {
    const auto report = jumping_report(12, 2, Settings{});
    REQUIRE(report.damped_steps == 3);
    REQUIRE(report.to_string().contains("damped steps     3 of 12 (25 %)"));
    const auto dict = report.to_dict();
    REQUIRE(std::get<std::int64_t>(dict.at("damped_steps")) == 3);

    Settings plain;
    plain.cn_oscillation_damping = false;
    REQUIRE(jumping_report(12, 2, plain).damped_steps == 0);
}

TEST_CASE("Many damped steps give one warning",
          "[solver][transient][capacity][damping][report]") {
    // Neither few steps nor a small share. The first step does not count.
    REQUIRE(jumping_report(20, 9, Settings{}).warnings.empty());
    REQUIRE(jumping_report(200, 15, Settings{}).warnings.empty());
    const auto warnings = jumping_report(100, 10, Settings{}).warnings;
    REQUIRE(warnings.size() == 1);
    const std::string& text = warnings.front();
    REQUIRE(text.contains("11 of 100 time steps (11 %) were damped"));
    // What to do, in order.
    const auto callback = text.find("time-change callback");
    const auto tolerance = text.find("cn_oscillation_tolerance (1 K)");
    const auto shorter = text.find("shorter time step");
    REQUIRE((callback < tolerance && tolerance < shorter));
    REQUIRE(shorter != std::string::npos);
}

namespace {

// Nodes of 50, 0 and 3 J/K. Node 3 starts hot and cools down in the first step;
// 200 W are written on it after that step. The load of node 2 follows the time.
const Eigen::Vector3d& energy_capacities() {
    static const Eigen::Vector3d capacities(50.0, 0.0, 3.0);
    return capacities;
}

Model make_energy_model() {
    auto model = std::make_shared<ThermalMathematicalModel>("energy");
    const Eigen::Vector3d start(310.0, 290.0, 600.0);
    for (const int number : {1, 2, 3}) {
        add_node(model, number, start[number - 1],
                 energy_capacities()[number - 1]);
    }
    add_boundary(model, 4, 250.0);
    model->add_conductive_coupling(1, 2, 0.5);
    model->add_conductive_coupling(2, 4, 1.0);
    model->add_conductive_coupling(2, 3, 0.7);
    model->add_radiative_coupling(1, 3, 0.02);
    model->add_radiative_coupling(3, 4, 0.05);
    model->formulas().add_formula("QI2", "30 + 2 * time");
    model->parameters().add_parameter("c", 1.0);
    model->formulas().add_formula("C1", "50 * c");
    model->formulas().parameters_with_derivatives().add_parameter("c");
    after_step(model, [](ThermalMathematicalModel& tmm, int /*step*/) {
        tmm.nodes().set_qs(3, 200.0);
    });
    return model;
}

// Three steps of 10 s of make_energy_model(), the first two damped.
struct EnergyRun {
    Eigen::MatrixXd t;
    // The temperatures at the calls of the time-change callback: at the start,
    // and at the start of each step or half.
    std::vector<Eigen::Vector3d> seen;
    pycanha::solvers::SolverReport report;
};

EnergyRun run_energy_model(SolverType type, const Settings& settings) {
    EnergyRun result;
    const Model model = make_energy_model();
    model->python_extern_callback_transient_time_change =
        [&seen = result.seen, tmm = model.get()]() {
            seen.emplace_back(tmm->nodes().get_T(1), tmm->nodes().get_T(2),
                              tmm->nodes().get_T(3));
        };
    std::unique_ptr<CrankNicolson> solver;
    if (type == SolverType::CRANK_NICOLSON) {
        solver = std::make_unique<CrankNicolson>(model);
    } else {
        solver = std::make_unique<JacobianPropagation>(model);
    }
    solver->set_settings(settings);
    solver->set_simulation_time(0.0, 30.0, 10.0, 10.0);
    solver->initialize();
    solver->solve();
    result.t = solver->output_model().T().values();
    result.report = solver->report();
    return result;
}

// The loads and the heat from the boundary node [W].
double heat_entering(const Eigen::Vector3d& t, double time, double written) {
    const double load = 30.0 + (2.0 * time) + written;
    const double conducted = 250.0 - t[1];
    const double radiated =
        0.05 * pycanha::STF_BOLTZ * (std::pow(250.0, 4) - std::pow(t[2], 4));
    return load + conducted + radiated;
}

// The heat stored in a step minus the mean of what enters at its two ends, or
// at the middle and the end of a damped one, from the temperatures [W].
double energy_balance(const EnergyRun& run, int step) {
    const double start = 10.0 * step;
    const double written = step == 0 ? 0.0 : 200.0;
    const Eigen::Vector3d before = run.t.row(step).head<3>();
    const Eigen::Vector3d after = run.t.row(step + 1).head<3>();
    const double first =
        step < 2 ? heat_entering(run.seen.at((2 * pycanha::to_sizet(step)) + 2),
                                 start + 5.0, written)
                 : heat_entering(before, start, written);
    const double last = heat_entering(after, start + 10.0, written);
    return (energy_capacities().dot(after - before) / 10.0) -
           (0.5 * (first + last));
}

Settings with_energy_balance(int max_iterations, double threshold) {
    Settings settings;
    settings.energy_balance = true;
    settings.tolerance = 1e-10;
    settings.max_iterations = max_iterations;
    settings.zero_capacity_threshold = threshold;
    return settings;
}

}  // namespace

TEST_CASE("A damped step conserves the energy",
          "[solver][transient][capacity][damping]") {
    const EnergyRun run =
        run_energy_model(SolverType::CRANK_NICOLSON,
                         converged_settings(CapacityScheme::AVERAGE_RATE));
    REQUIRE(run.report.converged());
    REQUIRE(run.report.damped_steps == 2);
    REQUIRE(run.seen.size() == 6);
    // More than 100 W go through.
    REQUIRE(std::abs(energy_balance(run, 0)) < 1e-7);
    REQUIRE(std::abs(energy_balance(run, 1)) < 1e-7);
}

TEST_CASE("The report has the energy balance of every step",
          "[solver][transient][capacity][damping][report]") {
    const auto type =
        GENERATE(SolverType::CRANK_NICOLSON, SolverType::JACOBIAN_PROPAGATION);
    const int max_iterations = GENERATE(100, 1);
    // Node 3 is under a threshold of 5 J/K: its heat is not in balance.
    const double threshold = GENERATE(0.0, 5.0);
    INFO(pycanha::solvers::to_string(type)
         << ", " << max_iterations << " iterations, " << threshold);
    const EnergyRun run =
        run_energy_model(type, with_energy_balance(max_iterations, threshold));
    const auto& balance = run.report.history.energy_balance;
    REQUIRE(balance.size() == 3);
    double largest = 0.0;
    double error = 0.0;
    for (const int step : {0, 1, 2}) {
        const double value = balance.at(pycanha::to_sizet(step));
        largest = std::max(largest, std::abs(value));
        error = std::max(error, std::abs(value - energy_balance(run, step)));
    }
    REQUIRE(error < 1e-7);
    REQUIRE(run.report.energy_balance == largest);
    const bool closes = max_iterations > 1 && threshold == 0.0;
    REQUIRE((closes ? largest < 1e-7 : largest > 0.1));
}

TEST_CASE("The energy balance is off unless asked for",
          "[solver][transient][report]") {
    Settings settings = with_energy_balance(100, 0.0);
    const auto on = run_energy_model(SolverType::CRANK_NICOLSON, settings);
    REQUIRE(on.report.to_string().contains("energy balance"));
    settings.energy_balance.reset();
    const auto off = run_energy_model(SolverType::CRANK_NICOLSON, settings);
    REQUIRE(off.report.history.energy_balance.empty());
    REQUIRE(off.report.energy_balance == 0.0);
    REQUIRE_FALSE(off.report.to_string().contains("energy balance"));
    // It only looks at the steps.
    REQUIRE(on.t == off.t);
}

TEST_CASE("The report has the data of every step",
          "[solver][transient][capacity][damping][report]") {
    const auto type =
        GENERATE(SolverType::CRANK_NICOLSON, SolverType::JACOBIAN_PROPAGATION);
    INFO(pycanha::solvers::to_string(type));
    Settings settings;
    settings.max_iterations = 3;
    const auto report = run_energy_model(type, settings).report;
    const auto& history = report.history;
    REQUIRE(history.time == std::vector<double>{10.0, 20.0, 30.0});
    REQUIRE(history.damped == std::vector<std::uint8_t>{1, 1, 0});
    REQUIRE(std::accumulate(history.iterations.begin(),
                            history.iterations.end(), 0) == report.iterations);
    REQUIRE(history.converged.size() == 3);
    // Some steps converge and some do not.
    REQUIRE((report.nonconverged_steps > 0 && report.nonconverged_steps < 3));
    REQUIRE(std::ranges::count(history.converged, std::uint8_t{0}) ==
            report.nonconverged_steps);
}

TEST_CASE("The report has the last change of every step",
          "[solver][transient][capacity][damping][report]") {
    Settings settings;
    settings.max_iterations = 3;
    const auto report =
        run_energy_model(SolverType::CRANK_NICOLSON, settings).report;
    const auto& history = report.history;
    REQUIRE(history.max_dT.size() == 3);
    std::vector<double> listed;
    for (const std::size_t step : {0U, 1U, 2U}) {
        if (history.converged.at(step) == 0) {
            listed.push_back(history.max_dT.at(step));
        } else {
            REQUIRE(history.max_dT.at(step) < 1e-3);
        }
    }
    REQUIRE(listed.size() == report.nonconverged.size());
    REQUIRE(std::ranges::equal(listed, report.nonconverged, {}, {},
                               &pycanha::solvers::NonConvergedStep::max_dT));
}

TEST_CASE("Every configuration damps the same steps",
          "[solver][transient][capacity][damping]") {
    Settings settings = GENERATE(from_range(configurations()));
    settings.fixed_couplings = GENERATE(false, true);
    settings.tolerance = 1e-10;
    settings.max_iterations = 100;
    INFO(settings.to_string());
    const auto temperatures = [](const Settings& chosen, bool radiation) {
        const Model model = make_light_chain(0.01);
        if (radiation) {
            model->add_radiative_coupling(1, 2, 0.01);
            model->add_radiative_coupling(2, 3, 0.05);
        }
        after_step(model, [](ThermalMathematicalModel& tmm, int step) {
            if (step == write_step) {
                tmm.nodes().set_qi(2, 120.0);
            }
        });
        CrankNicolson solver(model);
        Eigen::MatrixXd t = run(solver, chosen, 100.0, 10.0);
        REQUIRE(solver.report().damped_steps == 2);
        return t;
    };
    Settings reference =
        configuration(Storage::DENSE, Backend::EIGEN, Factorization::LU);
    reference.tolerance = 1e-10;
    reference.max_iterations = 100;
    const bool radiation = settings.factorization == Factorization::LU;
    REQUIRE(
        (temperatures(settings, radiation) - temperatures(reference, radiation))
            .cwiseAbs()
            .maxCoeff() < 1e-8);
}

TEST_CASE("A half that does not converge does not stop the step",
          "[solver][transient][capacity][damping][report]") {
    // The first half goes from 300 K to about 1150 K, and overshoots: its
    // iterations do not suffice. The second one starts near the end.
    auto model = std::make_shared<ThermalMathematicalModel>("half");
    add_node(model, 1, 300.0, 0.0, 5000.0);
    add_boundary(model, 2, 250.0);
    model->add_radiative_coupling(1, 2, 0.05);
    int after = 0;
    after_step(model, [&after](ThermalMathematicalModel& /*tmm*/, int step) {
        after = step;
    });
    CrankNicolson solver(model);
    Settings settings;
    settings.max_iterations = 12;
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, 10.0, 10.0, 10.0);
    solver.initialize();
    solver.solve();
    const auto& report = solver.report();
    REQUIRE(after == 1);
    REQUIRE((report.damped_steps == 1 && report.nonconverged_steps == 1));
    REQUIRE(report.nonconverged.front().time == 10.0);
    // The change of the first half: that of the second one is below the
    // tolerance.
    REQUIRE(report.nonconverged.front().max_dT > 1e-3);
    REQUIRE(report.history.max_dT.front() ==
            report.nonconverged.front().max_dT);
    REQUIRE(report.iterations > *settings.max_iterations);
    const double balance = std::pow(
        (5000.0 / (0.05 * pycanha::STF_BOLTZ)) + std::pow(250.0, 4), 0.25);
    REQUIRE(model->nodes().get_T(1) == Catch::Approx(balance).margin(1e-3));
}

TEST_CASE("estimate_memory() counts what the damping keeps",
          "[solver][transient][capacity][damping][memory]") {
    const auto matrix_bytes = [](bool damping) {
        CrankNicolson solver(make_chain(300.0));
        solver.set("cn_oscillation_damping", damping);
        solver.set_simulation_time(0.0, 100.0, 10.0, 10.0);
        return solver.estimate_memory().matrix;
    };
    // One number for each of the two nodes.
    REQUIRE(matrix_bytes(true) - matrix_bytes(false) ==
            static_cast<std::int64_t>(2 * sizeof(double)));
}
