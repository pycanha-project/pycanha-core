#include <Eigen/Core>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/jacobian_propagation.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

// How a transient ends. The right temperatures come from the equation of a
// step for one node, solved by hand.

namespace {

using pycanha::DataModelAttribute;
using pycanha::Node;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::Backend;
using pycanha::solvers::CapacityScheme;
using pycanha::solvers::Settings;
using pycanha::solvers::Storage;
using pycanha::solvers::sensitivity::JacobianPropagation;
using pycanha::solvers::transient::CrankNicolson;

using Model = std::shared_ptr<ThermalMathematicalModel>;

constexpr double start_temperature = 300.0;
constexpr double sink_temperature = 250.0;
constexpr double conductance = 2.0;
constexpr double load = 30.0;
constexpr double heavy = 400.0;
constexpr double time_step = 10.0;

// One node of `capacity` J/K between a load and a boundary node.
Model make_node(double capacity) {
    auto model = std::make_shared<ThermalMathematicalModel>("node");
    Node node(1);
    node.set_T(start_temperature);
    node.set_C(capacity);
    model->add_node(node);
    Node sink(2);
    sink.set_type(pycanha::BOUNDARY_NODE);
    sink.set_T(sink_temperature);
    model->add_node(sink);
    model->nodes().set_qi(1, load);
    model->add_conductive_coupling(1, 2, conductance);
    return model;
}

// The temperature after plain Crank-Nicolson steps of these lengths.
double after_steps(const std::vector<double>& steps, double capacity,
                   double heat = load) {
    const double balance = sink_temperature + (heat / conductance);
    double temperature = start_temperature;
    for (const double step : steps) {
        const double half = 0.5 * step * conductance / capacity;
        temperature =
            balance + ((temperature - balance) * (1.0 - half) / (1.0 + half));
    }
    return temperature;
}

Settings settings_to(double end_time) {
    Settings settings;
    settings.end_time = end_time;
    settings.time_step = time_step;
    settings.output_interval = time_step;
    settings.tolerance = 1e-10;
    return settings;
}

// Every way to keep the matrix between steps.
std::vector<Settings> configurations(double end_time) {
    std::vector<Settings> all;
    for (const auto storage : {Storage::SPARSE, Storage::DENSE}) {
        for (const bool fixed : {false, true}) {
            Settings settings = settings_to(end_time);
            settings.storage = storage;
            settings.backend = Backend::EIGEN;
            settings.fixed_couplings = fixed;
            all.push_back(settings);
            if (!pycanha::MKL_ENABLED) {
                continue;
            }
            settings.backend.reset();
            for (const bool reuse : {false, true}) {
                settings.reuse_factors = reuse;
                all.push_back(settings);
            }
        }
    }
    return all;
}

struct Run {
    std::vector<double> times;
    Eigen::MatrixXd temperatures;
};

Run run(CrankNicolson& solver, const Settings& settings) {
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    const auto& output = solver.output_model().T();
    const Eigen::VectorXd times = output.times();
    return {.times = {times.begin(), times.end()},
            .temperatures = output.values()};
}

void require_times(const std::vector<double>& times,
                   const std::vector<double>& expected) {
    REQUIRE(times.size() == expected.size());
    for (std::size_t k = 0; k < times.size(); ++k) {
        INFO(k);
        REQUIRE(times[k] == Catch::Approx(expected[k]).margin(1e-9));
    }
}

}  // namespace

TEST_CASE("A transient ends at end_time with two equal shorter steps",
          "[solver][transient][end_time]") {
    const Settings settings = GENERATE(from_range(configurations(35.0)));
    INFO(settings.to_string());
    const Model model = make_node(heavy);
    CrankNicolson solver(model);
    const Run result = run(solver, settings);
    require_times(result.times, {0.0, 10.0, 20.0, 27.5, 35.0});
    REQUIRE(result.times.back() == 35.0);
    REQUIRE(solver.report().steps == 4);
    REQUIRE(solver.report().damped_steps == 0);
    REQUIRE(result.temperatures(3, 0) ==
            Catch::Approx(after_steps({10.0, 10.0, 7.5}, heavy)).epsilon(1e-9));
    REQUIRE(result.temperatures(4, 0) ==
            Catch::Approx(after_steps({10.0, 10.0, 7.5, 7.5}, heavy))
                .epsilon(1e-9));

    // A second run starts with whole steps again.
    model->nodes().set_T(1, start_temperature);
    solver.solve();
    REQUIRE(model->nodes().get_T(1) ==
            Catch::Approx(after_steps({10.0, 10.0, 7.5, 7.5}, heavy))
                .epsilon(1e-9));
}

TEST_CASE("The time steps of a transient follow from its length",
          "[solver][transient][end_time]") {
    struct Case {
        double start;
        double end;
        double step;
        std::vector<double> times;
    };
    const auto test_case = GENERATE(
        // A whole number of steps, also when rounding hides it.
        Case{0.0, 30.0, 10.0, {0.0, 10.0, 20.0, 30.0}},
        Case{0.0, 0.3, 0.1, {0.0, 0.1, 0.2, 0.3}},
        Case{0.0, 3.0e-6, 1.0e-6, {0.0, 1.0e-6, 2.0e-6, 3.0e-6}},
        // Hardly more than that: no tiny step at the end.
        Case{0.0, 20.01, 10.0, {0.0, 10.0, 15.005, 20.01}},
        Case{100.0, 125.0, 10.0, {100.0, 110.0, 117.5, 125.0}},
        // Only one or two steps.
        Case{0.0, 15.0, 10.0, {0.0, 7.5, 15.0}},
        Case{0.0, 4.0, 10.0, {0.0, 4.0}},
        // Nothing to integrate.
        Case{7.0, 7.0, 10.0, {7.0}});
    INFO(test_case.start << " to " << test_case.end << " s, " << test_case.step
                         << " s");
    Settings settings = settings_to(test_case.end);
    settings.start_time = test_case.start;
    settings.time_step = test_case.step;
    settings.output_interval = test_case.step;
    CrankNicolson solver(make_node(heavy));
    const Run result = run(solver, settings);
    require_times(result.times, test_case.times);
    REQUIRE(result.times.back() == test_case.end);
    REQUIRE(solver.converged());
    REQUIRE(solver.report().steps ==
            static_cast<int>(test_case.times.size()) - 1);
}

TEST_CASE("An output falls at the end of a shorter step",
          "[solver][transient][end_time]") {
    // Every third step: the ninth ends at 87.5 s and not at 90 s.
    Settings settings = settings_to(95.0);
    settings.output_interval = 30.0;
    CrankNicolson solver(make_node(heavy));
    require_times(run(solver, settings).times, {0.0, 30.0, 60.0, 87.5, 95.0});
}

TEST_CASE("A transient needs an end time", "[solver][transient][end_time]") {
    CrankNicolson solver(make_node(heavy));
    solver.set("time_step", time_step);
    REQUIRE_THROWS_AS(solver.initialize(), std::invalid_argument);
}

TEST_CASE("The shorter steps integrate a capacity that changes",
          "[solver][transient][end_time]") {
    // C = 400 + 4 t. AVERAGE_CAPACITY: (C0 + C1)/dt (T1 - T0) = f0 + f1.
    const Model model = make_node(heavy);
    model->formulas().add_formula("C1", "400 + 4*time");
    Settings settings = settings_to(25.0);
    settings.capacity_scheme = CapacityScheme::AVERAGE_CAPACITY;
    CrankNicolson solver(model);
    static_cast<void>(run(solver, settings));

    const double balance = sink_temperature + (load / conductance);
    double temperature = start_temperature;
    double time = 0.0;
    for (const double step : {10.0, 7.5, 7.5}) {
        const double capacity = (2.0 * heavy) + (4.0 * ((2.0 * time) + step));
        const double ratio = step * conductance / capacity;
        temperature =
            balance + ((temperature - balance) * (1.0 - ratio) / (1.0 + ratio));
        time += step;
    }
    REQUIRE(model->nodes().get_T(1) ==
            Catch::Approx(temperature).epsilon(1e-9));
}

TEST_CASE("The shorter steps close the energy balance",
          "[solver][transient][end_time]") {
    Settings settings = settings_to(25.0);
    settings.energy_balance = true;
    CrankNicolson solver(make_node(heavy));
    static_cast<void>(run(solver, settings));
    REQUIRE(solver.report().energy_balance < 1e-7);
}

TEST_CASE("A shorter step decides by its own length whether a node is light",
          "[solver][transient][end_time]") {
    // C / G = 4 s: light for a step of 10 s, and not for one of 7.5 s.
    const Model model = make_node(4.0 * conductance);
    model->python_extern_callback_transient_after_timestep =
        [tmm = model.get(), step = 0]() mutable {
            ++step;
            tmm->nodes().set_qi(1, step % 2 == 0 ? load : 10.0 * load);
        };
    model->python_callbacks_active = true;
    CrankNicolson solver(model);
    static_cast<void>(run(solver, settings_to(35.0)));
    REQUIRE(solver.report().history.damped ==
            std::vector<std::uint8_t>{1, 1, 0, 0});
}

TEST_CASE("A damped shorter step has two halves of its own length",
          "[solver][transient][end_time]") {
    // A light node, so the only step is damped: two implicit ones of 2 s, each
    // with the load at its end, 30 + 5 t.
    constexpr double light = 1.0;
    const Model model = make_node(light);
    model->formulas().add_formula("QI1", "30 + 5*time");
    CrankNicolson solver(model);
    static_cast<void>(run(solver, settings_to(4.0)));
    REQUIRE(solver.report().damped_steps == 1);
    const double left = 1.0 / (1.0 + (2.0 * conductance / light));
    double temperature = start_temperature;
    for (const double time : {2.0, 4.0}) {
        const double balance =
            sink_temperature + ((load + (5.0 * time)) / conductance);
        temperature = balance + ((temperature - balance) * left);
    }
    REQUIRE(model->nodes().get_T(1) ==
            Catch::Approx(temperature).epsilon(1e-9));
}

TEST_CASE("The derivatives follow the shorter steps",
          "[solver][transient][end_time][jacobian]") {
    const Model model = make_node(heavy);
    model->parameters().add_parameter("heat", load);
    model->parameters().add_parameter("mass", heavy);
    model->formulas().add_formula("QI1", "heat");
    model->formulas().add_formula("C1", "mass");
    model->formulas().parameters_with_derivatives().add_parameter("heat");
    model->formulas().parameters_with_derivatives().add_parameter("mass");
    Settings settings = settings_to(25.0);
    settings.fixed_couplings = GENERATE(false, true);
    JacobianPropagation solver(model);
    static_cast<void>(run(solver, settings));

    const auto& jacobian =
        solver.output_model().get_matrix_attribute(DataModelAttribute::JAC);
    const Eigen::MatrixXd last = jacobian.at(jacobian.num_timesteps() - 1);
    const std::vector<double> steps{10.0, 7.5, 7.5};
    constexpr double change = 1e-3;
    const double by_heat = (after_steps(steps, heavy, load + change) -
                            after_steps(steps, heavy, load - change)) /
                           (2.0 * change);
    const double by_capacity = (after_steps(steps, heavy + change) -
                                after_steps(steps, heavy - change)) /
                               (2.0 * change);
    REQUIRE(last(0, 0) == Catch::Approx(by_heat).epsilon(1e-6));
    REQUIRE(last(0, 1) == Catch::Approx(by_capacity).epsilon(1e-6));
}
