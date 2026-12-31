#include <Eigen/Core>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/jacobian_propagation.hpp"
#include "pycanha-core/solvers/model_changed_error.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/thermaldata/dense_matrix_time_series.hpp"
#include "pycanha-core/thermaldata/dense_time_series.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace {

constexpr double initial_temperature = 0.0;
constexpr double environment_temperature = 1.0;
constexpr double heat_load = 1.0;
constexpr double end_time = 5.0;
constexpr double time_step = 0.01;
constexpr double output_stride = 0.1;

constexpr double example_conductive_coupling = 1.0;
constexpr double example_capacity = 1.0;
constexpr double comparison_tolerance = 5.0e-6;

constexpr std::array<double, 6> sample_times = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0};

constexpr std::array<std::array<double, 2>, sample_times.size()>
    expected_temperature_samples = {{
        {0.0, 0.0},
        {1.0, 1.26424718},
        {2.0, 1.72933389},
        {3.0, 1.90042832},
        {4.0, 1.96336993},
        {5.0, 1.98652466},
    }};

constexpr std::array<std::array<double, 2>, sample_times.size()>
    expected_dk_samples = {{
        {0.0, 0.0},
        {1.0, 0.10364756},
        {2.0, -0.32332125},
        {3.0, -0.65149169},
        {4.0, -0.83516103},
        {5.0, -0.92588396},
    }};

constexpr std::array<std::array<double, 2>, sample_times.size()>
    expected_dc_samples = {{
        {0.0, 0.0},
        {1.0, -0.73577107},
        {2.0, -0.54134564},
        {3.0, -0.29872244},
        {4.0, -0.14652392},
        {5.0, -0.06737837},
    }};

std::shared_ptr<pycanha::ThermalMathematicalModel> make_python_example_model() {
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>(
        "jacobian_python_example");

    pycanha::Node diffusive_node(1);
    pycanha::Node boundary_node(2);

    diffusive_node.set_T(initial_temperature);
    diffusive_node.set_C(example_capacity);
    diffusive_node.set_qi(heat_load);

    boundary_node.set_type(pycanha::BOUNDARY_NODE);
    boundary_node.set_T(environment_temperature);

    model->add_node(diffusive_node);
    model->add_node(boundary_node);
    model->add_conductive_coupling(1, 2, example_conductive_coupling);

    model->parameters().add_parameter("k", example_conductive_coupling);
    model->parameters().add_parameter("C", example_capacity);

    // This is the C++ equivalent of the Python formulas GL(1,2)=k and C1=C.
    // The derivative with respect to the corresponding parameter is 1.
    model->formulas().add_formula("GL(1,2)", "k");
    model->formulas().add_formula("C1", "C");
    model->formulas().apply_formulas();
    model->formulas().parameters_with_derivatives().add_parameter("k");
    model->formulas().parameters_with_derivatives().add_parameter("C");
    return model;
}

Eigen::Index find_time_row(const pycanha::DenseTimeSeries& table,
                           double time_value) {
    for (Eigen::Index row = 0; row < table.num_timesteps(); ++row) {
        if (std::abs(table.times()(row) - time_value) < 1.0e-12) {
            return row;
        }
    }

    throw std::runtime_error(
        "Requested sample time not found in solver output");
}

Eigen::Index find_time_row(const pycanha::DenseMatrixTimeSeries& table,
                           double time_value) {
    for (Eigen::Index row = 0; row < table.num_timesteps(); ++row) {
        if (std::abs(table.time_at(row) - time_value) < 1.0e-12) {
            return row;
        }
    }

    throw std::runtime_error(
        "Requested sample time not found in solver output");
}

void require_temperature_sample(
    const pycanha::DenseTimeSeries& temperature_output, Eigen::Index row,
    const std::array<double, 2>& expected_temperature) {
    REQUIRE(
        temperature_output.times()(row) ==
        Catch::Approx(expected_temperature.at(0)).margin(comparison_tolerance));
    REQUIRE(
        temperature_output.values()(row, 0) ==
        Catch::Approx(expected_temperature.at(1)).margin(comparison_tolerance));
}

void require_jacobian_sample(
    const pycanha::DenseMatrixTimeSeries& jacobian_output, Eigen::Index row,
    const std::array<double, 2>& expected_dk,
    const std::array<double, 2>& expected_dc) {
    REQUIRE(jacobian_output.time_at(row) ==
            Catch::Approx(expected_dk.at(0)).margin(comparison_tolerance));
    REQUIRE(jacobian_output.at(row)(0, 0) ==
            Catch::Approx(expected_dk.at(1)).margin(comparison_tolerance));
    REQUIRE(jacobian_output.at(row)(0, 1) ==
            Catch::Approx(expected_dc.at(1)).margin(comparison_tolerance));
}

void require_python_example_samples(
    const pycanha::DenseTimeSeries& temperature_output,
    const pycanha::DenseMatrixTimeSeries& jacobian_output) {
    for (std::size_t sample_index = 0; sample_index < sample_times.size();
         ++sample_index) {
        const auto& expected_temperature =
            expected_temperature_samples.at(sample_index);
        const auto& expected_dk = expected_dk_samples.at(sample_index);
        const auto& expected_dc = expected_dc_samples.at(sample_index);
        const Eigen::Index row =
            find_time_row(temperature_output, sample_times.at(sample_index));
        const Eigen::Index jacobian_row =
            find_time_row(jacobian_output, sample_times.at(sample_index));

        require_temperature_sample(temperature_output, row,
                                   expected_temperature);
        require_jacobian_sample(jacobian_output, jacobian_row, expected_dk,
                                expected_dc);
    }
}

}  // namespace

TEST_CASE("JacobianPropagation reproduces the Python example",
          "[solver][transient][jacobian]") {
    auto model = make_python_example_model();

    pycanha::solvers::sensitivity::JacobianPropagation solver(model);
    pycanha::solvers::Settings settings;
    settings.max_iterations = 50;
    settings.tolerance = 1.0e-9;
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, end_time, time_step, output_stride);
    solver.initialize();
    solver.solve();

    REQUIRE(model->thermal_data().models().has_model("jacobian_propagation"));

    const auto& output_model =
        model->thermal_data().models().get_model("jacobian_propagation");
    const auto& temperature_output = output_model.T();
    const auto& jacobian_output = output_model.jacobian();
    REQUIRE(jacobian_output.rows() == 1);
    REQUIRE(jacobian_output.cols() == 2);
    REQUIRE(jacobian_output.num_timesteps() >= 2);
    REQUIRE(solver.parameter_names().size() == 2);
    REQUIRE(solver.parameter_names().at(0) == "k");
    REQUIRE(solver.parameter_names().at(1) == "C");
    REQUIRE(solver.derivative_parameter_names().size() == 2);
    REQUIRE(solver.derivative_parameter_names().at(0) == "k");
    REQUIRE(solver.derivative_parameter_names().at(1) == "C");

    require_python_example_samples(temperature_output, jacobian_output);
}

TEST_CASE("JacobianPropagation gives the same result with every configuration",
          "[solver][transient][jacobian][dense]") {
    using pycanha::solvers::Backend;
    using pycanha::solvers::Factorization;
    using pycanha::solvers::Storage;
    struct Option {
        Storage storage;
        Backend backend;
        std::optional<Factorization> factorization;
    };
    const auto option = GENERATE(
        Option{Storage::SPARSE, Backend::EIGEN, Factorization::LU},
        Option{Storage::SPARSE, Backend::EIGEN, Factorization::CHOLESKY},
        Option{Storage::SPARSE, Backend::PARDISO, std::nullopt},
        Option{Storage::SPARSE, Backend::PARDISO, Factorization::LU},
        Option{Storage::DENSE, Backend::EIGEN, std::nullopt},
        Option{Storage::DENSE, Backend::EIGEN, Factorization::LU},
        Option{Storage::DENSE, Backend::LAPACK, std::nullopt},
        Option{Storage::DENSE, Backend::LAPACK, Factorization::LU},
        Option{Storage::SPARSE, Backend::ACCELERATE, std::nullopt},
        Option{Storage::SPARSE, Backend::ACCELERATE, Factorization::LU});
    const bool needs_mkl =
        option.backend == Backend::PARDISO || option.backend == Backend::LAPACK;
    if (needs_mkl && !pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    if (option.backend == Backend::ACCELERATE &&
        !pycanha::solvers::accelerate_available()) {
        SKIP("Accelerate not available");
    }
    const bool fixed = GENERATE(false, true);
    auto model = make_python_example_model();
    pycanha::solvers::sensitivity::JacobianPropagation solver(model);
    pycanha::solvers::Settings settings;
    settings.fixed_couplings = fixed;
    settings.max_iterations = 50;
    settings.tolerance = 1.0e-9;
    settings.storage = option.storage;
    settings.backend = option.backend;
    settings.factorization = option.factorization;
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, end_time, time_step, output_stride);
    solver.initialize();
    solver.solve();
    const auto& output_model =
        model->thermal_data().models().get_model("jacobian_propagation");
    require_python_example_samples(output_model.T(), output_model.jacobian());
}

TEST_CASE("JacobianPropagation needs a derivative parameter",
          "[solver][transient][jacobian]") {
    auto model = make_python_example_model();
    static_cast<void>(
        model->formulas().parameters_with_derivatives().remove_parameter("k"));
    static_cast<void>(
        model->formulas().parameters_with_derivatives().remove_parameter("C"));
    pycanha::solvers::sensitivity::JacobianPropagation solver(model);
    solver.set_simulation_time(0.0, end_time, time_step, output_stride);
    REQUIRE_THROWS_AS(solver.initialize(), std::invalid_argument);
    REQUIRE_FALSE(solver.is_initialized());
}

TEST_CASE("JacobianPropagation refuses a parameter read with entities",
          "[solver][transient][jacobian]") {
    // QI1 reads k together with a temperature, so it has no derivatives and
    // its share of the sensitivity to k would be missing.
    auto model = make_python_example_model();
    model->formulas().add_formula("QI1", "k*T1");
    pycanha::solvers::sensitivity::JacobianPropagation solver(model);
    solver.set_simulation_time(0.0, end_time, time_step, output_stride);
    REQUIRE_THROWS_WITH(solver.initialize(),
                        Catch::Matchers::ContainsSubstring("'k'") &&
                            Catch::Matchers::ContainsSubstring("QI1"));
    REQUIRE_FALSE(solver.is_initialized());

    // Without k in the derivative set the same model solves.
    static_cast<void>(
        model->formulas().parameters_with_derivatives().remove_parameter("k"));
    REQUIRE_NOTHROW(solver.initialize());
    REQUIRE(solver.derivative_parameter_names().size() == 1);
    REQUIRE(solver.derivative_parameter_names().at(0) == "C");
}

namespace {

using pycanha::solvers::ModelChangedError;
using pycanha::solvers::sensitivity::JacobianPropagation;

// The example's load as the parameter formula QI1 = k: k equals the load, so
// the temperatures stay those of the example while their derivatives with
// respect to k gain the load's share.
void add_load_formula(pycanha::ThermalMathematicalModel& model) {
    model.formulas().add_formula("QI1", "k");
}

void set_example_time(JacobianPropagation& solver) {
    solver.set_simulation_time(0.0, end_time, time_step, output_stride);
}

// Ten steps.
void set_short_time(JacobianPropagation& solver) {
    solver.set_simulation_time(0.0, output_stride, time_step, output_stride);
}

// The message of the ModelChangedError solve() throws, empty when it throws
// none.
std::string model_change_message(JacobianPropagation& solver) {
    try {
        solver.solve();
    } catch (const ModelChangedError& error) {
        return error.what();
    }
    return {};
}

enum class Callback : std::uint8_t { SOLVER_LOOP, TIME_CHANGE, AFTER_TIMESTEP };

std::string_view name_of(Callback callback) {
    switch (callback) {
        case Callback::SOLVER_LOOP:
            return "solver loop";
        case Callback::TIME_CHANGE:
            return "time change";
        case Callback::AFTER_TIMESTEP:
            break;
    }
    return "after time step";
}

// The last derivative with respect to k of the solve of `model`.
double last_dk(const pycanha::ThermalMathematicalModel& model) {
    const auto& jacobian = model.thermal_data()
                               .models()
                               .get_model("jacobian_propagation")
                               .jacobian();
    return jacobian.at(jacobian.num_timesteps() - 1)(0, 0);
}

}  // namespace

TEST_CASE("JacobianPropagation refuses formulas edited after initialize()",
          "[solver][transient][jacobian][model_changed]") {
    const bool remove = GENERATE(false, true);
    INFO((remove ? "a formula removed" : "a formula added"));
    auto model = make_python_example_model();
    JacobianPropagation solver(model);
    set_short_time(solver);
    solver.initialize();
    solver.solve();
    const double dk = last_dk(*model);
    if (remove) {
        REQUIRE(model->formulas().remove_formula("C1"));
    } else {
        add_load_formula(*model);
    }

    const std::string message = model_change_message(solver);
    REQUIRE(message.contains("the formulas changed after initialize()"));
    REQUIRE(message.contains("call initialize() again"));
    // The results of the last solve stay.
    REQUIRE(last_dk(*model) == dk);
}

TEST_CASE("JacobianPropagation starts every solve from zero derivatives",
          "[solver][transient][jacobian]") {
    auto model = make_python_example_model();
    JacobianPropagation solver(model);
    set_short_time(solver);
    solver.initialize();
    solver.solve();
    const double dk = last_dk(*model);
    model->nodes().set_T(1, initial_temperature);
    solver.solve();
    REQUIRE(last_dk(*model) == dk);
    REQUIRE(solver.output_model().jacobian().num_timesteps() == 2);
}

TEST_CASE("JacobianPropagation refuses formulas a callback edits",
          "[solver][transient][jacobian][model_changed]") {
    const auto callback = GENERATE(Callback::SOLVER_LOOP, Callback::TIME_CHANGE,
                                   Callback::AFTER_TIMESTEP);
    // Before the first step, at its start and in its iterations.
    const int edited_call = GENERATE(1, 2, 3);
    INFO(name_of(callback) << ", call " << edited_call);
    auto model = make_python_example_model();
    JacobianPropagation solver(model);
    set_short_time(solver);
    solver.initialize();
    int calls = 0;
    const auto edit = [&model, &calls, edited_call] {
        if (++calls == edited_call) {
            add_load_formula(*model);
        }
    };
    if (callback == Callback::SOLVER_LOOP) {
        model->python_extern_callback_solver_loop = edit;
    } else if (callback == Callback::TIME_CHANGE) {
        model->python_extern_callback_transient_time_change = edit;
    } else {
        model->python_extern_callback_transient_after_timestep = edit;
    }
    model->python_callbacks_active = true;

    const std::string message = model_change_message(solver);
    REQUIRE(calls == edited_call);
    REQUIRE(message.contains("the formulas changed in the " +
                             std::string(name_of(callback)) + " callback"));
}

TEST_CASE("JacobianPropagation reads the edited formulas at initialize()",
          "[solver][transient][jacobian][model_changed]") {
    auto edited = make_python_example_model();
    JacobianPropagation edited_solver(edited);
    set_example_time(edited_solver);
    edited_solver.initialize();
    add_load_formula(*edited);
    REQUIRE_THROWS_AS(edited_solver.solve(), ModelChangedError);
    edited_solver.initialize();
    REQUIRE_NOTHROW(edited_solver.solve());

    // The same as a model that had the formula before its first initialize().
    auto added_first = make_python_example_model();
    add_load_formula(*added_first);
    JacobianPropagation added_first_solver(added_first);
    set_example_time(added_first_solver);
    added_first_solver.initialize();
    added_first_solver.solve();
    REQUIRE(last_dk(*edited) == Catch::Approx(last_dk(*added_first)));
    // The load's share is in it: without it the last sample is the
    // example's.
    REQUIRE(std::abs(last_dk(*edited) - expected_dk_samples.back().at(1)) >
            comparison_tolerance);
}

namespace {

enum class Written : std::uint8_t { LOAD, BOUNDARY_TEMPERATURE };

// Two nodes and a boundary node. The parameters multiply the capacity of node
// 1, its conductive coupling to node 2 and that of node 2 to the boundary
// node, and the radiative couplings of node 1. A callback writes the load of
// node 1, or the temperature of the boundary node, after every step: two
// steps with one value, two with the other.
std::shared_ptr<pycanha::ThermalMathematicalModel> make_written_model(
    Written written, const Eigen::Vector3d& parameters) {
    auto model =
        std::make_shared<pycanha::ThermalMathematicalModel>("written_model");
    pycanha::Node first(1);
    first.set_T(300.0);
    first.set_C(400.0);
    first.set_qi(5.0);
    pycanha::Node second(2);
    second.set_T(300.0);
    second.set_C(300.0);
    pycanha::Node boundary(3);
    boundary.set_type(pycanha::BOUNDARY_NODE);
    boundary.set_T(280.0);
    model->add_node(first);
    model->add_node(second);
    model->add_node(boundary);
    model->add_conductive_coupling(1, 2, 0.5);
    model->add_conductive_coupling(2, 3, 0.8);
    model->add_radiative_coupling(1, 2, 0.02);
    model->add_radiative_coupling(1, 3, 0.05);
    model->parameters().add_parameter("c", parameters[0]);
    model->parameters().add_parameter("g", parameters[1]);
    model->parameters().add_parameter("r", parameters[2]);
    model->formulas().add_formula("C1", "400*c");
    model->formulas().add_formula("GL(1,2)", "0.5*g");
    model->formulas().add_formula("GL(2,3)", "0.8*g");
    model->formulas().add_formula("GR(1,2)", "0.02*r");
    model->formulas().add_formula("GR(1,3)", "0.05*r");
    for (const std::string name : {"c", "g", "r"}) {
        model->formulas().parameters_with_derivatives().add_parameter(name);
    }

    model->python_extern_callback_transient_after_timestep =
        [written, step = 0, tmm = model.get()]() mutable {
            ++step;
            const bool first_value = step % 4 < 2;
            if (written == Written::LOAD) {
                tmm->nodes().set_qi(1, first_value ? 5.0 : 60.0);
            } else {
                tmm->nodes().set_T(3, first_value ? 280.0 : 330.0);
            }
        };
    model->python_callbacks_active = true;
    return model;
}

void solve_written_model(pycanha::solvers::transient::CrankNicolson& solver) {
    pycanha::solvers::Settings settings;
    settings.max_iterations = 50;
    settings.tolerance = 1.0e-11;
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, 600.0, 50.0, 600.0);
    solver.initialize();
    solver.solve();
}

// The temperatures of the two nodes at the end of a run.
Eigen::Vector2d written_temperatures(Written written,
                                     const Eigen::Vector3d& parameters) {
    auto model = make_written_model(written, parameters);
    pycanha::solvers::transient::CrankNicolson solver(model);
    solve_written_model(solver);
    return {model->nodes().get_T(1), model->nodes().get_T(2)};
}

}  // namespace

TEST_CASE("JacobianPropagation follows what a callback writes after a step",
          "[solver][transient][jacobian]") {
    const auto written = GENERATE(Written::LOAD, Written::BOUNDARY_TEMPERATURE);
    INFO((written == Written::LOAD ? "load" : "boundary temperature"));
    const Eigen::Vector3d parameters = Eigen::Vector3d::Ones();
    auto model = make_written_model(written, parameters);
    JacobianPropagation solver(model);
    solve_written_model(solver);
    const auto& jacobian = model->thermal_data()
                               .models()
                               .get_model("jacobian_propagation")
                               .jacobian();
    const Eigen::MatrixXd propagated =
        jacobian.at(jacobian.num_timesteps() - 1);
    REQUIRE(propagated.cols() == 3);

    for (Eigen::Index column = 0; column < 3; ++column) {
        const Eigen::Vector3d change = 1.0e-4 * Eigen::Vector3d::Unit(column);
        const Eigen::Vector2d central =
            (written_temperatures(written, parameters + change) -
             written_temperatures(written, parameters - change)) /
            2.0e-4;
        INFO("parameter " << column);
        REQUIRE((propagated.col(column) - central).cwiseAbs().maxCoeff() <
                1.0e-6 * central.cwiseAbs().maxCoeff());
    }
}

namespace {

// Node 1 (capacity 400 c) - 0.5 g - node 2 - 0.8 g - boundary node, with a
// radiative coupling 0.05 r from node 2 to it and a load of 60 q on node 2,
// which starts far from its balance. Node 2 has no capacity, or 2 s J/K under
// a threshold of 5 J/K, or 2 s J/K without a threshold: it follows its balance
// in about 1 s, with steps of 50 s.
enum class Held : std::uint8_t { NOTHING, UNDER_THRESHOLD, SMALL_CAPACITY };

struct LightCase {
    Held held = Held::NOTHING;
    // What a callback writes after the second step: 90 W more on node 2, or a
    // boundary node 70 K hotter.
    std::optional<Written> written;
    bool damping = true;
};

std::string name_of(const LightCase& chosen) {
    std::string text = "no capacity";
    if (chosen.held != Held::NOTHING) {
        text = chosen.held == Held::UNDER_THRESHOLD ? "under the threshold"
                                                    : "a small capacity";
    }
    if (chosen.written.has_value()) {
        text += chosen.written == Written::LOAD ? ", a load written"
                                                : ", a temperature written";
    }
    return text + (chosen.damping ? ", damping" : ", no damping");
}

std::vector<std::string> light_parameters(const LightCase& chosen) {
    std::vector<std::string> names{"c", "g", "r", "q"};
    if (chosen.held != Held::NOTHING) {
        names.emplace_back("s");
    }
    return names;
}

void write_after_second_step(pycanha::ThermalMathematicalModel& model,
                             Written written) {
    model.python_extern_callback_transient_after_timestep =
        [written, step = 0, tmm = &model]() mutable {
            if (++step != 2) {
                return;
            }
            if (written == Written::LOAD) {
                tmm->nodes().set_qs(2, 90.0);
            } else {
                tmm->nodes().set_T(3, 330.0);
            }
        };
    model.python_callbacks_active = true;
}

std::shared_ptr<pycanha::ThermalMathematicalModel> make_light_model(
    const LightCase& chosen, const Eigen::VectorXd& parameters) {
    auto model =
        std::make_shared<pycanha::ThermalMathematicalModel>("light_model");
    pycanha::Node first(1);
    first.set_T(320.0);
    pycanha::Node second(2);
    second.set_T(300.0);
    pycanha::Node boundary(3);
    boundary.set_type(pycanha::BOUNDARY_NODE);
    boundary.set_T(260.0);
    model->add_node(first);
    model->add_node(second);
    model->add_node(boundary);
    model->add_conductive_coupling(1, 2, 0.5);
    model->add_conductive_coupling(2, 3, 0.8);
    model->add_radiative_coupling(2, 3, 0.05);
    const std::vector<std::string> names = light_parameters(chosen);
    for (std::size_t index = 0; index < names.size(); ++index) {
        model->parameters().add_parameter(names[index],
                                          parameters[pycanha::to_idx(index)]);
    }
    model->formulas().add_formula("C1", "400*c");
    model->formulas().add_formula("GL(1,2)", "0.5*g");
    model->formulas().add_formula("GL(2,3)", "0.8*g");
    model->formulas().add_formula("GR(2,3)", "0.05*r");
    model->formulas().add_formula("QI2", "60*q");
    if (chosen.held != Held::NOTHING) {
        model->formulas().add_formula("C2", "2*s");
    }
    for (const std::string& name : names) {
        model->formulas().parameters_with_derivatives().add_parameter(name);
    }
    if (chosen.written.has_value()) {
        write_after_second_step(*model, *chosen.written);
    }
    return model;
}

// The temperatures of the two nodes at the end of a run of five steps. The
// damped ones are the first and the one after what the callback writes.
Eigen::Vector2d solve_light_model(
    pycanha::ThermalMathematicalModel& model,
    pycanha::solvers::transient::CrankNicolson& solver,
    const LightCase& chosen) {
    pycanha::solvers::Settings settings;
    settings.max_iterations = 50;
    settings.tolerance = 1.0e-11;
    settings.cn_oscillation_damping = chosen.damping;
    if (chosen.held == Held::UNDER_THRESHOLD) {
        settings.zero_capacity_threshold = 5.0;
    }
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, 250.0, 50.0, 250.0);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    const int jumps = chosen.written.has_value() ? 2 : 1;
    REQUIRE(solver.report().damped_steps == (chosen.damping ? jumps : 0));
    return {model.nodes().get_T(1), model.nodes().get_T(2)};
}

Eigen::Vector2d light_temperatures(const LightCase& chosen,
                                   const Eigen::VectorXd& parameters) {
    auto model = make_light_model(chosen, parameters);
    pycanha::solvers::transient::CrankNicolson solver(model);
    return solve_light_model(*model, solver, chosen);
}

}  // namespace

TEST_CASE("JacobianPropagation with a light node and jumps",
          "[solver][transient][jacobian][capacity][damping]") {
    LightCase chosen;
    chosen.held =
        GENERATE(Held::NOTHING, Held::UNDER_THRESHOLD, Held::SMALL_CAPACITY);
    chosen.written = GENERATE(
        std::optional<Written>{}, std::optional<Written>{Written::LOAD},
        std::optional<Written>{Written::BOUNDARY_TEMPERATURE});
    // Without damping every step is plain: the first one starts far from the
    // balance of node 2, which a damped one does not read.
    chosen.damping = GENERATE(true, false);
    INFO(name_of(chosen));
    const Eigen::Index count = pycanha::to_idx(light_parameters(chosen).size());
    const Eigen::VectorXd parameters = Eigen::VectorXd::Ones(count);
    auto model = make_light_model(chosen, parameters);
    JacobianPropagation solver(model);
    const Eigen::Vector2d t = solve_light_model(*model, solver, chosen);
    REQUIRE((t - light_temperatures(chosen, parameters)).cwiseAbs().maxCoeff() <
            1.0e-10);
    const auto& jacobian = solver.output_model().jacobian();
    const Eigen::MatrixXd propagated =
        jacobian.at(jacobian.num_timesteps() - 1);
    REQUIRE(propagated.cols() == count);

    for (Eigen::Index column = 0; column < count; ++column) {
        const Eigen::VectorXd change =
            1.0e-4 * Eigen::VectorXd::Unit(count, column);
        const Eigen::Vector2d central =
            (light_temperatures(chosen, parameters + change) -
             light_temperatures(chosen, parameters - change)) /
            2.0e-4;
        INFO("parameter " << column);
        REQUIRE((propagated.col(column) - central).cwiseAbs().maxCoeff() <
                1.0e-6 * central.cwiseAbs().maxCoeff());
    }
}
