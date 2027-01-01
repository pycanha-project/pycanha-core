#include <algorithm>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/utils/threads.hpp"

// initialize() fixes the number of threads of a solver: PARDISO divides the
// work for that number in its analysis, and with another one in the later
// phases it gives wrong temperatures, crashes or never ends, from about 1000
// nodes.

namespace {

using pycanha::MKL_ENABLED;
using pycanha::Node;
using pycanha::set_solver_threads;
using pycanha::set_threads;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::Settings;
using pycanha::solvers::Solver;
using pycanha::solvers::Storage;
using pycanha::solvers::steady::SteadyState;
using pycanha::solvers::transient::CrankNicolson;

using Model = std::shared_ptr<ThermalMathematicalModel>;

constexpr int plate_size = 50;
constexpr int num_nodes = plate_size * plate_size;
constexpr double plate_conductance = 2.0;
constexpr double edge_temperature = 280.0;

// Leaves both counts at their defaults, also when an assertion fails.
class RestoreThreads {
  public:
    RestoreThreads() { set_threads(0); }
    ~RestoreThreads() { set_threads(0); }
    RestoreThreads(const RestoreThreads&) = delete;
    RestoreThreads& operator=(const RestoreThreads&) = delete;
    RestoreThreads(RestoreThreads&&) = delete;
    RestoreThreads& operator=(RestoreThreads&&) = delete;
};

// The steady temperature chosen for a node of the plate, from 1.
double chosen_temperature(int number) {
    const int row = (number - 1) / plate_size;
    const int column = (number - 1) % plate_size;
    return 300.0 + (20.0 * std::sin(0.06 * column) * std::cos(0.04 * row));
}

// A plate with one edge on a boundary node, and the loads that keep the chosen
// temperatures.
Model make_known_plate() {
    auto model = std::make_shared<ThermalMathematicalModel>("known_plate");
    for (int number = 1; number <= num_nodes; ++number) {
        Node node(number);
        node.set_T(chosen_temperature(number));
        node.set_C(100.0);
        model->add_node(node);
    }
    Node edge(num_nodes + 1);
    edge.set_type(pycanha::BOUNDARY_NODE);
    edge.set_T(edge_temperature);
    model->add_node(edge);

    std::vector<double> loads(pycanha::to_sizet(num_nodes) + 2U, 0.0);
    const auto join = [&model, &loads](int first, int second) {
        const double other =
            second > num_nodes ? edge_temperature : chosen_temperature(second);
        const double heat =
            plate_conductance * (chosen_temperature(first) - other);
        loads.at(pycanha::to_sizet(first)) += heat;
        loads.at(pycanha::to_sizet(second)) -= heat;
        model->add_conductive_coupling(first, second, plate_conductance);
    };
    for (int number = 1; number <= num_nodes; ++number) {
        if (number % plate_size != 0) {
            join(number, number + 1);
        }
        if (number + plate_size <= num_nodes) {
            join(number, number + plate_size);
        }
        if (number % plate_size == 1) {
            join(number, num_nodes + 1);
        }
    }
    for (int number = 1; number <= num_nodes; ++number) {
        model->nodes().set_qi(number, loads.at(pycanha::to_sizet(number)));
    }
    return model;
}

double largest_error(const Model& model) {
    double error = 0.0;
    for (int number = 1; number <= num_nodes; ++number) {
        error = std::max(error, std::abs(model->nodes().get_T(number) -
                                         chosen_temperature(number)));
    }
    return error;
}

// A steady state that starts 1 K away from the chosen temperatures, or a
// transient that starts on them and has to stay.
std::unique_ptr<Solver> make_solver(const Model& model, bool transient,
                                    Storage storage) {
    Settings settings;
    settings.storage = storage;
    settings.tolerance = 1e-6;
    std::unique_ptr<Solver> solver;
    if (transient) {
        settings.end_time = 30.0;
        settings.time_step = 10.0;
        solver = std::make_unique<CrankNicolson>(model);
    } else {
        for (int number = 1; number <= num_nodes; ++number) {
            model->nodes().set_T(number, chosen_temperature(number) + 1.0);
        }
        solver = std::make_unique<SteadyState>(model);
    }
    solver->set_settings(settings);
    return solver;
}

// A solver initialised with two threads.
struct Ready {
    Model model;
    std::unique_ptr<Solver> solver;
};

Ready make_ready(bool transient, Storage storage) {
    Ready ready;
    ready.model = make_known_plate();
    ready.solver = make_solver(ready.model, transient, storage);
    set_solver_threads(2);
    ready.solver->initialize();
    return ready;
}

}  // namespace

TEST_CASE("A solver keeps its threads when more are allowed",
          "[solver][threads]") {
    if (!MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const RestoreThreads restore;
    const bool transient = GENERATE(false, true);
    const Storage storage = GENERATE(Storage::SPARSE, Storage::DENSE);
    const auto [model, solver] = make_ready(transient, storage);
    set_solver_threads(4);
    REQUIRE(solver->is_initialized());
    solver->solve();
    REQUIRE(solver->converged());
    REQUIRE(largest_error(model) < 1e-6);
    // One warning, and not one in every solve.
    REQUIRE(solver->report().warnings.size() == 1);
    solver->solve();
    REQUIRE(solver->report().warnings.empty());
}

TEST_CASE("A solver refuses fewer threads until initialize()",
          "[solver][threads]") {
    if (!MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const RestoreThreads restore;
    const bool transient = GENERATE(false, true);
    const Storage storage = GENERATE(Storage::SPARSE, Storage::DENSE);
    const auto [model, solver] = make_ready(transient, storage);
    set_solver_threads(1);
    REQUIRE_FALSE(solver->is_initialized());
    REQUIRE_THROWS_AS(solver->solve(), std::runtime_error);
    solver->initialize();
    solver->solve();
    REQUIRE(solver->converged());
    REQUIRE(largest_error(model) < 1e-6);
}

TEST_CASE("The threads of an initialised solver are frozen",
          "[solver][threads]") {
    if (!MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const RestoreThreads restore;
    const auto [model, solver] =
        make_ready(/*transient=*/false, Storage::SPARSE);
    REQUIRE_THROWS_AS(solver->set("threads", 4), std::runtime_error);
    solver->deinitialize();
    REQUIRE_NOTHROW(solver->set("threads", 4));
}

TEST_CASE("A callback cannot change the threads of the solve that runs",
          "[solver][threads]") {
    if (!MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const RestoreThreads restore;
    const bool transient = GENERATE(false, true);
    const int later = GENERATE(1, 4);
    INFO((transient ? "transient, 2 threads and then " : "steady, 2 and then ")
         << later);
    const Model model = make_known_plate();
    const auto solver = make_solver(model, transient, Storage::SPARSE);
    model->python_extern_callback_solver_loop = [later]() {
        set_solver_threads(later);
    };
    model->python_callbacks_active = true;
    set_solver_threads(2);
    solver->initialize();
    solver->solve();
    REQUIRE(solver->converged());
    REQUIRE(largest_error(model) < 1e-6);
}

TEST_CASE("initialize() does not reuse an analysis for other threads",
          "[solver][threads]") {
    if (!MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const RestoreThreads restore;
    const bool transient = GENERATE(false, true);
    const bool setting = GENERATE(false, true);
    INFO((transient ? "transient, " : "steady, ")
         << (setting ? "setting" : "global"));
    const Model model = make_known_plate();
    const auto solver = make_solver(model, transient, Storage::SPARSE);
    const std::function<void(int)> use =
        setting ? std::function<void(int)>([&solver](int threads) {
            solver->set("threads", threads);
        })
                : std::function<void(int)>(
                      [](int threads) { set_solver_threads(threads); });
    use(4);
    static_cast<void>(solver->estimate_memory());
    use(2);
    solver->initialize();
    solver->solve();
    REQUIRE(solver->converged());
    REQUIRE(largest_error(model) < 1e-6);
}

TEST_CASE("Eigen solvers do not depend on the number of threads",
          "[solver][threads]") {
    const RestoreThreads restore;
    const Model model = make_known_plate();
    const auto solver =
        make_solver(model, /*transient=*/false, Storage::SPARSE);
    solver->set("backend", "EIGEN");
    set_solver_threads(4);
    solver->initialize();
    set_solver_threads(1);
    REQUIRE(solver->is_initialized());
    solver->solve();
    REQUIRE(solver->converged());
    REQUIRE(solver->report().warnings.empty());
}
