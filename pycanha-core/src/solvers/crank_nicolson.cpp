#include "pycanha-core/solvers/crank_nicolson.hpp"

#include <spdlog/spdlog.h>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "factorizer.hpp"
#include "linearized_network.hpp"
#include "memory.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/sparse_time_series.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "pycanha-core/utils/profiling.hpp"

namespace pycanha::solvers::transient {

namespace {

constexpr std::array<DataModelAttribute, 13> dense_attributes = {
    DataModelAttribute::T,   DataModelAttribute::C,  DataModelAttribute::QS,
    DataModelAttribute::QA,  DataModelAttribute::QE, DataModelAttribute::QI,
    DataModelAttribute::QR,  DataModelAttribute::A,  DataModelAttribute::APH,
    DataModelAttribute::EPS, DataModelAttribute::FX, DataModelAttribute::FY,
    DataModelAttribute::FZ,
};

// The output model, its columns labelled by node number and submodel in the
// internal node order, with the submodel names of the model now. Without
// submodel nodes the keys are the numbers, which skips decoding them. The
// numbers are copied because NodeNum and Index are distinct types on macOS.
DataModel build_output_labels(const Nodes& nodes) {
    std::vector<std::string> names;
    for (const SubmodelId submodel : nodes.submodel_ids()) {
        const auto id = to_sizet(std::to_underlying(submodel));
        if (names.size() <= id) {
            names.resize(id + 1);
        }
        names[id] = nodes.submodel_name(submodel);
    }
    if (!nodes.has_submodel_nodes()) {
        const auto keys = nodes.node_keys();
        std::vector<Index> numbers(keys.begin(), keys.end());
        std::vector<SubmodelId> submodels(numbers.size(), ROOT_SUBMODEL);
        return {std::move(numbers), std::move(submodels), std::move(names)};
    }
    auto [node_nums, submodels] = nodes.node_numbers_sm();
    std::vector<Index> numbers(node_nums.begin(), node_nums.end());
    return {std::move(numbers), std::move(submodels), std::move(names)};
}

void set_dense_output(DataModel& model, DataModelAttribute attribute,
                      Index row_index, double time,
                      const Eigen::Ref<const Eigen::VectorXd>& values) {
    model.get_dense_attribute(attribute).set_row(row_index, time, values);
}

Eigen::VectorXd densify_sparse_vector(const Eigen::SparseVector<double>& sparse,
                                      Index size) {
    Eigen::VectorXd dense = Eigen::VectorXd::Zero(size);
    for (Eigen::SparseVector<double>::InnerIterator it(sparse); it; ++it) {
        dense(it.index()) = it.value();
    }

    return dense;
}

// The node load behind the attribute (empty or one value per node), null for
// any other attribute.
const std::vector<double>* load_attribute(const Nodes& nodes,
                                          DataModelAttribute attribute) {
    switch (attribute) {
        case DataModelAttribute::QS:
            return &nodes.qs_vector;
        case DataModelAttribute::QA:
            return &nodes.qa_vector;
        case DataModelAttribute::QE:
            return &nodes.qe_vector;
        case DataModelAttribute::QI:
            return &nodes.qi_vector;
        case DataModelAttribute::QR:
            return &nodes.qr_vector;
        default:
            return nullptr;
    }
}

// The node attribute stored as a sparse vector, null for T, C and the loads.
const Eigen::SparseVector<double>* sparse_attribute(
    const Nodes& nodes, DataModelAttribute attribute) {
    switch (attribute) {
        case DataModelAttribute::A:
            return &nodes.a_vector;
        case DataModelAttribute::APH:
            return &nodes.aph_vector;
        case DataModelAttribute::EPS:
            return &nodes.eps_vector;
        case DataModelAttribute::FX:
            return &nodes.fx_vector;
        case DataModelAttribute::FY:
            return &nodes.fy_vector;
        case DataModelAttribute::FZ:
            return &nodes.fz_vector;
        default:
            return nullptr;
    }
}

SparseTimeSeries::SparseMatrixType build_full_coupling_matrix(
    const CouplingMatrices& matrices) {
    using SparseMatrix = SparseTimeSeries::SparseMatrixType;
    using StorageIndex = SparseMatrix::StorageIndex;
    using Triplet = Eigen::Triplet<double, StorageIndex>;

    const Index nd = matrices.sparse_dd().rows();
    const Index total_nodes =
        matrices.sparse_db().rows() + matrices.sparse_db().cols();

    std::vector<Triplet> triplets;
    triplets.reserve(to_sizet((matrices.sparse_dd().nonZeros() * 2) +
                              (matrices.sparse_db().nonZeros() * 2) +
                              (matrices.sparse_bb().nonZeros() * 2)));

    for (Index row = 0; row < matrices.sparse_dd().outerSize(); ++row) {
        for (SparseMatrix::InnerIterator it(matrices.sparse_dd(), row); it;
             ++it) {
            triplets.emplace_back(static_cast<StorageIndex>(it.row()),
                                  static_cast<StorageIndex>(it.col()),
                                  it.value());
            if (it.row() != it.col()) {
                triplets.emplace_back(static_cast<StorageIndex>(it.col()),
                                      static_cast<StorageIndex>(it.row()),
                                      it.value());
            }
        }
    }

    for (Index row = 0; row < matrices.sparse_db().outerSize(); ++row) {
        for (SparseMatrix::InnerIterator it(matrices.sparse_db(), row); it;
             ++it) {
            const Index boundary_col = nd + it.col();
            triplets.emplace_back(static_cast<StorageIndex>(it.row()),
                                  static_cast<StorageIndex>(boundary_col),
                                  it.value());
            triplets.emplace_back(static_cast<StorageIndex>(boundary_col),
                                  static_cast<StorageIndex>(it.row()),
                                  it.value());
        }
    }

    for (Index row = 0; row < matrices.sparse_bb().outerSize(); ++row) {
        for (SparseMatrix::InnerIterator it(matrices.sparse_bb(), row); it;
             ++it) {
            const Index mapped_row = nd + it.row();
            const Index mapped_col = nd + it.col();
            triplets.emplace_back(static_cast<StorageIndex>(mapped_row),
                                  static_cast<StorageIndex>(mapped_col),
                                  it.value());
            if (mapped_row != mapped_col) {
                triplets.emplace_back(static_cast<StorageIndex>(mapped_col),
                                      static_cast<StorageIndex>(mapped_row),
                                      it.value());
            }
        }
    }

    SparseMatrix output(total_nodes, total_nodes);
    output.setFromTriplets(triplets.begin(), triplets.end(),
                           [](double lhs, double rhs) { return lhs + rhs; });
    output.makeCompressed();
    return output;
}

// Bytes of one stored sample of build_full_coupling_matrix(), which holds
// both triangles of every block.
std::int64_t full_coupling_bytes(const CouplingMatrices& matrices,
                                 Index total_nodes) {
    constexpr auto entry_bytes =
        static_cast<std::int64_t>(sizeof(double) + sizeof(int));
    const auto stored = static_cast<std::int64_t>(
        matrices.sparse_dd().nonZeros() + matrices.sparse_db().nonZeros() +
        matrices.sparse_bb().nonZeros());
    return (2 * stored * entry_bytes) +
           ((static_cast<std::int64_t>(total_nodes) + 1) *
            static_cast<std::int64_t>(sizeof(int))) +
           static_cast<std::int64_t>(sizeof(double));
}

void append_or_replace_sparse_sample(SparseTimeSeries& series, double time,
                                     SparseTimeSeries::SparseMatrixType matrix,
                                     double eps_time) {
    if ((series.num_timesteps() > 0) &&
        (std::abs(series.time_at(series.num_timesteps() - 1) - time) <=
         eps_time)) {
        series.at(series.num_timesteps() - 1) = std::move(matrix);
        return;
    }

    series.push_back(time, std::move(matrix));
}

// Calls visit(row, column, value) for every coupling that is not zero.
template <typename Visit>
void for_each_coupling(const SpMatRow& couplings, const Visit& visit) {
    for (Index row = 0; row < couplings.outerSize(); ++row) {
        for (SpMatRow::InnerIterator it(couplings, row); it; ++it) {
            if (it.value() != 0.0) {
                visit(row, it.col(), it.value());
            }
        }
    }
}

void reserve(StepHistory& history, std::size_t steps, bool energy_balance) {
    history.time.reserve(steps);
    history.iterations.reserve(steps);
    history.max_dT.reserve(steps);
    history.converged.reserve(steps);
    history.damped.reserve(steps);
    history.energy_balance.reserve(energy_balance ? steps : 0);
}

}  // namespace

CrankNicolson::CrankNicolson(
    std::shared_ptr<ThermalMathematicalModel> tmm_shptr)
    : CrankNicolson(std::move(tmm_shptr), SolverType::CRANK_NICOLSON) {}

CrankNicolson::CrankNicolson(
    std::shared_ptr<ThermalMathematicalModel> tmm_shptr, SolverType type)
    : Solver(std::move(tmm_shptr), type) {}

CrankNicolson::~CrankNicolson() = default;

void CrankNicolson::set_simulation_time(double start_time, double end_time,
                                        double time_step,
                                        double output_interval) {
    if (end_time < start_time) {
        throw std::invalid_argument("end_time must not be before start_time");
    }
    if (!(time_step > 0.0)) {
        throw std::invalid_argument("time_step must be positive");
    }
    if (output_interval < 0.0) {
        throw std::invalid_argument("output_interval must not be negative");
    }
    Settings replacement = settings();
    replacement.start_time = start_time;
    replacement.end_time = end_time;
    replacement.time_step = time_step;
    replacement.output_interval = output_interval;
    set_settings(replacement);
}

DataModel& CrankNicolson::output_model() {
    return tmm.thermal_data().models().get_model(_resolved.output_name);
}

const DataModel& CrankNicolson::output_model() const {
    return tmm.thermal_data().models().get_model(_resolved.output_name);
}

void CrankNicolson::initialize() {
    const auto start = Clock::now();
    begin_initialize_report();
    if (preparation_matches()) {
        // estimate_memory() built the pattern and ran the analysis.
        initialize_common();
    } else {
        prepare(/*log_warnings=*/true);
    }
    compile_formulas();
    _network->allocate();
    if (const auto hint = _network->hint(_resolved)) {
        warn(*hint);
    }
    create_output_model();
    SPDLOG_LOGGER_INFO(get_logger(), "{} initializing ({})", name(),
                       detail::describe(_resolved, _symmetric));
    _prepared = false;
    _initialized = true;
    end_initialize_report(start);
}

void CrankNicolson::prepare(bool log_warnings) {
    release();
    // Throws before anything is built when the settings contradict.
    initialize_common(log_warnings);
    compute_output_schedule();
    _symmetric = _resolved.factorization == Factorization::CHOLESKY;
    _network =
        detail::make_network(_resolved,
                             {.conductive = &KLdd,
                              .conductive_boundary = &KLdb,
                              .radiative = &KRdd,
                              .radiative_boundary = &KRdb},
                             {.symmetric = _symmetric,
                              .radiation = has_radiation(),
                              .skip_unchanged = false,
                              .keep_matrix = false,
                              .fixed_couplings = _resolved.fixed_couplings});

    _rhs = VectorXd::Zero(nd);
    _capacities_n0 = VectorXd::Zero(nd);
    _t_n0 = VectorXd::Zero(nd);
    _capacities = VectorXd::Zero(nd);
    _capacity_diagonal = VectorXd::Zero(nd);
    _radiation_linear_term = VectorXd::Zero(nd);
    _kt_q_n0 = VectorXd::Zero(nd);
    _kt_q_end = VectorXd::Zero(_resolved.cn_oscillation_damping ? nd : 0);
    _a_times_t = VectorXd::Zero(nd);
    _ones_domain = VectorXd::Ones(nd);
    _ones_boundary = VectorXd::Ones(nb);
    _t3_domain = VectorXd::Zero(nd);
    _t4_domain = VectorXd::Zero(nd);
    _t4_boundary = VectorXd::Zero(nb);
    // Here, so that estimate_memory() counts them.
    find_zero_capacity_nodes();

    if (!_network->analyze()) {
        throw std::runtime_error(std::string(name()) + ": analysis failed (" +
                                 _network->error_message() + ")");
    }
    mark_prepared();
}

SolverMemory CrankNicolson::memory_now() const {
    using detail::bytes_of;
    SolverMemory memory;
    if (_network) {
        memory.factors = _network->factor_bytes();
        memory.exact = _network->factor_bytes_exact();
        memory.matrix = _network->matrix_bytes();
    }
    memory.matrix +=
        bytes_of(_rhs) + bytes_of(_capacities_n0) + bytes_of(_t_n0) +
        bytes_of(_capacities) + bytes_of(_capacity_diagonal) +
        bytes_of(_zero_capacity_nodes) + bytes_of(_t3_domain) +
        bytes_of(_t4_domain) + bytes_of(_t4_boundary) +
        bytes_of(_radiation_linear_term) + bytes_of(_kt_q_n0) +
        bytes_of(_kt_q_end) + bytes_of(_a_times_t) + bytes_of(_ones_domain) +
        bytes_of(_ones_boundary) + common_bytes();
    memory.output = output_bytes();
    return memory;
}

std::int64_t CrankNicolson::output_bytes() const {
    const auto samples = static_cast<std::int64_t>(num_outputs);
    const auto& attributes = _resolved.output_attributes;
    // A dense sample stores one value per node and its time.
    const auto dense_sample = static_cast<std::int64_t>(
        (static_cast<std::size_t>(N) + 1) * sizeof(double));
    const auto dense_stored = static_cast<std::int64_t>(
        std::ranges::count_if(dense_attributes, [&attributes](auto attribute) {
            return attributes.contains(attribute);
        }));
    std::int64_t bytes = samples * dense_stored * dense_sample;
    if (attributes.contains(DataModelAttribute::KL)) {
        bytes += samples * full_coupling_bytes(ltcs, N);
    }
    if (attributes.contains(DataModelAttribute::KR)) {
        bytes += samples * full_coupling_bytes(rtcs, N);
    }
    return bytes;
}

void CrankNicolson::compute_output_schedule() {
    const double total_sim_time = _resolved.end_time - _resolved.start_time;
    num_time_steps = static_cast<int>(
        std::ceil((total_sim_time - eps_time) / _resolved.time_step));
    num_time_steps = std::max(num_time_steps, 1);

    if (_resolved.output_interval <= 0.0) {
        wait_n_dtimes = num_time_steps;
    } else {
        wait_n_dtimes = static_cast<int>(std::ceil(
            (_resolved.output_interval - eps_time) / _resolved.time_step));
        wait_n_dtimes = std::max(wait_n_dtimes, 1);
    }

    num_outputs = ((num_time_steps - 1) / wait_n_dtimes) + 2;
    num_outputs = std::max(num_outputs, 2);
}

void CrankNicolson::create_output_model() {
    const auto& attributes = _resolved.output_attributes;
    DataModel model = build_output_labels(tmm.nodes());
    for (const auto attribute : dense_attributes) {
        if (attributes.contains(attribute)) {
            model.get_dense_attribute(attribute).resize(num_outputs, N);
        }
    }
    if (attributes.contains(DataModelAttribute::KL)) {
        model.get_sparse_attribute(DataModelAttribute::KL)
            .reserve(to_sizet(num_outputs));
    }
    if (attributes.contains(DataModelAttribute::KR)) {
        model.get_sparse_attribute(DataModelAttribute::KR)
            .reserve(to_sizet(num_outputs));
    }

    tmm.thermal_data().models().add_model(_resolved.output_name,
                                          std::move(model));
}

void CrankNicolson::save_output_data() {
    auto& model = output_model();
    const auto& attributes = _resolved.output_attributes;

    for (const auto attribute : dense_attributes) {
        if (!attributes.contains(attribute)) {
            continue;
        }
        if (attribute == DataModelAttribute::T) {
            set_dense_output(model, attribute, idata_out, time, T);
        } else if (attribute == DataModelAttribute::C) {
            set_dense_output(model, attribute, idata_out, time, C);
        } else if (const auto* load = load_attribute(tmm.nodes(), attribute);
                   load != nullptr) {
            if (std::cmp_equal(load->size(), N)) {
                set_dense_output(
                    model, attribute, idata_out, time,
                    Eigen::Map<const Eigen::VectorXd>(load->data(), N));
            } else {
                set_dense_output(model, attribute, idata_out, time,
                                 Eigen::VectorXd::Zero(N));
            }
        } else {
            set_dense_output(model, attribute, idata_out, time,
                             densify_sparse_vector(
                                 *sparse_attribute(tmm.nodes(), attribute), N));
        }
    }
    if (attributes.contains(DataModelAttribute::KL)) {
        append_or_replace_sparse_sample(
            model.get_sparse_attribute(DataModelAttribute::KL), time,
            build_full_coupling_matrix(ltcs), eps_time);
    }
    if (attributes.contains(DataModelAttribute::KR)) {
        auto couplings = build_full_coupling_matrix(rtcs);
        if (_retracer != nullptr) {
            // The overflow is part of the radiative couplings of the step.
            const auto& overflow = _retracer->overflow();
            if (overflow.nonZeros() > 0) {
                couplings += overflow;
                couplings +=
                    SparseTimeSeries::SparseMatrixType(overflow.transpose());
                couplings.makeCompressed();
            }
        }
        append_or_replace_sparse_sample(
            model.get_sparse_attribute(DataModelAttribute::KR), time,
            std::move(couplings), eps_time);
    }
}

void CrankNicolson::outputs_first_last() {
    PYCANHA_PROFILE_SCOPE("Outputs");
    if (idata_out == 0) {
        save_output_data();
    } else if (idata_out < num_outputs - 1) {
        idata_out = num_outputs - 1;
        save_output_data();
    }
}

void CrankNicolson::outputs() {
    PYCANHA_PROFILE_SCOPE("Outputs");
    if (((time_iter + 1) % wait_n_dtimes) == 0) {
        ++idata_out;
        save_output_data();
    }
}

void CrankNicolson::restart_solve() {
    if (!_initialized) {
        throw std::invalid_argument(
            std::string(name()) +
            " has not been initialized. Call initialize() before solve().");
    }

    _converged = false;
    _inside_step = false;
    time = _resolved.start_time;
    tmm.time = time;

    time_iter = -1;
    idata_out = 0;

    SPDLOG_LOGGER_DEBUG(pycanha::get_logger(), "(Re)starting solve...");
}

void CrankNicolson::solve() {
    // Throws first when the solver is not initialised.
    restart_solve();
    check_formulas_unchanged({});
    const auto start = Clock::now();
    begin_solve_report();
    refresh_live_settings();
    _network->apply_live_settings(_resolved);
    _network->begin_solve();
    SPDLOG_LOGGER_INFO(get_logger(), "{} solving...", name());

    const FormulaExecutionGuard formula_execution(*this);
    reserve(_report.history, to_sizet(num_time_steps),
            _resolved.energy_balance);
    begin_retracer();
    begin_relaxation();

    callback_transient_time_change();
    check_formulas_unchanged("time change");
    callback_solver_loop();
    check_formulas_unchanged("solver loop");
    report_zero_capacity_nodes();
    outputs_first_last();

    int damped_later = 0;
    for (time_iter = 0; time_iter < num_time_steps; ++time_iter) {
        callback_solver_loop();
        check_formulas_unchanged("solver loop");
        const bool damped = begin_step();
        const double end = time + _resolved.time_step;

        int iterations = 0;
        bool converged = true;
        VectorXd middle_change;
        if (damped) {
            ++_report.damped_steps;
            damped_later += time_iter > 0 ? 1 : 0;
            converged =
                iterate_until(time + (0.5 * _resolved.time_step), iterations);
            if (!converged) {
                middle_change = dTd;
            }
            if (_resolved.energy_balance) {
                add_to_energy_balance();
            }
            store_start();
        }
        const bool end_converged = iterate_until(end, iterations);
        if (end_converged && !converged) {
            // The report lists the change of the half that did not converge.
            dTd = middle_change;
            max_dT = dTd.cwiseAbs().maxCoeff();
        }
        converged = converged && end_converged;
        record_step_iterations(time_iter, time, iterations, converged);
        _report.history.damped.push_back(static_cast<std::uint8_t>(damped));
        if (_resolved.energy_balance) {
            add_to_energy_balance();
            _report.history.energy_balance.push_back(_energy_balance);
            _report.energy_balance =
                std::max(_report.energy_balance, std::abs(_energy_balance));
        }
        if (_resolved.cn_oscillation_damping) {
            store_heat_flux_at_end();
        }
        _inside_step = false;

        callback_transient_after_timestep();
        check_formulas_unchanged("after time step");
        outputs();
    }

    outputs_first_last();
    report_damped_steps(damped_later);
    record_retracer();
    finish_solve_report(start);
    end_retracer();
}

void CrankNicolson::deinitialize() { release(); }

void CrankNicolson::release() noexcept {
    _network.reset();
    _symmetric = false;
    _prepared = false;
    _initialized = false;
}

void CrankNicolson::find_zero_capacity_nodes() {
    _zero_capacity_nodes.clear();
    const double threshold = _resolved.zero_capacity_threshold;
    if (!_resolved.zero_capacity_handling || (Cd.array() > threshold).all()) {
        return;
    }
    for (Index node = 0; node < nd; ++node) {
        if (Cd[node] <= threshold) {
            _zero_capacity_nodes.push_back(node);
        }
    }
}

void CrankNicolson::report_zero_capacity_nodes() {
    const double threshold = _resolved.zero_capacity_threshold;
    const Index count = (Cd.array() <= threshold).count();
    if (count == 0) {
        return;
    }
    if (!_resolved.zero_capacity_handling) {
        warn(std::format(
            "{} of {} nodes have no capacity and zero_capacity_handling = "
            "false: their temperatures can alternate from step to step "
            "without settling",
            count, nd));
        return;
    }
    const double total = Cd.sum();
    const double held = (Cd.array() <= threshold).select(Cd, 0.0).sum();
    const double percent = total > 0.0 ? 100.0 * held / total : 0.0;
    constexpr double large_percent = 1.0;
    if (percent > large_percent) {
        warn(std::format(
            "{} of {} nodes have C <= zero_capacity_threshold = {} J/K and "
            "hold {:.3g} % of the capacity of the model: their steps are "
            "first order in time; a lower threshold takes fewer nodes",
            count, nd, threshold, percent));
        return;
    }
    SPDLOG_LOGGER_INFO(get_logger(),
                       "{}: {} of {} nodes are zero-capacity nodes (C <= {} "
                       "J/K), with {:.3g} % of the capacity of the model.",
                       name(), count, nd, threshold, percent);
}

bool CrankNicolson::begin_step() {
    find_zero_capacity_nodes();
    const bool damping = _resolved.cn_oscillation_damping;
    if (damping) {
        // Kept from the last step: build_capacities() writes the others.
        _capacities_n0.swap(_capacities);
    }
    build_conductance_matrix();
    build_heat_flux();
    store_heat_flux_at_n0();
    const bool damped = damping && starts_with_jump();
    if (_resolved.energy_balance) {
        // Half of what enters at the start of a plain step: the exchange
        // between the nodes cancels in the sum.
        _energy_balance = damped ? 0.0 : -0.5 * _kt_q_n0.sum();
    }
    if (damped) {
        _kt_q_n0.setZero();
    } else {
        for (const Index node : _zero_capacity_nodes) {
            _kt_q_n0[node] = 0.0;
        }
    }
    store_start();
    _inside_step = true;
    return damped;
}

bool CrankNicolson::starts_with_jump() {
    PYCANHA_PROFILE_SCOPE("Jump test");
    // build_rhs() writes it later.
    VectorXd& diagonal = _rhs;
    _network->diagonal(diagonal);
    // Below this C / G a plain step changes the sign of what is left of a
    // jump instead of only making it smaller.
    const double light = 0.5 * _resolved.time_step;
    const double tolerance = _resolved.cn_oscillation_tolerance;
    for (Index node = 0; node < nd; ++node) {
        const double conductance = diagonal[node] - _capacity_diagonal[node];
        const double capacity = _capacities[node];
        if (capacity > light * conductance) {
            continue;
        }
        if (time_iter == 0) {
            return true;
        }
        // What goes on from step to step is the rate of change f / C: with a
        // capacity that falls, the same heat flow is out of balance.
        const double capacity_end = _capacities_n0[node];
        const double kept =
            capacity < capacity_end ? capacity / capacity_end : 1.0;
        if (std::abs(_kt_q_n0[node] - (kept * _kt_q_end[node])) >
            tolerance * conductance) {
            return true;
        }
    }
    return false;
}

void CrankNicolson::store_start() {
    _capacities_n0 = _capacities;
    _t_n0 = Td;
}

bool CrankNicolson::iterate_until(double end, int& iterations) {
    time = end;
    tmm.time = time;
    callback_transient_time_change();
    check_formulas_unchanged("time change");

    begin_relaxation_loop();
    for (solver_iter = 0; solver_iter < _resolved.max_iterations;
         ++solver_iter) {
        ++iterations;
        callback_solver_loop();
        check_formulas_unchanged("solver loop");
        build_conductance_matrix();
        build_heat_flux();
        solve_step();

        // On the whole change dTd, whatever the relaxation.
        const bool converged = temperature_convergence_check();

        {
            PYCANHA_PROFILE_SCOPE("Write Td in TMM");
            const double factor = relaxation_factor(converged);
            if (factor < 1.0) {
                Td += factor * dTd;
            } else {
                Td = Td_solver;
            }
        }
        // The retracer judges the temperatures this solve produced against
        // the trace whose couplings it used.
        if (converged && retracer_accepts()) {
            return true;
        }
    }
    return false;
}

void CrankNicolson::build_capacities() {
    PYCANHA_PROFILE_SCOPE("Build C");
    _capacities = Cd;
    if (_inside_step &&
        _resolved.capacity_scheme == CapacityScheme::AVERAGE_CAPACITY) {
        // (C^n + C)/2 on the change T - T^n.
        _capacity_diagonal =
            (_capacities + _capacities_n0) / _resolved.time_step;
    } else {
        _capacity_diagonal = (2.0 / _resolved.time_step) * _capacities;
    }
    // C/dt (T - T^n) = f: implicit Euler, the heat flow at the end only.
    for (const Index node : _zero_capacity_nodes) {
        _capacity_diagonal[node] *= 0.5;
    }
}

// -K + 2C/dt at the current temperatures, couplings and capacities (with
// capacity_scheme = AVERAGE_CAPACITY, inside a step, the mean of C and C^n;
// C/dt in the zero-capacity nodes).
void CrankNicolson::build_conductance_matrix() {
    build_capacities();
    PYCANHA_PROFILE_SCOPE("Linearization");
    _t3_domain = (4.0 * STF_BOLTZ) * Td.array().cube();
    _t4_domain = STF_BOLTZ * Td.array().square().square();
    _t4_boundary = STF_BOLTZ * Tb.array().square().square();
    _network->linearize(_t3_domain, Td, _capacity_diagonal,
                        _radiation_linear_term);
}

void CrankNicolson::build_heat_flux() {
    PYCANHA_PROFILE_SCOPE("Build Q");
    sum_loads();
    new (&Qd) WrappVectorXd(Q.data(), nd);
    Qd += _radiation_linear_term + KLdb * Tb + KRdb * _t4_boundary;
}

void CrankNicolson::store_heat_flux_at_n0() {
    PYCANHA_PROFILE_SCOPE("Store Q_n0");
    // K Td + Qd, with K = -A: the network holds A + 2C/dt.
    _network->multiply(Td, _kt_q_n0);
    _kt_q_n0 = Qd - _kt_q_n0 + _capacity_diagonal.cwiseProduct(Td);
}

void CrankNicolson::store_heat_flux_at_end() {
    PYCANHA_PROFILE_SCOPE("Store Q_end");
    // f in D (T - T^n) = f + f^n, with f^n weighed as in build_rhs(): it needs
    // no matrix.
    _kt_q_end = _capacity_diagonal.cwiseProduct(Td - _t_n0);
    if (_resolved.capacity_scheme == CapacityScheme::AVERAGE_CAPACITY) {
        _kt_q_end -= _kt_q_n0;
    } else {
        _kt_q_end.array() -=
            (_capacities_n0.array() > 0.0)
                .select(_capacities.array() / _capacities_n0.array(), 1.0) *
            _kt_q_n0.array();
    }
}

void CrankNicolson::add_to_energy_balance() {
    PYCANHA_PROFILE_SCOPE("Energy balance");
    const double stored = 0.5 * (_capacities + _capacities_n0).dot(Td - _t_n0) /
                          _resolved.time_step;
    _energy_balance += stored - (0.5 * heat_entering());
}

double CrankNicolson::heat_entering() {
    sum_loads();
    double heat = Q.head(nd).sum();
    for_each_coupling(KLdb,
                      [this, &heat](Index node, Index boundary, double value) {
                          heat += value * (Tb[boundary] - Td[node]);
                      });
    for_each_coupling(
        KRdb, [this, &heat](Index node, Index boundary, double value) {
            const double squared = Td[node] * Td[node];
            heat += value *
                    (_t4_boundary[boundary] - (STF_BOLTZ * squared * squared));
        });
    return heat;
}

void CrankNicolson::report_damped_steps(int damped) {
    // Up to a share of 10 % the error the damped steps add stays small.
    constexpr int least = 10;
    if (damped < least || 10 * damped <= num_time_steps - 1) {
        return;
    }
    warn(std::format(
        "{} of {} time steps ({:.3g} %) were damped; each one costs about as "
        "much as two and is first order in time. Write what depends on the "
        "time in the time-change callback and not after each step; or raise "
        "cn_oscillation_tolerance ({} K); or take a shorter time step, only if "
        "the loads really change that fast",
        _report.damped_steps, _report.steps,
        100.0 * _report.damped_steps / _report.steps,
        _resolved.cn_oscillation_tolerance));
}

void CrankNicolson::build_rhs() {
    PYCANHA_PROFILE_SCOPE("Build rhs");
    if (_resolved.capacity_scheme == CapacityScheme::AVERAGE_CAPACITY) {
        // (C^n + C)/dt (T - T^n) = f^n + f, f = K T + Q: the diagonal holds
        // (C^n + C)/dt.
        _rhs = Qd + _kt_q_n0 + _capacity_diagonal.cwiseProduct(_t_n0);
        return;
    }
    // 2C/dt (T - T^n) = C (f^n / C^n) + f: the rates of change at both ends,
    // thesis eq. 4.24. A node without capacity at the start of the step
    // keeps f^n, as when C is constant (it is zero in a zero-capacity node).
    _rhs = Qd + (2.0 / _resolved.time_step) * _capacities.cwiseProduct(_t_n0);
    _rhs.array() +=
        (_capacities_n0.array() > 0.0)
            .select(_capacities.array() / _capacities_n0.array(), 1.0) *
        _kt_q_n0.array();
    // C/dt (T - T^n) = f. Also with a threshold of 0: a capacity that is zero
    // at the start of the step may grow in it.
    for (const Index node : _zero_capacity_nodes) {
        _rhs[node] = Qd[node] + (_capacity_diagonal[node] * _t_n0[node]);
    }
}

void CrankNicolson::check_isolated_nodes() const {
    if ((_capacity_diagonal.array() > 0.0).all()) {
        return;
    }
    // The nodes joined by a coupling, each group known by one of its nodes.
    std::vector<Index> parent(to_sizet(nd));
    std::ranges::iota(parent, Index{0});
    const auto group_of = [&parent](Index node) {
        while (parent[to_sizet(node)] != node) {
            const Index next = parent[to_sizet(node)];
            parent[to_sizet(node)] = parent[to_sizet(next)];
            node = parent[to_sizet(node)];
        }
        return node;
    };
    const auto join = [&parent, &group_of](Index row, Index column,
                                           double /*value*/) {
        parent[to_sizet(group_of(row))] = group_of(column);
    };
    for_each_coupling(KLdd, join);
    for_each_coupling(KRdd, join);
    // A capacity or a boundary node holds the whole group.
    std::vector<bool> held(to_sizet(nd), false);
    const auto hold = [&held, &group_of](Index row, Index /*column*/,
                                         double /*value*/) {
        held[to_sizet(group_of(row))] = true;
    };
    for (Index node = 0; node < nd; ++node) {
        if (_capacity_diagonal[node] > 0.0) {
            held[to_sizet(group_of(node))] = true;
        }
    }
    for_each_coupling(KLdb, hold);
    for_each_coupling(KRdb, hold);
    for (Index node = 0; node < nd; ++node) {
        if (!held[to_sizet(group_of(node))]) {
            throw std::runtime_error(std::format(
                "{}: the matrix is singular: node {} has no capacity, and no "
                "conductive or radiative path to a node with capacity or to a "
                "boundary node",
                name(), tmm.nodes().node_label_from_idx(node)));
        }
    }
}

void CrankNicolson::solve_step() {
    PYCANHA_PROFILE_SCOPE("Solver Step");
    if (_report.solves == 0) {
        // From the couplings, because rounding hides most singular matrices
        // from a Cholesky factorization and from Eigen's sparse ones.
        check_isolated_nodes();
    }
    build_rhs();
    if (_resolved.reuse_factors) {
        // Solved for the change from the last inner iteration: the residual
        // of an iteration on old factors then stays in a change that shrinks
        // as the step converges. It starts from zero, closer to this change
        // than the last one is.
        _network->multiply(Td, _a_times_t);
        _rhs -= _a_times_t;
        Td_solver.setZero();
        if (_rhs.isZero(0.0)) {
            // A zero residual is solved by a zero change, and PARDISO's
            // iteration on old factors fails on a zero right-hand side.
            Td_solver = Td;
            return;
        }
    }

    // The network holds -K + 2C/dt, with a positive diagonal.
    const auto start = Clock::now();
    const detail::SolveOutcome outcome = _network->solve(_rhs, Td_solver);
    // A capacity or a coupling may have become zero since the first step.
    // PARDISO replaces a tiny pivot and goes on.
    if (outcome.succeeded
            ? outcome.factorized && _network->perturbed_pivots() > 0
            : _network->zero_pivot()) {
        check_isolated_nodes();
    }
    if (!outcome.succeeded) {
        throw std::runtime_error(std::string(name()) + ": solve failed (" +
                                 _network->error_message() + ")");
    }
    if (_resolved.reuse_factors) {
        Td_solver += Td;
    }
    record_linear_solve(start, outcome.factorized);
}

}  // namespace pycanha::solvers::transient
