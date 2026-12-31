#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"

namespace pycanha::solvers::sensitivity {

/// Crank-Nicolson transient that also propagates the derivatives of the
/// diffusive temperatures with respect to the parameters selected in
/// Formulas::parameters_with_derivatives().
/**
 * The derivatives are stored as the JAC attribute of the output model, at the
 * same output times as the temperatures. The sensitivity solve uses the
 * factors of the last step's matrix, so reuse_factors does not apply. The time
 * steps are those of CrankNicolson, and a damped one propagates the
 * derivatives through both of its halves.
 * initialize() throws std::invalid_argument when no derivative parameter is
 * selected, when a selected parameter is read by no formula that reads only
 * parameters, and when a formula that also reads entities reads it: that
 * formula has no derivatives, so its share of the sensitivity would be lost.
 *
 * The derivatives come from the formulas initialize() reads. A formula
 * added, removed or moved after it (see Formulas::structure_version), by a
 * callback during the solve too, would be evaluated without its derivative,
 * so solve() throws ModelChangedError: call initialize() again.
 */
class JacobianPropagation : public transient::CrankNicolson {
  public:
    explicit JacobianPropagation(
        std::shared_ptr<ThermalMathematicalModel> tmm_shptr);
    ~JacobianPropagation() override = default;

    JacobianPropagation(const JacobianPropagation&) = delete;
    JacobianPropagation& operator=(const JacobianPropagation&) = delete;
    JacobianPropagation(JacobianPropagation&&) = delete;
    JacobianPropagation& operator=(JacobianPropagation&&) = delete;

    void initialize() override;
    void solve() override;

    [[nodiscard]] std::string_view name() const noexcept override {
        return "JacobianPropagation";
    }

    /// Parameters the parameter formulas depend on, in first-use order.
    [[nodiscard]] const std::vector<std::string>& parameter_names()
        const noexcept {
        return _parameter_names;
    }

    /// Parameters whose derivatives are propagated (the columns of JAC).
    [[nodiscard]] const std::vector<std::string>& derivative_parameter_names()
        const noexcept {
        return _derivative_parameter_names;
    }

  protected:
    void prepare(bool log_warnings) override;
    [[nodiscard]] SolverMemory memory_now() const override;
    // Its derivatives come from the formulas initialize() read.
    [[nodiscard]] bool fits_model() const noexcept override;
    // Throws ModelChangedError when the formulas changed since initialize();
    // `callback` names the callback that ran last, empty before the first.
    void check_formulas_unchanged(std::string_view callback) const override;

    // Also the terms of the derivatives at the start of a plain step.
    bool begin_step() override;
    // Also the derivatives at the end of the step or of its half.
    [[nodiscard]] bool iterate_until(double end, int& iterations) override;
    void outputs() override;
    void outputs_first_last() override;

  private:
    using DenseJacobian = Eigen::MatrixXd;

    // Throws std::invalid_argument when no derivative parameter is selected.
    void collect_parameter_names();
    // No formula was added, removed or moved since initialize().
    [[nodiscard]] bool formulas_unchanged() const noexcept;
    [[noreturn]] void throw_formulas_changed(std::string_view callback) const;
    void fill_matrices(const Entity& entity, Index parameter_index,
                       double derivative_value);
    void build_mk();
    void build_mq();
    // -dC/dx times the temperature change of the step or of the half.
    void build_mc();
    void solve_jacobian_step();
    void save_jacobian_data();

    std::vector<std::string> _parameter_names;
    std::vector<std::string> _derivative_parameter_names;

    std::vector<SpMatRow> _d_kl_dd_matrices;
    std::vector<SpMatRow> _d_kl_db_matrices;
    std::vector<SpMatRow> _d_kr_dd_matrices;
    std::vector<SpMatRow> _d_kr_db_matrices;

    DenseJacobian _d_capacity_matrix;
    DenseJacobian _d_heat_flux_matrix;
    DenseJacobian _m_k;
    DenseJacobian _m_q;
    DenseJacobian _m_c;
    DenseJacobian _mt;
    DenseJacobian _mb;
    // The step is made of two halves, which do not read the terms of the
    // derivatives at their start.
    bool _damped = false;
};

}  // namespace pycanha::solvers::sensitivity
