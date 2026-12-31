#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/tmm/submodels.hpp"

namespace pycanha::solvers {
class SolverRegistry;
}  // namespace pycanha::solvers

namespace pycanha {

class Formulas;
class Parameters;
class CallbackRegistry;
class ThermalData;
class ThermalMathematicalModel;

class ThermalModel {
  public:
    explicit ThermalModel(const std::string& model_name);
    /// Joins a network and a geometry. From then on they have one submodel
    /// registry: that of the one that has submodels, or either when both have
    /// the same names with the same ids. Throws std::invalid_argument when
    /// both have submodels and they differ, or for a null pointer.
    ThermalModel(std::string model_name,
                 std::shared_ptr<ThermalMathematicalModel> tmm,
                 std::shared_ptr<gmm::GeometryModel> gmm);
    ~ThermalModel() = default;

    ThermalModel(const ThermalModel&) = delete;
    ThermalModel& operator=(const ThermalModel&) = delete;
    ThermalModel(ThermalModel&&) noexcept = delete;
    ThermalModel& operator=(ThermalModel&&) noexcept = delete;

    [[nodiscard]] const std::string& name() const noexcept { return _name; }

    [[nodiscard]] ThermalMathematicalModel& tmm() noexcept;
    [[nodiscard]] const ThermalMathematicalModel& tmm() const noexcept;

    [[nodiscard]] gmm::GeometryModel& gmm() noexcept;
    [[nodiscard]] const gmm::GeometryModel& gmm() const noexcept;

    /// Names and ids of the submodels, for the network, the geometry and the
    /// formulas. To remove one, use tmm().remove_submodel, which removes its
    /// nodes too.
    [[nodiscard]] SubmodelRegistry& submodels() noexcept;
    [[nodiscard]] const SubmodelRegistry& submodels() const noexcept;

    [[nodiscard]] Parameters& parameters() noexcept;
    [[nodiscard]] const Parameters& parameters() const noexcept;

    [[nodiscard]] Formulas& formulas() noexcept;
    [[nodiscard]] const Formulas& formulas() const noexcept;

    [[nodiscard]] ThermalData& thermal_data() noexcept;
    [[nodiscard]] const ThermalData& thermal_data() const noexcept;

    [[nodiscard]] solvers::SolverRegistry& solvers() noexcept;
    [[nodiscard]] const solvers::SolverRegistry& solvers() const noexcept;

    [[nodiscard]] CallbackRegistry& callbacks() noexcept;
    [[nodiscard]] const CallbackRegistry& callbacks() const noexcept;

    /// Populates the tmm from the gmm: one node per active face that
    /// carries a node number — active meaning it takes part in conduction,
    /// radiation or both — plus the in-plane and through-thickness conductors
    /// the conductively active ones imply. A tmm that is not empty is
    /// rebuilt, as options.existing says; see
    /// pycanha::conduction::build_tmm_from_gmm.
    [[nodiscard]] conduction::TmmBuildReport build_tmm_from_gmm(
        const conduction::TmmBuildOptions& options = {});

    /// Moves every submodel node to ROOT and back, in the network and in the
    /// geometry, see ThermalMathematicalModel::flatten and unflatten. The
    /// mapping has the nodes of the faces too, in the network or not. A side
    /// of the geometry goes back to its submodel when all its faces do; one
    /// changed so that they do not stays in ROOT, with a warning.
    FlattenMapping flatten();
    FlattenMapping flatten(std::span<const SubmodelId> submodels,
                           std::span<const NodeNum> offsets);
    void unflatten(const FlattenMapping& mapping);

    /// An independent copy of the model and its geometry, see
    /// ThermalMathematicalModel::copy. The copy has no solvers and no
    /// callbacks.
    [[nodiscard]] std::shared_ptr<ThermalModel> copy(
        const std::optional<std::string>& new_name = std::nullopt,
        bool with_thermal_data = false) const;

    /// A flattened copy of the model and its geometry, see flatten and
    /// ThermalMathematicalModel::flattened.
    [[nodiscard]] std::pair<std::shared_ptr<ThermalModel>, FlattenMapping>
    flattened(const std::optional<std::string>& new_name = std::nullopt,
              bool with_thermal_data = false) const;
    [[nodiscard]] std::pair<std::shared_ptr<ThermalModel>, FlattenMapping>
    flattened(std::span<const SubmodelId> submodels,
              std::span<const NodeNum> offsets,
              const std::optional<std::string>& new_name = std::nullopt,
              bool with_thermal_data = false) const;

  private:
    /// Gives the network and the geometry one submodel registry.
    void join_submodels();
    /// Flattens the network and the geometry with offsets[id], or throws
    /// std::invalid_argument and changes neither.
    FlattenMapping flatten_with(
        std::span<const std::optional<NodeNum>> offsets);

    std::string _name;
    std::shared_ptr<ThermalMathematicalModel> _tmm;
    std::shared_ptr<gmm::GeometryModel> _gmm;
    std::shared_ptr<Parameters> _parameters;
    std::shared_ptr<Formulas> _formulas;
    std::shared_ptr<ThermalData> _thermal_data;
    std::shared_ptr<solvers::SolverRegistry> _solvers;
    std::shared_ptr<CallbackRegistry> _callbacks;
};

}  // namespace pycanha
