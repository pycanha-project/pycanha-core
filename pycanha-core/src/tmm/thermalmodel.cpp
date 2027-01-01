#include "pycanha-core/tmm/thermalmodel.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../gmm/scene/renumber_sides.hpp"
#include "pycanha-core/conduction/builder.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/callback_registry.hpp"
#include "pycanha-core/solvers/solver_registry.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/utils/logger.hpp"

namespace pycanha {

namespace {

[[nodiscard]] std::shared_ptr<ThermalMathematicalModel> require_tmm(
    std::shared_ptr<ThermalMathematicalModel> tmm) {
    if (tmm == nullptr) {
        throw std::invalid_argument(
            "ThermalModel requires a ThermalMathematicalModel");
    }

    return tmm;
}

[[nodiscard]] std::shared_ptr<gmm::GeometryModel> require_gmm(
    std::shared_ptr<gmm::GeometryModel> gmm) {
    if (gmm == nullptr) {
        throw std::invalid_argument("ThermalModel requires a GeometryModel");
    }

    return gmm;
}

}  // namespace

ThermalModel::ThermalModel(const std::string& model_name)
    : _name(model_name),
      _tmm(std::make_shared<ThermalMathematicalModel>(model_name)),
      _gmm(std::make_shared<gmm::GeometryModel>(model_name)),
      _parameters(_tmm->parameters_ptr()),
      _formulas(_tmm->formulas_ptr()),
      _thermal_data(_tmm->thermal_data_ptr()),
      _solvers(std::make_shared<solvers::SolverRegistry>(_tmm)) {
    join_submodels();
    _tmm->associate_solvers(*_solvers);
    _callbacks = std::make_shared<CallbackRegistry>(*this);
}

ThermalModel::ThermalModel(std::string model_name,
                           std::shared_ptr<ThermalMathematicalModel> tmm,
                           std::shared_ptr<gmm::GeometryModel> gmm)
    : _name(std::move(model_name)),
      _tmm(require_tmm(std::move(tmm))),
      _gmm(require_gmm(std::move(gmm))),
      _parameters(_tmm->parameters_ptr()),
      _formulas(_tmm->formulas_ptr()),
      _thermal_data(_tmm->thermal_data_ptr()),
      _solvers(std::make_shared<solvers::SolverRegistry>(_tmm)) {
    join_submodels();
    _tmm->associate_solvers(*_solvers);
    _callbacks = std::make_shared<CallbackRegistry>(*this);
}

void ThermalModel::join_submodels() {
    // The network takes the geometry's registry, never the other way round:
    // another network of the same geometry may have it already.
    std::shared_ptr<SubmodelRegistry> shared = _gmm->submodels_ptr();
    Nodes& nodes = _tmm->nodes();
    const std::shared_ptr<SubmodelRegistry> own = nodes.submodels_ptr();
    // An id bound of 1 is a registry that never had a submodel.
    if (shared->id_bound() == 1U) {
        *shared = *own;
    } else if (own->id_bound() != 1U && *own != *shared) {
        throw std::invalid_argument(
            "ThermalModel: the network and the geometry have different "
            "submodels; give both the same names in the same order");
    }
    nodes.share_submodels(std::move(shared));
}

SubmodelRegistry& ThermalModel::submodels() noexcept {
    return _gmm->submodels();
}

const SubmodelRegistry& ThermalModel::submodels() const noexcept {
    return std::as_const(*_gmm).submodels();
}

ThermalMathematicalModel& ThermalModel::tmm() noexcept { return *_tmm; }

const ThermalMathematicalModel& ThermalModel::tmm() const noexcept {
    return *_tmm;
}

gmm::GeometryModel& ThermalModel::gmm() noexcept { return *_gmm; }

const gmm::GeometryModel& ThermalModel::gmm() const noexcept { return *_gmm; }

Parameters& ThermalModel::parameters() noexcept { return *_parameters; }

const Parameters& ThermalModel::parameters() const noexcept {
    return *_parameters;
}

Formulas& ThermalModel::formulas() noexcept { return *_formulas; }

const Formulas& ThermalModel::formulas() const noexcept { return *_formulas; }

ThermalData& ThermalModel::thermal_data() noexcept { return *_thermal_data; }

const ThermalData& ThermalModel::thermal_data() const noexcept {
    return *_thermal_data;
}

solvers::SolverRegistry& ThermalModel::solvers() noexcept { return *_solvers; }

const solvers::SolverRegistry& ThermalModel::solvers() const noexcept {
    return *_solvers;
}

CallbackRegistry& ThermalModel::callbacks() noexcept { return *_callbacks; }

const CallbackRegistry& ThermalModel::callbacks() const noexcept {
    return *_callbacks;
}

conduction::TmmBuildReport ThermalModel::build_tmm_from_gmm(
    const conduction::TmmBuildOptions& options) {
    return conduction::build_tmm_from_gmm(*this, options);
}

FlattenMapping ThermalModel::flatten() {
    if (!gmm::detail::has_submodel_sides(*_gmm)) {
        return _tmm->flatten();
    }
    return flatten_with(
        _tmm->default_offsets(gmm::detail::largest_node_number(*_gmm)));
}

FlattenMapping ThermalModel::flatten(std::span<const SubmodelId> submodels,
                                     std::span<const NodeNum> offsets) {
    if (!gmm::detail::has_submodel_sides(*_gmm)) {
        return _tmm->flatten(submodels, offsets);
    }
    return flatten_with(_tmm->given_offsets(submodels, offsets));
}

FlattenMapping ThermalModel::flatten_with(
    std::span<const std::optional<NodeNum>> offsets) {
    auto geometry = gmm::detail::plan_flatten(*_gmm, offsets);

    // Two nodes that would get the same number, one of them maybe only in the
    // geometry. Those of the network alone are checked by its own flatten.
    auto keys = geometry.keys;
    for (const NodeKey key : _tmm->nodes().node_keys()) {
        const auto& offset =
            offsets[std::to_underlying(node_key::submodel(key))];
        // A submodel of the network without an offset is refused below.
        if (offset.has_value() || !node_key::in_submodel(key)) {
            keys.emplace_back(node_key::number(key) + offset.value_or(0), key);
        }
    }
    std::ranges::sort(keys);
    const auto same_number = std::ranges::adjacent_find(
        keys, [](const auto& first, const auto& second) {
            return first.first == second.first && first.second != second.second;
        });
    if (same_number != keys.end()) {
        const SubmodelRegistry& names = submodels();
        throw std::invalid_argument(
            "flatten: nodes " +
            detail::node_key_label(names, same_number->second) + " and " +
            detail::node_key_label(names, std::next(same_number)->second) +
            " would both be node " + std::to_string(same_number->first));
    }

    FlattenMapping mapping = _tmm->flatten_with(offsets);
    std::vector<std::pair<NodeNum, NodeKey>> moved(mapping.numbers.size());
    std::ranges::transform(
        mapping.numbers, mapping.keys, moved.begin(),
        [](NodeNum number, NodeKey key) { return std::pair{number, key}; });
    std::ranges::copy_if(
        geometry.keys, std::back_inserter(moved),
        [](const auto& entry) { return node_key::in_submodel(entry.second); });
    std::ranges::sort(moved);
    const auto repeated = std::ranges::unique(moved);
    moved.erase(repeated.begin(), repeated.end());
    mapping.numbers.resize(moved.size());
    mapping.keys.resize(moved.size());
    std::ranges::transform(moved, mapping.numbers.begin(),
                           [](const auto& entry) { return entry.first; });
    std::ranges::transform(moved, mapping.keys.begin(),
                           [](const auto& entry) { return entry.second; });
    geometry.apply();
    return mapping;
}

void ThermalModel::unflatten(const FlattenMapping& mapping) {
    _tmm->unflatten(mapping);
    auto geometry = gmm::detail::plan_unflatten(*_gmm, mapping);
    geometry.apply();
    if (geometry.sides_left > 0U) {
        SPDLOG_LOGGER_WARN(get_logger(),
                           "unflatten: {} sides of the geometry stay in ROOT: "
                           "their faces do not all go back to one submodel",
                           geometry.sides_left);
    }
}

std::shared_ptr<ThermalModel> ThermalModel::copy(
    const std::optional<std::string>& new_name, bool with_thermal_data) const {
    std::string copy_name = new_name.value_or(_name + "_copy");
    auto copied_tmm = _tmm->copy(copy_name, with_thermal_data);
    auto copied_gmm = _gmm->copy(copy_name);
    return std::make_shared<ThermalModel>(
        std::move(copy_name), std::move(copied_tmm), std::move(copied_gmm));
}

std::pair<std::shared_ptr<ThermalModel>, FlattenMapping>
ThermalModel::flattened(const std::optional<std::string>& new_name,
                        bool with_thermal_data) const {
    auto flat = this->copy(new_name, with_thermal_data);
    auto mapping = flat->flatten();
    return {std::move(flat), std::move(mapping)};
}

std::pair<std::shared_ptr<ThermalModel>, FlattenMapping>
ThermalModel::flattened(std::span<const SubmodelId> submodels,
                        std::span<const NodeNum> offsets,
                        const std::optional<std::string>& new_name,
                        bool with_thermal_data) const {
    auto flat = this->copy(new_name, with_thermal_data);
    auto mapping = flat->flatten(submodels, offsets);
    return {std::move(flat), std::move(mapping)};
}

}  // namespace pycanha
