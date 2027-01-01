#include "pycanha-core/tmm/submodels.hpp"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"

namespace pycanha {

namespace {

constexpr std::string_view root_name = "root";

[[nodiscard]] std::size_t slot(SubmodelId id) noexcept {
    return std::size_t{std::to_underlying(id)};
}

}  // namespace

std::pair<std::vector<NodeNum>, std::vector<SubmodelId>> node_key::split(
    std::span<const NodeKey> keys) {
    std::pair<std::vector<NodeNum>, std::vector<SubmodelId>> result;
    auto& [numbers, submodels] = result;
    numbers.reserve(keys.size());
    submodels.reserve(keys.size());
    for (const NodeKey key : keys) {
        numbers.push_back(number(key));
        submodels.push_back(submodel(key));
    }
    return result;
}

std::vector<NodeKey> node_key::join(std::span<const NodeNum> numbers,
                                    std::span<const SubmodelId> submodels) {
    if (numbers.size() != submodels.size()) {
        throw std::invalid_argument(
            std::to_string(submodels.size()) + " submodels for " +
            std::to_string(numbers.size()) + " node numbers");
    }
    std::vector<NodeKey> keys;
    keys.reserve(numbers.size());
    for (std::size_t entry = 0; entry < numbers.size(); ++entry) {
        const NodeNum node = numbers[entry];
        const auto id = std::to_underlying(submodels[entry]);
        if (!is_valid_node_num(node) || id > MAX_SUBMODEL_ID) {
            throw std::invalid_argument(
                "No node can have the number " + std::to_string(node) +
                " and the submodel id " + std::to_string(id));
        }
        keys.push_back(node == -1 ? NodeKey{-1} : make(node, submodels[entry]));
    }
    return keys;
}

std::string detail::node_key_label(const SubmodelRegistry& submodels,
                                   NodeKey key) {
    if (!node_key::in_submodel(key)) {
        return std::to_string(key);
    }
    const SubmodelId submodel = node_key::submodel(key);
    return (submodels.contains(submodel)
                ? submodels.name(submodel)
                : "#" + std::to_string(std::to_underlying(submodel))) +
           ":" + std::to_string(node_key::number(key));
}

SubmodelRegistry::SubmodelRegistry()
    : _names{std::string(root_name)},
      _ids_by_name{{std::string(root_name), ROOT_SUBMODEL}} {}

std::optional<std::string> SubmodelRegistry::normalize(std::string_view name) {
    if (name.empty() ||
        std::isalpha(static_cast<unsigned char>(name.front())) == 0) {
        return std::nullopt;
    }
    std::string lower;
    lower.reserve(name.size());
    for (const char ch : name) {
        const auto byte = static_cast<unsigned char>(ch);
        if (std::isalnum(byte) == 0 && ch != '_') {
            return std::nullopt;
        }
        lower.push_back(static_cast<char>(std::tolower(byte)));
    }
    return lower;
}

SubmodelId SubmodelRegistry::add(std::string_view name) {
    const auto lower = normalize(name);
    if (!lower.has_value()) {
        throw std::invalid_argument(
            "Invalid submodel name '" + std::string(name) +
            "': it must start with a letter and contain only letters, "
            "digits and '_'");
    }
    if (find(*lower).has_value()) {
        throw std::invalid_argument("Submodel '" + *lower + "' already exists");
    }
    if (_names.size() > MAX_SUBMODEL_ID) {
        throw std::length_error("Every submodel id (1.." +
                                std::to_string(MAX_SUBMODEL_ID) +
                                ") has been used");
    }
    const auto id =
        static_cast<SubmodelId>(static_cast<std::uint16_t>(_names.size()));
    _names.push_back(*lower);
    _ids_by_name.emplace(*lower, id);
    return id;
}

void SubmodelRegistry::rename(SubmodelId id, std::string_view name) {
    if (id == ROOT_SUBMODEL) {
        throw std::invalid_argument("The root submodel cannot be renamed");
    }
    if (!contains(id)) {
        throw std::invalid_argument("Unknown submodel id " +
                                    std::to_string(std::to_underlying(id)));
    }
    const auto lower = normalize(name);
    if (!lower.has_value()) {
        throw std::invalid_argument(
            "Invalid submodel name '" + std::string(name) +
            "': it must start with a letter and contain only letters, "
            "digits and '_'");
    }
    const auto existing = find(*lower);
    if (existing.has_value() && *existing != id) {
        throw std::invalid_argument("Submodel '" + *lower + "' already exists");
    }
    _ids_by_name.erase(_names[slot(id)]);
    _ids_by_name.emplace(*lower, id);
    _names[slot(id)] = *lower;
}

void SubmodelRegistry::remove(SubmodelId id) {
    if (id == ROOT_SUBMODEL) {
        throw std::invalid_argument("The root submodel cannot be removed");
    }
    if (!contains(id)) {
        throw std::invalid_argument("Unknown submodel id " +
                                    std::to_string(std::to_underlying(id)));
    }
    _ids_by_name.erase(_names[slot(id)]);
    _names[slot(id)].clear();
}

std::optional<SubmodelId> SubmodelRegistry::find(std::string_view name) const {
    const auto lower = normalize(name);
    if (!lower.has_value()) {
        return std::nullopt;
    }
    const auto it = _ids_by_name.find(*lower);
    if (it == _ids_by_name.end()) {
        return std::nullopt;
    }
    return it->second;
}

bool SubmodelRegistry::contains(SubmodelId id) const noexcept {
    return slot(id) < _names.size() && !_names[slot(id)].empty();
}

const std::string& SubmodelRegistry::name(SubmodelId id) const {
    if (!contains(id)) {
        throw std::invalid_argument("Unknown submodel id " +
                                    std::to_string(std::to_underlying(id)));
    }
    return _names[slot(id)];
}

std::vector<SubmodelId> SubmodelRegistry::ids() const {
    std::vector<SubmodelId> result;
    result.reserve(_ids_by_name.size());
    for (std::size_t id = 0; id < _names.size(); ++id) {
        if (!_names[id].empty()) {
            result.push_back(
                static_cast<SubmodelId>(static_cast<std::uint16_t>(id)));
        }
    }
    return result;
}

}  // namespace pycanha
