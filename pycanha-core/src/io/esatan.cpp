#include "pycanha-core/io/esatan.hpp"

// HDF5 C++ API symbols are provided through umbrella headers/macros.
// NOLINTBEGIN(misc-include-cleaner)
#include <H5Cpp.h>
#include <spdlog/spdlog.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iterator>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/dense_time_series.hpp"
#include "pycanha-core/thermaldata/named_constants.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/utils/logger.hpp"

namespace pycanha {
namespace {

using Extent = std::vector<hsize_t>;

// HDF5 writes its errors on stderr by itself. This turns that off while a file
// is read, since they reach the caller as exceptions.
class QuietHdf5 {
  public:
    QuietHdf5() {
        H5Eget_auto2(H5E_DEFAULT, &_print, &_data);
        H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    }
    ~QuietHdf5() { H5Eset_auto2(H5E_DEFAULT, _print, _data); }
    QuietHdf5(const QuietHdf5&) = delete;
    QuietHdf5& operator=(const QuietHdf5&) = delete;
    QuietHdf5(QuietHdf5&&) = delete;
    QuietHdf5& operator=(QuietHdf5&&) = delete;

  private:
    H5E_auto2_t _print = nullptr;
    void* _data = nullptr;
};

void require(bool condition, const std::string& problem) {
    if (!condition) {
        throw std::runtime_error(problem);
    }
}

// The two groups of a file that have data.
struct Groups {
    // What does not change with time: AnalysisSet1.
    H5::Group analysis;
    // What does, with the dump as the first dimension: DataGroup1.
    H5::Group dumps;
};

// A dataset, with its name for the messages.
struct Dataset {
    std::string name;
    H5::DataSet data;
    Extent dims;
};

Dataset open_dataset(const H5::Group& group, const std::string& name,
                     std::size_t rank) {
    require(group.nameExists(name), "'" + name + "' is missing");
    Dataset dataset{.name = name, .data = group.openDataSet(name), .dims = {}};
    const H5::DataSpace space = dataset.data.getSpace();
    dataset.dims.resize(to_sizet(space.getSimpleExtentNdims()));
    require(dataset.dims.size() == rank,
            "'" + name + "' has an unexpected number of dimensions");
    space.getSimpleExtentDims(dataset.dims.data());
    return dataset;
}

// A dataset of (row, column) with the two columns that the reader uses.
Dataset open_table(const Groups& file, const std::string& name) {
    Dataset table = open_dataset(file.analysis, name, 2);
    require(table.dims[1] >= 2, "'" + name + "' has fewer than two columns");
    return table;
}

// A dataset of (dump, row, column) with the `rows` of its table.
Dataset open_dumps(const Groups& file, const std::string& name,
                   std::size_t rows) {
    Dataset dataset = open_dataset(file.dumps, name, 3);
    require(dataset.dims[0] > 0 && dataset.dims[2] > 0,
            "'" + name + "' is empty");
    require(dataset.dims[1] == rows,
            "'" + name + "' has " + std::to_string(dataset.dims[1]) +
                " rows instead of " + std::to_string(rows));
    return dataset;
}

// Reads the box of `count` entries from `first`, in row-major order. An entry
// of `type` can be several T: texts are read as characters.
template <typename T>
void read_box(const Dataset& dataset, const H5::DataType& type,
              const Extent& first, const Extent& count, std::vector<T>& out) {
    const hsize_t entries = std::accumulate(count.begin(), count.end(),
                                            hsize_t{1}, std::multiplies<>{});
    out.resize(entries * type.getSize() / sizeof(T));
    if (entries == 0) {
        return;
    }
    const H5::DataSpace in_file = dataset.data.getSpace();
    in_file.selectHyperslab(H5S_SELECT_SET, count.data(), first.data());
    const H5::DataSpace in_memory(1, &entries);
    try {
        dataset.data.read(out.data(), type, in_memory, in_file);
    } catch (const H5::Exception&) {
        throw std::runtime_error("'" + dataset.name + "' cannot be read");
    }
}

template <typename T>
std::vector<T> read_box(const Dataset& dataset, const H5::DataType& type,
                        const Extent& first, const Extent& count) {
    std::vector<T> out;
    read_box(dataset, type, first, count, out);
    return out;
}

// Calls `visit` with the first dump and row, and the number of dumps and rows,
// of each piece that the dataset is compressed in, so that none is read twice.
// One that is not divided is read by dumps.
template <typename Visit>
void for_each_piece(const Dataset& dataset, const Visit& visit) {
    const Extent& dims = dataset.dims;
    const H5::DSetCreatPropList layout = dataset.data.getCreatePlist();
    Extent size{1, dims[1], dims[2]};
    if (layout.getLayout() == H5D_CHUNKED) {
        layout.getChunk(static_cast<int>(size.size()), size.data());
    }
    for (hsize_t dump = 0; dump < dims[0]; dump += size[0]) {
        for (hsize_t row = 0; row < dims[1]; row += size[1]) {
            visit(std::array{dump, row},
                  std::array{std::min(size[0], dims[0] - dump),
                             std::min(size[1], dims[1] - row)});
        }
    }
}

// Texts of one width, without the padding.
std::vector<std::string> read_texts(const Dataset& dataset,
                                    const H5::DataType& type,
                                    std::size_t width) {
    const auto characters = read_box<char>(dataset, type, {0}, dataset.dims);
    std::vector<std::string> texts;
    for (std::string_view rest(characters.data(), characters.size());
         !rest.empty(); rest.remove_prefix(width)) {
        std::string_view text = rest.substr(0, width);
        text = text.substr(0, text.find('\0'));
        texts.emplace_back(text.substr(0, text.find_last_not_of(' ') + 1));
    }
    return texts;
}

// One field of the rows of `models` or of a table of constants.
std::vector<std::string> read_text_field(const Dataset& table,
                                         const std::string& field) {
    const H5::CompType row = table.data.getCompType();
    const H5::StrType type =
        row.getMemberStrType(static_cast<unsigned>(row.getMemberIndex(field)));
    const H5::CompType in_memory(type.getSize());
    in_memory.insertMember(field, 0, type);
    return read_texts(table, in_memory, type.getSize());
}

// The names of the columns of a table of nodes, or `usual` when the file does
// not have them.
std::vector<std::string> read_column_names(
    const Groups& file, const std::string& name,
    std::span<const std::string_view> usual) {
    if (!file.analysis.nameExists(name)) {
        return {usual.begin(), usual.end()};
    }
    const Dataset names = open_dataset(file.analysis, name, 1);
    const H5::StrType type = names.data.getStrType();
    return read_texts(names, type, type.getSize());
}

// The column with that name, if it is one of the `width` columns of the data.
std::optional<std::size_t> find_column(const std::vector<std::string>& names,
                                       std::string_view name,
                                       std::size_t width) {
    const auto end =
        std::next(names.begin(), to_idx(std::min(names.size(), width)));
    const auto column = std::find(names.begin(), end, name);
    if (column == end) {
        return std::nullopt;
    }
    return to_sizet(std::distance(names.begin(), column));
}

// The name of each model of the file: BOX__INNER for the path MAIN:BOX:INNER,
// and none for the main model.
std::vector<std::string> read_model_names(const Groups& file) {
    if (!file.analysis.nameExists("models")) {
        return {""};
    }
    std::vector<std::string> names =
        read_text_field(open_dataset(file.analysis, "models", 1), "modelPath");
    for (std::string& name : names) {
        const std::size_t main_end = name.find(':');
        name.erase(0, main_end == std::string::npos ? main_end : main_end + 1);
        for (std::size_t colon = name.find(':'); colon != std::string::npos;
             colon = name.find(':')) {
            name.replace(colon, 1, "__");
        }
    }
    return names;
}

// The position of the 1-based `model` of the file in the list of its models.
std::size_t model_position(int model, const std::vector<std::string>& models) {
    if (model < 1 || to_sizet(model) > models.size()) {
        throw std::runtime_error("'models' has no row " +
                                 std::to_string(model));
    }
    return to_sizet(model) - 1;
}

struct FileNode {
    NodeNum number;
    // Its position in FileNodes::submodels.
    std::size_t submodel;
    // 'D' or 'B'.
    char type;
    // Its row in the file.
    std::size_t row;
};

// The nodes that are active in the first dump.
struct FileNodes {
    std::vector<FileNode> active;
    // The position in `active` of each row of the file, or -1.
    std::vector<Index> active_of_row;
    // The names of the submodels with active nodes.
    std::vector<std::string> submodels{"root"};

    [[nodiscard]] std::string label(const FileNode& node) const {
        const std::string number = std::to_string(node.number);
        return node.submodel == 0 ? number
                                  : submodels[node.submodel] + ":" + number;
    }

    // Adds the submodel that the file calls `file_name` and returns its
    // position.
    std::size_t add_submodel(const std::string& file_name) {
        if (file_name.empty()) {
            return 0;
        }
        const auto name = SubmodelRegistry::normalize(file_name);
        if (!name.has_value() || std::ranges::contains(submodels, *name)) {
            throw std::runtime_error(
                "the submodel " + file_name +
                " has a name that is not valid, or that another one has");
        }
        submodels.push_back(*name);
        return submodels.size() - 1;
    }
};

// The type of the nodes in each dump: 'X' is inactive, 'B' boundary, and the
// others are diffusive.
struct NodeTypes {
    Dataset texts;
    std::size_t column = 0;

    // The types of a box of dumps and rows.
    [[nodiscard]] std::vector<char> read(
        const std::array<hsize_t, 2>& first,
        const std::array<hsize_t, 2>& count) const {
        const H5::StrType text = texts.data.getStrType();
        const auto characters = read_box<char>(
            texts, text, {first[0], first[1], column}, {count[0], count[1], 1});
        std::vector<char> types(count[0] * count[1]);
        for (std::size_t entry = 0; entry < types.size(); ++entry) {
            types[entry] = characters[entry * text.getSize()];
        }
        return types;
    }
};

NodeTypes open_node_types(const Groups& file, std::size_t rows) {
    constexpr std::array<std::string_view, 2> usual{"Type", "Label"};
    Dataset texts = open_dumps(file, "thermalNodesStringData", rows);
    const auto column = find_column(
        read_column_names(file, "thermalNodesStringAttributes", usual), "Type",
        texts.dims[2]);
    if (!column.has_value()) {
        throw std::runtime_error("the types of the nodes are missing");
    }
    return {.texts = std::move(texts), .column = *column};
}

FileNodes read_nodes(const Groups& file) {
    const Dataset table = open_table(file, "thermalNodes");
    const std::size_t rows = table.dims[0];
    // The number of each node and its model.
    const auto labels =
        read_box<int>(table, H5::PredType::NATIVE_INT, {0, 0}, {rows, 2});
    const std::vector<char> types =
        open_node_types(file, rows).read({0, 0}, {1, rows});
    const std::vector<std::string> models = read_model_names(file);
    std::vector<std::optional<std::size_t>> submodel_of(models.size());
    std::unordered_set<NodeKey> keys;

    FileNodes nodes;
    nodes.active_of_row.assign(rows, -1);
    for (std::size_t row = 0; row < rows; ++row) {
        if (types[row] == 'X') {
            continue;
        }
        const std::size_t model = model_position(labels[(2 * row) + 1], models);
        auto& submodel = submodel_of[model];
        if (!submodel.has_value()) {
            submodel = nodes.add_submodel(models[model]);
        }
        const FileNode node{.number = labels[2 * row],
                            .submodel = *submodel,
                            .type = types[row] == 'B' ? 'B' : 'D',
                            .row = row};
        const auto id = static_cast<SubmodelId>(node.submodel);
        if (!keys.insert(node_key::make(node.number, id)).second) {
            throw std::runtime_error("node " + nodes.label(node) +
                                     " is active more than once");
        }
        nodes.active_of_row[row] = to_idx(nodes.active.size());
        nodes.active.push_back(node);
    }
    return nodes;
}

// The symbol of each node quantity and its name in thermalNodesRealAttributes,
// indexed by DataModelAttribute, whose first members they are.
constexpr std::array<std::pair<std::string_view, std::string_view>, 13>
    k_quantities{{{"T", "Temperature"},
                  {"C", "Capacitance"},
                  {"QS", "Total_Solar_Heat_Source"},
                  {"QA", "Total_Albedo_Heat_Source"},
                  {"QE", "Total_Earth_Heat_Source"},
                  {"QI", "Total_Internal_Heat_Source"},
                  {"QR", "Total_Rest_Heat_Source"},
                  {"A", "Area"},
                  {"APH", "Solar_Absorptivity"},
                  {"EPS", "Infra-Red_Emissivity"},
                  {"FX", "X_Coordinate"},
                  {"FY", "Y_Coordinate"},
                  {"FZ", "Z_Coordinate"}}};

constexpr std::size_t quantity_index(DataModelAttribute attribute) {
    return std::size_t{std::to_underlying(attribute)};
}

static_assert(quantity_index(DataModelAttribute::QS) == 2 &&
              quantity_index(DataModelAttribute::APH) == 8 &&
              quantity_index(DataModelAttribute::FZ) == 12);

// The values of the nodes: where they are and what they mean.
struct NodeValues {
    Dataset data;
    std::vector<double> times;
    // Added to the temperatures of the file, it gives kelvin.
    double kelvin_offset = 0.0;
    // The column of each quantity, if the file has it.
    std::array<std::optional<std::size_t>, k_quantities.size()> columns;
};

NodeValues open_node_values(const Groups& file, std::size_t rows) {
    // The columns of a file with every quantity.
    constexpr std::array<std::string_view, 16> usual{
        "Temperature",
        "Capacitance",
        "Total_Albedo_Heat_Source",
        "Total_Earth_Heat_Source",
        "Total_Internal_Heat_Source",
        "Total_Rest_Heat_Source",
        "Total_Solar_Heat_Source",
        "Area",
        "Solar_Absorptivity",
        "Infra-Red_Emissivity",
        "Incident_Albedo_Heat_Source",
        "Incident_Earth_Heat_Source",
        "Incident_Solar_Heat_Source",
        "X_Coordinate",
        "Y_Coordinate",
        "Z_Coordinate"};
    NodeValues values{.data = open_dumps(file, "thermalNodesRealData", rows),
                      .times = {},
                      .kelvin_offset = 0.0,
                      .columns = {}};
    const std::vector<std::string> names =
        read_column_names(file, "thermalNodesRealAttributes", usual);
    for (std::size_t index = 0; index < k_quantities.size(); ++index) {
        values.columns.at(index) = find_column(
            names, k_quantities.at(index).second, values.data.dims[2]);
    }

    const Dataset times = open_dataset(file.dumps, "times", 1);
    require(times.dims[0] == values.data.dims[0],
            "'times' does not have a time for each dump");
    values.times =
        read_box<double>(times, H5::PredType::NATIVE_DOUBLE, {0}, times.dims);
    require(file.analysis.attrExists("TAbs"),
            "'TAbs', the offset of the temperatures to kelvin, is missing");
    file.analysis.openAttribute("TAbs").read(H5::PredType::NATIVE_DOUBLE,
                                             &values.kelvin_offset);
    return values;
}

// The first items of a list, for a message.
std::string join(std::span<const std::string> items) {
    constexpr std::size_t shown = 5;
    std::string text;
    for (const std::string& item : items.first(std::min(items.size(), shown))) {
        text += (text.empty() ? "" : ", ") + item;
    }
    return items.size() > shown ? text + ", ..." : text;
}

// Warns about the quantities of `attributes` that the file does not have.
void warn_absent(const NodeValues& values,
                 std::span<const DataModelAttribute> attributes,
                 std::string_view reader, std::string_view consequence,
                 const std::string& filepath) {
    std::vector<std::string> absent;
    for (const DataModelAttribute attribute : attributes) {
        const std::size_t index = quantity_index(attribute);
        if (!values.columns.at(index).has_value()) {
            absent.emplace_back(k_quantities.at(index).first);
        }
    }
    if (!absent.empty()) {
        SPDLOG_LOGGER_WARN(get_logger(), "{}: '{}' does not have {}: {}",
                           reader, filepath, join(absent), consequence);
    }
}

// What there is between two nodes, given by their positions in
// FileNodes::active, the smaller one first.
struct Conductor {
    std::size_t node_1;
    std::size_t node_2;
    double value;
    // The parallel conductors that it adds up.
    std::size_t count;

    [[nodiscard]] std::pair<std::size_t, std::size_t> nodes() const {
        return {node_1, node_2};
    }
};

// The conductors of one kind, "GL" or "GR", that are on and between active
// nodes in the first dump, with the parallel ones added into one.
std::vector<Conductor> read_conductors(const Groups& file,
                                       const std::string& kind,
                                       const FileNodes& nodes) {
    // A model without conductors of this kind does not have the datasets.
    if (!file.analysis.nameExists("conductors" + kind) &&
        !file.dumps.nameExists("conductorData" + kind)) {
        return {};
    }
    const Dataset table = open_table(file, "conductors" + kind);
    const std::size_t rows = table.dims[0];
    // Rows of thermalNodes, from 1.
    const auto ends =
        read_box<int>(table, H5::PredType::NATIVE_INT, {0, 0}, {rows, 2});
    // The value of each one and its status: 1 is on and -2 is off.
    const Dataset data = open_dumps(file, "conductorData" + kind, rows);
    const std::size_t width = data.dims[2];
    const auto values = read_box<double>(data, H5::PredType::NATIVE_DOUBLE,
                                         {0, 0, 0}, {1, rows, width});

    std::vector<Conductor> conductors;
    conductors.reserve(rows);
    for (std::size_t row = 0; row < rows; ++row) {
        const auto [low, high] =
            std::minmax(ends[2 * row], ends[(2 * row) + 1]);
        if (low < 1 || to_sizet(high) > nodes.active_of_row.size()) {
            throw std::runtime_error("'" + table.name +
                                     "' names a node that is not in the file");
        }
        const Index node_1 = nodes.active_of_row[to_sizet(low) - 1];
        const Index node_2 = nodes.active_of_row[to_sizet(high) - 1];
        const bool is_on = width < 2 || values[(row * width) + 1] > 0.0;
        if (node_1 >= 0 && node_2 >= 0 && is_on) {
            conductors.push_back({.node_1 = to_sizet(node_1),
                                  .node_2 = to_sizet(node_2),
                                  .value = values[row * width],
                                  .count = 1});
        }
    }
    // Most files have them in order. Stable, to add the parallel ones in the
    // order of the file.
    if (!std::ranges::is_sorted(conductors, {}, &Conductor::nodes)) {
        std::ranges::stable_sort(conductors, {}, &Conductor::nodes);
    }
    std::size_t pairs = 0;
    for (const Conductor& conductor : conductors) {
        if (pairs > 0 && conductors[pairs - 1].nodes() == conductor.nodes()) {
            conductors[pairs - 1].value += conductor.value;
            ++conductors[pairs - 1].count;
        } else {
            conductors[pairs++] = conductor;
        }
    }
    conductors.erase(std::next(conductors.begin(), to_idx(pairs)),
                     conductors.end());
    return conductors;
}

// The network of the first dump.
struct FileNetwork {
    FileNodes nodes;
    NodeValues values;
    // The first dump of `values`, with its temperatures in kelvin.
    std::vector<double> first_dump;
    std::vector<Conductor> gl;
    std::vector<Conductor> gr;
    // The one-way conductors, which a model cannot have.
    std::size_t num_gf = 0;
};

FileNetwork read_network(const Groups& file) {
    FileNodes nodes = read_nodes(file);
    const std::size_t rows = nodes.active_of_row.size();
    NodeValues values = open_node_values(file, rows);
    const std::size_t width = values.data.dims[2];
    auto first_dump = read_box<double>(values.data, H5::PredType::NATIVE_DOUBLE,
                                       {0, 0, 0}, {1, rows, width});
    if (const auto column =
            values.columns.at(quantity_index(DataModelAttribute::T));
        column.has_value()) {
        for (std::size_t row = 0; row < rows; ++row) {
            first_dump[(row * width) + *column] += values.kelvin_offset;
        }
    }
    auto gl = read_conductors(file, "GL", nodes);
    auto gr = read_conductors(file, "GR", nodes);
    const std::size_t num_gf =
        file.analysis.nameExists("conductorsGF")
            ? std::size_t{open_table(file, "conductorsGF").dims[0]}
            : 0;
    return {.nodes = std::move(nodes),
            .values = std::move(values),
            .first_dump = std::move(first_dump),
            .gl = std::move(gl),
            .gr = std::move(gr),
            .num_gf = num_gf};
}

// A column of the file and the matrix (dump, active node) where it goes.
using SeriesTarget = std::pair<std::size_t, DenseTimeSeries::MatrixType*>;

// Fills the matrices, sized before, in one pass over the file, since each piece
// has every quantity.
void read_series(const NodeValues& values, const FileNodes& nodes,
                 const std::vector<SeriesTarget>& targets) {
    const hsize_t width = values.data.dims[2];
    std::vector<double> box;
    // Stores one dump of the box, whose values start at `start`.
    const auto store = [&](hsize_t dump, hsize_t first_row, hsize_t rows,
                           std::size_t start) {
        for (hsize_t row = first_row; row < first_row + rows; ++row) {
            const Index node = nodes.active_of_row[row];
            for (const auto& [column, matrix] : targets) {
                if (node >= 0) {
                    (*matrix)(to_idx(std::size_t{dump}), node) =
                        box[start + column];
                }
            }
            start += width;
        }
    };
    for_each_piece(values.data, [&](const auto& first, const auto& count) {
        read_box(values.data, H5::PredType::NATIVE_DOUBLE,
                 {first[0], first[1], 0}, {count[0], count[1], width}, box);
        for (hsize_t step = 0; step < count[0]; ++step) {
            store(first[0] + step, first[1], count[1], step * count[1] * width);
        }
    });
}

// The label of the node of a row, active or not.
std::string read_node_label(const Groups& file, hsize_t row) {
    const auto label =
        read_box<int>(open_table(file, "thermalNodes"),
                      H5::PredType::NATIVE_INT, {row, 0}, {1, 2});
    const std::vector<std::string> models = read_model_names(file);
    const std::string& model = models[model_position(label[1], models)];
    const std::string prefix =
        model.empty()
            ? ""
            : SubmodelRegistry::normalize(model).value_or(model) + ":";
    return prefix + std::to_string(label[0]);
}

// Raises if a node is inactive in some dumps and active in others: its column
// would have values that mean nothing, or it would not have one.
void check_inactive_nodes(const Groups& file, const FileNodes& nodes) {
    const NodeTypes types = open_node_types(file, nodes.active_of_row.size());
    for_each_piece(types.texts, [&](const auto& first, const auto& count) {
        const std::vector<char> piece = types.read(first, count);
        for (std::size_t entry = 0; entry < piece.size(); ++entry) {
            const hsize_t row = first[1] + (entry % count[1]);
            if ((piece[entry] == 'X') != (nodes.active_of_row[row] < 0)) {
                throw std::runtime_error("node " + read_node_label(file, row) +
                                         " is inactive only in some dumps");
            }
        }
    });
}

// Gives `store` the names of the user constants of one type and the dataset of
// their values (dump, constant), if the file has them.
template <typename Store>
void read_constants(const Groups& file, const std::string& type,
                    std::size_t dumps, const Store& store) {
    const std::string name = "userConstants" + type;
    if (!file.analysis.nameExists(name) ||
        !file.dumps.nameExists(name + "Data")) {
        return;
    }
    const Dataset table = open_dataset(file.analysis, name, 1);
    std::vector<std::string> names = read_text_field(table, "name");
    const H5::CompType model_field(sizeof(int));
    model_field.insertMember("modelId", 0, H5::PredType::NATIVE_INT);
    const auto model_of = read_box<int>(table, model_field, {0}, table.dims);
    const std::vector<std::string> models = read_model_names(file);
    for (std::size_t index = 0; index < names.size(); ++index) {
        const auto& model = models[model_position(model_of[index], models)];
        if (!model.empty()) {
            names[index].insert(0, model + "__");
        }
    }
    const Dataset values = open_dataset(file.dumps, name + "Data", 2);
    require(values.dims[0] == dumps && values.dims[1] == names.size(),
            "'" + values.name +
                "' does not have a value of each constant for each dump");
    store(std::move(names), values);
}

template <typename Matrix>
Matrix read_matrix(const Dataset& values, const H5::DataType& type) {
    const auto entries =
        read_box<typename Matrix::Scalar>(values, type, {0, 0}, values.dims);
    return Eigen::Map<const Matrix>(entries.data(),
                                    to_idx(std::size_t{values.dims[0]}),
                                    to_idx(std::size_t{values.dims[1]}));
}

// The active nodes and the results of every dump, whose columns have no labels
// yet.
struct FileResults {
    FileNodes nodes;
    NodeValues values;
    DataModel data;
};

FileResults read_results(const Groups& file,
                         const std::vector<DataModelAttribute>& attributes) {
    FileNodes nodes = read_nodes(file);
    check_inactive_nodes(file, nodes);
    NodeValues values = open_node_values(file, nodes.active_of_row.size());
    const Eigen::Map<const Eigen::VectorXd> times(values.times.data(),
                                                  to_idx(values.times.size()));
    DataModel data;
    std::vector<SeriesTarget> targets;
    for (const DataModelAttribute attribute : attributes) {
        const auto column = values.columns.at(quantity_index(attribute));
        if (column.has_value()) {
            DenseTimeSeries& series = data.get_dense_attribute(attribute);
            series.resize(times.size(), to_idx(nodes.active.size()));
            series.times() = times;
            targets.emplace_back(*column, &series.values());
        }
    }
    if (!targets.empty()) {
        read_series(values, nodes, targets);
        data.T().values().array() += values.kelvin_offset;
    }

    NamedConstants& constants = data.constants();
    constants.times() = times;
    const std::size_t dumps = values.times.size();
    read_constants(file, "Real", dumps, [&](auto names, const Dataset& table) {
        constants.real_names() = std::move(names);
        constants.real_values() = read_matrix<NamedConstants::RealMatrix>(
            table, H5::PredType::NATIVE_DOUBLE);
    });
    read_constants(
        file, "Integer", dumps, [&](auto names, const Dataset& table) {
            constants.int_names() = std::move(names);
            constants.int_values() = read_matrix<NamedConstants::IntMatrix>(
                table, H5::PredType::NATIVE_INT64);
        });
    read_constants(file, "String", dumps,
                   [&](auto names, const Dataset& table) {
                       const H5::StrType type = table.data.getStrType();
                       constants.char_names() = std::move(names);
                       constants.set_char_storage(
                           type.getSize(),
                           read_box<char>(table, type, {0, 0}, table.dims));
                   });
    return {.nodes = std::move(nodes),
            .values = std::move(values),
            .data = std::move(data)};
}

// Opens the file for `read`. Whatever is wrong with it is a std::runtime_error
// with its name.
template <typename Read>
auto read_file(const std::string& filepath, const Read& read) {
    const auto failure = [&filepath](const std::string& problem) {
        return std::runtime_error("Cannot read '" + filepath + "': " + problem);
    };
    const QuietHdf5 quiet;
    try {
        const H5::H5File file(filepath, H5F_ACC_RDONLY);
        require(file.nameExists("AnalysisSet1") &&
                    file.nameExists("AnalysisSet1/DataGroup1"),
                "it is not a .TMD file");
        return read(Groups{.analysis = file.openGroup("AnalysisSet1"),
                           .dumps = file.openGroup("AnalysisSet1/DataGroup1")});
    } catch (const H5::FileIException&) {
        // A file without its end still has the mark of HDF5 at the start.
        throw failure(H5Fis_accessible(filepath.c_str(), H5P_DEFAULT) > 0
                          ? "it is not complete, or another program is using it"
                          : "it does not exist or it is not an HDF5 file");
    } catch (const H5::Exception& error) {
        throw failure(error.getDetailMsg());
    } catch (const std::runtime_error& error) {
        throw failure(error.what());
    }
}

// The ids of the submodels of a file in a network, which gets those it lacks.
std::vector<SubmodelId> network_submodels(const std::vector<std::string>& names,
                                          Nodes& nodes) {
    std::vector<SubmodelId> ids;
    ids.reserve(names.size());
    for (const std::string& name : names) {
        const std::optional<SubmodelId> known = nodes.submodel_id(name);
        ids.push_back(known.has_value() ? *known : nodes.add_submodel(name));
    }
    return ids;
}

// The value of a quantity in a model. A file has NaN for the emissivity and the
// absorptivity that are not defined, as those of a node with two coatings: -1,
// since zero is a value they can have.
double model_value(std::size_t quantity, double value) {
    const bool is_optical =
        quantity == quantity_index(DataModelAttribute::EPS) ||
        quantity == quantity_index(DataModelAttribute::APH);
    return is_optical && std::isnan(value) ? -1.0 : value;
}

// Adds the nodes of `type` that the model does not have. Returns the others.
std::vector<std::string> add_new_nodes(ThermalMathematicalModel& model,
                                       const FileNetwork& file,
                                       const std::vector<SubmodelId>& ids,
                                       char type) {
    std::vector<std::string> known;
    std::vector<NodeNum> numbers;
    std::vector<SubmodelId> submodels;
    std::array<std::vector<double>, k_quantities.size()> values;
    const std::size_t width = file.values.data.dims[2];
    for (const FileNode& node : file.nodes.active) {
        if (node.type != type) {
            continue;
        }
        const SubmodelId submodel = ids[node.submodel];
        if (model.nodes().is_node(node.number, submodel)) {
            known.push_back(file.nodes.label(node));
            continue;
        }
        numbers.push_back(node.number);
        submodels.push_back(submodel);
        for (std::size_t index = 0; index < values.size(); ++index) {
            const auto column = file.values.columns.at(index);
            if (column.has_value()) {
                values.at(index).push_back(model_value(
                    index, file.first_dump[(node.row * width) + *column]));
            }
        }
    }
    if (numbers.empty()) {
        return known;
    }
    using enum DataModelAttribute;
    const auto of = [&values](DataModelAttribute attribute) {
        return std::span<const double>(values.at(quantity_index(attribute)));
    };
    static_cast<void>(
        model.add_nodes(NodeBatch{.type = type,
                                  .numbers = numbers,
                                  .temperature = of(T),
                                  .capacity = of(C),
                                  .qs = of(QS),
                                  .qa = of(QA),
                                  .qe = of(QE),
                                  .qi = of(QI),
                                  .qr = of(QR),
                                  .a = of(A),
                                  .fx = of(FX),
                                  .fy = of(FY),
                                  .fz = of(FZ),
                                  .eps = of(EPS),
                                  .aph = of(APH),
                                  .source = Origin::esatan_tmm_reader},
                        submodels));
    return known;
}

// Writes the conductors into the conductive or the radiative couplings, over
// the ones of the same nodes. Returns how many of them are valid couplings.
template <typename Couplings>
std::size_t add_conductors(Couplings& couplings,
                           const std::vector<Conductor>& conductors,
                           const FileNodes& nodes,
                           const std::vector<SubmodelId>& ids) {
    std::array<std::vector<NodeNum>, 2> numbers;
    std::array<std::vector<SubmodelId>, 2> submodels;
    std::vector<double> values;
    for (const Conductor& conductor : conductors) {
        const FileNode& node_1 = nodes.active[conductor.node_1];
        const FileNode& node_2 = nodes.active[conductor.node_2];
        numbers[0].push_back(node_1.number);
        numbers[1].push_back(node_2.number);
        submodels[0].push_back(ids[node_1.submodel]);
        submodels[1].push_back(ids[node_2.submodel]);
        values.push_back(conductor.value);
    }
    if (values.empty()) {
        return 0;
    }
    return couplings
        .add_couplings(numbers[0], numbers[1], values, CouplingMerge::OVERWRITE,
                       submodels[0], submodels[1], Origin::esatan_tmm_reader)
        .accepted;
}

void log_parallel(const FileNetwork& file) {
    std::vector<std::string> parallel;
    for (const auto& [kind, conductors] :
         {std::pair{"GL", &file.gl}, std::pair{"GR", &file.gr}}) {
        for (const Conductor& conductor : *conductors) {
            if (conductor.count > 1) {
                parallel.push_back(
                    std::string(kind) + "(" +
                    file.nodes.label(file.nodes.active[conductor.node_1]) +
                    ", " +
                    file.nodes.label(file.nodes.active[conductor.node_2]) +
                    ") x" + std::to_string(conductor.count));
            }
        }
    }
    if (!parallel.empty()) {
        SPDLOG_LOGGER_INFO(get_logger(),
                           "build_from_tmd: {} pairs of nodes have parallel "
                           "conductors, added into one coupling each: {}",
                           parallel.size(), join(parallel));
    }
}

void check_request(const ThermalData& thermal_data,
                   const std::string& model_name, bool overwrite,
                   const std::vector<DataModelAttribute>& attributes) {
    std::unordered_set<DataModelAttribute> requested;
    for (const DataModelAttribute attribute : attributes) {
        if (quantity_index(attribute) >= k_quantities.size()) {
            throw std::invalid_argument("Unsupported TMD node attribute.");
        }
        if (!requested.insert(attribute).second) {
            throw std::invalid_argument(
                "Duplicate TMD node attribute requested.");
        }
    }
    if (!overwrite && thermal_data.models().has_model(model_name)) {
        throw std::runtime_error("Data model '" + model_name +
                                 "' already exists.");
    }
}

// Labels the columns of the results with the submodel ids of `network`, or in
// the order of the file without one.
void label_columns(FileResults& file, ThermalNetwork* network) {
    const std::vector<std::string>& names = file.nodes.submodels;
    std::vector<SubmodelId> ids;
    if (network != nullptr) {
        ids = network_submodels(names, network->nodes());
    } else {
        for (std::size_t id = 0; id < names.size(); ++id) {
            ids.push_back(static_cast<SubmodelId>(id));
        }
    }
    std::vector<std::string> names_by_id;
    for (std::size_t position = 0; position < ids.size(); ++position) {
        const std::size_t id{std::to_underlying(ids[position])};
        names_by_id.resize(std::max(names_by_id.size(), id + 1));
        names_by_id[id] = names[position];
    }
    std::vector<Index> numbers;
    std::vector<SubmodelId> submodels;
    for (const FileNode& node : file.nodes.active) {
        numbers.push_back(node.number);
        submodels.push_back(ids[node.submodel]);
    }
    file.data.set_node_numbers(std::move(numbers), std::move(submodels),
                               std::move(names_by_id));
}

}  // namespace

std::vector<Index> read_tmd_transient(
    const std::string& filepath, ThermalData& thermal_data,
    const std::string& model_name, bool overwrite,
    const std::vector<DataModelAttribute>& attributes) {
    check_request(thermal_data, model_name, overwrite, attributes);
    FileResults file = read_file(filepath, [&attributes](const Groups& groups) {
        return read_results(groups, attributes);
    });
    label_columns(file, thermal_data.network_ptr().get());
    warn_absent(file.values, attributes, "read_tmd_transient",
                "their series are empty", filepath);
    const DataModel& data =
        thermal_data.models().add_model(model_name, std::move(file.data));
    SPDLOG_LOGGER_INFO(get_logger(),
                       "read_tmd_transient: {} dumps of {} nodes read from "
                       "'{}'",
                       file.values.times.size(), data.node_numbers().size(),
                       filepath);
    return data.node_numbers();
}

ESATANReader::ESATANReader(ThermalMathematicalModel& model) : _model(model) {}

void ESATANReader::build_from_tmd(const std::string& filepath) {
    // Everything is read and checked before the model changes, so that a file
    // that cannot be read does not leave a part of its network there.
    const FileNetwork file = read_file(filepath, read_network);
    const std::vector<SubmodelId> ids =
        network_submodels(file.nodes.submodels, _model.nodes());

    std::vector<std::string> known = add_new_nodes(_model, file, ids, 'D');
    std::ranges::move(add_new_nodes(_model, file, ids, 'B'),
                      std::back_inserter(known));
    const std::size_t num_gl =
        add_conductors(_model.conductive_couplings(), file.gl, file.nodes, ids);
    const std::size_t num_gr =
        add_conductors(_model.radiative_couplings(), file.gr, file.nodes, ids);

    using enum DataModelAttribute;
    constexpr std::array all{T, C, QS, QA, QE, QI, QR, A, APH, EPS, FX, FY, FZ};
    warn_absent(file.values, all, "build_from_tmd", "zero in the new nodes",
                filepath);
    if (!known.empty()) {
        SPDLOG_LOGGER_WARN(
            get_logger(),
            "build_from_tmd: {} of {} nodes of '{}' are already in the model "
            "and keep their type, temperature, capacity and loads; only their "
            "conductors are read: {}",
            known.size(), file.nodes.active.size(), filepath, join(known));
    }
    if (file.num_gf > 0) {
        SPDLOG_LOGGER_WARN(get_logger(),
                           "build_from_tmd: the one-way conductors (GF) of "
                           "'{}' are ignored, {} in all",
                           filepath, file.num_gf);
    }
    log_parallel(file);
    SPDLOG_LOGGER_INFO(
        get_logger(),
        "build_from_tmd: {} nodes, {} GL and {} GR read from dump 1 of {} "
        "(time {} s) of '{}'",
        file.nodes.active.size(), num_gl, num_gr, file.values.times.size(),
        file.values.times.front(), filepath);
}

}  // namespace pycanha
// NOLINTEND(misc-include-cleaner)
