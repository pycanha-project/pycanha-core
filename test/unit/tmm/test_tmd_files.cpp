// Tests of the .TMD readers with small files that they write themselves.

// HDF5 C++ API symbols are provided through umbrella headers/macros.
// NOLINTBEGIN(misc-include-cleaner)
#include <H5Cpp.h>
#include <spdlog/common.h>

#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/io/esatan.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/utils/logger.hpp"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::MessageMatches;
using pycanha::DataModelAttribute;
using pycanha::ESATANReader;
using pycanha::Index;
using pycanha::NodeNum;
using pycanha::Origin;
using pycanha::ROOT_SUBMODEL;
using pycanha::SubmodelId;
using pycanha::ThermalData;
using pycanha::ThermalMathematicalModel;

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

using Extent = std::vector<hsize_t>;
using Texts = std::vector<std::string>;

constexpr const char* temperature = "Temperature";
constexpr const char* capacitance = "Capacitance";
constexpr const char* internal_load = "Total_Internal_Heat_Source";
constexpr const char* emissivity = "Infra-Red_Emissivity";
constexpr const char* absorptivity = "Solar_Absorptivity";

// Its number, the row of its model (from 1) and its type.
using Node = std::tuple<int, int, char>;
// The rows of its nodes (from 1) and its value.
using Conductor = std::tuple<int, int, double>;

// What a .TMD file has. By default, one dump of two diffusive nodes and a
// boundary one, 1 - 2 - 99.
struct Tmd {
    Texts models{"MAIN"};
    std::vector<Node> nodes{{1, 1, 'D'}, {2, 1, 'D'}, {99, 1, 'B'}};
    // The types of the nodes in each dump after the first one, "DDB" for these.
    // Without them, they do not change.
    Texts later_types;
    Texts columns{temperature, capacitance, internal_load};
    std::vector<double> times{0.0};
    // By dump, node and column.
    std::vector<double> values{20.0,   5.0, 1.0,   //
                               10.0,   6.0, 2.0,   //
                               -270.0, 0.0, 0.0};  //
    std::vector<Conductor> gl{{1, 2, 0.5}, {2, 3, 1.0}};
    std::vector<Conductor> gr{{1, 3, 0.1}};
    std::vector<Conductor> gf;
    // Whether each one is on (1) or off (-2). Without them, all are on.
    std::vector<double> gl_status;
    std::vector<double> gr_status;
    // The user constants, the rows of their models, and their values by dump.
    Texts constants;
    std::vector<int> constant_models;
    std::vector<double> constant_values;
    double kelvin_offset = 273.15;
    // The dumps and nodes in each compressed piece.
    std::array<hsize_t, 2> chunk{10, 1000};
};

hsize_t product(const Extent& dims) {
    return std::accumulate(dims.begin(), dims.end(), hsize_t{1},
                           std::multiplies<>{});
}

template <typename T>
void write(H5::Group& group, const std::string& name, const H5::DataType& type,
           const Extent& dims, const std::vector<T>& data,
           const Extent& chunk = {}) {
    const H5::DataSpace space(static_cast<int>(dims.size()), dims.data());
    const H5::DSetCreatPropList layout;
    if (!chunk.empty()) {
        layout.setChunk(static_cast<int>(chunk.size()), chunk.data());
        layout.setDeflate(4);
    }
    REQUIRE(product(dims) * type.getSize() == data.size() * sizeof(T));
    group.createDataSet(name, type, space, layout).write(data.data(), type);
}

// Texts of one width, filled with spaces.
std::vector<char> padded(const Texts& texts, std::size_t width) {
    std::vector<char> characters;
    for (const std::string& text : texts) {
        std::string field = text;
        field.resize(width, ' ');
        characters.insert(characters.end(), field.begin(), field.end());
    }
    return characters;
}

H5::StrType text_type(std::size_t width) {
    const H5::StrType type(H5::PredType::C_S1, width);
    type.setStrpad(H5T_STR_SPACEPAD);
    return type;
}

void write_texts(H5::Group& group, const std::string& name, const Texts& texts,
                 const Extent& dims, const Extent& chunk = {}) {
    write(group, name, text_type(32), dims, padded(texts, 32), chunk);
}

void write_conductors(H5::Group& analysis, H5::Group& dumps,
                      const std::string& kind,
                      const std::vector<Conductor>& conductors,
                      const std::vector<double>& status,
                      std::size_t num_dumps) {
    if (conductors.empty()) {
        return;
    }
    std::vector<int> rows;
    std::vector<double> values;
    for (const auto& [node_1, node_2, value] : conductors) {
        rows.insert(rows.end(), {node_1, node_2, 1, 1});
    }
    // They are doubled in each dump, to tell one from the next.
    double factor = 1.0;
    for (std::size_t dump = 0; dump < num_dumps; ++dump) {
        for (std::size_t row = 0; row < conductors.size(); ++row) {
            values.insert(values.end(),
                          {factor * std::get<2>(conductors[row]),
                           status.empty() ? 1.0 : status.at(row)});
        }
        factor *= 2.0;
    }
    write(analysis, "conductors" + kind, H5::PredType::NATIVE_INT,
          {conductors.size(), 4}, rows);
    write(dumps, "conductorData" + kind, H5::PredType::NATIVE_DOUBLE,
          {num_dumps, conductors.size(), 2}, values);
}

// A table with a text and a number in each row.
void write_table(H5::Group& group, const std::string& name,
                 const std::string& text_field, const Texts& texts,
                 const std::string& number_field,
                 const std::vector<int>& numbers) {
    constexpr std::size_t width = 64;
    const H5::CompType type(width + sizeof(int));
    type.insertMember(text_field, 0, text_type(width));
    type.insertMember(number_field, width, H5::PredType::NATIVE_INT);
    std::vector<char> data;
    for (std::size_t row = 0; row < texts.size(); ++row) {
        const auto characters = padded({texts[row]}, width);
        data.insert(data.end(), characters.begin(), characters.end());
        std::array<char, sizeof(int)> bytes{};
        std::memcpy(bytes.data(), &numbers.at(row), sizeof(int));
        data.insert(data.end(), bytes.begin(), bytes.end());
    }
    write(group, name, type, {texts.size()}, data);
}

void write_file(const std::filesystem::path& path, const Tmd& tmd) {
    const H5::H5File file(path.string(), H5F_ACC_TRUNC);
    H5::Group analysis = file.createGroup("AnalysisSet1");
    H5::Group dumps = analysis.createGroup("DataGroup1");
    analysis
        .createAttribute("TAbs", H5::PredType::NATIVE_DOUBLE, H5::DataSpace())
        .write(H5::PredType::NATIVE_DOUBLE, &tmd.kelvin_offset);

    const hsize_t num_dumps = tmd.times.size();
    const hsize_t num_nodes = tmd.nodes.size();
    write_table(analysis, "models", "modelPath", tmd.models, "parentId",
                std::vector<int>(tmd.models.size(), 0));
    std::vector<int> labels;
    std::string first_types;
    for (const auto& [number, model, type] : tmd.nodes) {
        labels.insert(labels.end(), {number, model});
        first_types += type;
    }
    Texts texts;
    for (hsize_t dump = 0; dump < num_dumps; ++dump) {
        const bool later = dump > 0 && !tmd.later_types.empty();
        for (const char type :
             later ? tmd.later_types.at(dump - 1) : first_types) {
            texts.insert(texts.end(), {"a label", std::string(1, type)});
        }
    }
    const hsize_t chunk_dumps = std::min(tmd.chunk[0], num_dumps);
    const hsize_t chunk_nodes = std::min(tmd.chunk[1], num_nodes);
    write(analysis, "thermalNodes", H5::PredType::NATIVE_INT, {num_nodes, 2},
          labels);
    write_texts(analysis, "thermalNodesStringAttributes", {"Label", "Type"},
                {2});
    write_texts(dumps, "thermalNodesStringData", texts,
                {num_dumps, num_nodes, 2}, {chunk_dumps, chunk_nodes, 2});
    write_texts(analysis, "thermalNodesRealAttributes", tmd.columns,
                {tmd.columns.size()});
    write(dumps, "thermalNodesRealData", H5::PredType::NATIVE_DOUBLE,
          {num_dumps, num_nodes, tmd.columns.size()}, tmd.values,
          {chunk_dumps, chunk_nodes, tmd.columns.size()});
    write(dumps, "times", H5::PredType::NATIVE_DOUBLE, {num_dumps}, tmd.times);
    write_conductors(analysis, dumps, "GL", tmd.gl, tmd.gl_status, num_dumps);
    write_conductors(analysis, dumps, "GR", tmd.gr, tmd.gr_status, num_dumps);
    write_conductors(analysis, dumps, "GF", tmd.gf, {}, num_dumps);
    if (!tmd.constants.empty()) {
        write_table(analysis, "userConstantsReal", "name", tmd.constants,
                    "modelId", tmd.constant_models);
        write(dumps, "userConstantsRealData", H5::PredType::NATIVE_DOUBLE,
              {num_dumps, tmd.constants.size()}, tmd.constant_values);
    }
}

// A file that is removed at the end of its test.
class TemporaryFile {
  public:
    explicit TemporaryFile(const std::string& name)
        : _path(std::filesystem::temp_directory_path() /
                ("pycanha_" + name + ".TMD")) {}
    TemporaryFile(const std::string& name, const Tmd& tmd)
        : TemporaryFile(name) {
        write_file(_path, tmd);
    }
    ~TemporaryFile() {
        std::error_code ignored;
        std::filesystem::remove(_path, ignored);
    }
    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;
    TemporaryFile(TemporaryFile&&) = delete;
    TemporaryFile& operator=(TemporaryFile&&) = delete;

    [[nodiscard]] std::string path() const { return _path.string(); }

  private:
    std::filesystem::path _path;
};

// The model of a file.
std::shared_ptr<ThermalMathematicalModel> read(const TemporaryFile& file) {
    auto model = std::make_shared<ThermalMathematicalModel>("file");
    ESATANReader(*model).build_from_tmd(file.path());
    return model;
}

// The records of a call from `level` up.
template <typename Call>
Texts records_of(spdlog::level::level_enum level, const Call& call) {
    static_cast<void>(pycanha::drain_log_records());
    call();
    const auto log = pycanha::drain_log_records();
    Texts texts;
    for (const auto& record : log.records) {
        if (record.level >= level) {
            texts.push_back(record.message);
        }
    }
    return texts;
}

double gl(ThermalMathematicalModel& model, NodeNum node_1, NodeNum node_2) {
    return model.conductive_couplings().get_coupling_value(node_1, node_2);
}

double gr(ThermalMathematicalModel& model, NodeNum node_1, NodeNum node_2) {
    return model.radiative_couplings().get_coupling_value(node_1, node_2);
}

// The main model has nodes 1 and 99, BOX has 1 and 2, and INNER, inside BOX,
// has 1. EMPTY has only an inactive node.
Tmd with_submodels() {
    Tmd tmd;
    tmd.models = {"MAIN", "MAIN:BOX", "MAIN:BOX:INNER", "MAIN:EMPTY"};
    tmd.nodes = {{1, 1, 'D'}, {99, 1, 'B'}, {1, 2, 'D'},
                 {2, 2, 'D'}, {1, 3, 'D'},  {7, 4, 'X'}};
    tmd.columns = {temperature};
    tmd.values = {10.0, -270.0, 20.0, 21.0, 30.0, 40.0};
    // Not in the order of the nodes.
    tmd.gl = {{1, 3, 0.1}, {4, 5, 0.4}, {3, 4, 0.3}, {1, 3, 0.2}, {1, 6, 9.0}};
    tmd.gr = {{5, 2, 0.05}};
    return tmd;
}

// with_submodels() with two dumps more, where its nodes have those types. The
// pieces do not fill the file.
Tmd with_later_types(const Texts& later_types) {
    Tmd tmd = with_submodels();
    tmd.times = {0.0, 60.0, 120.0};
    tmd.later_types = later_types;
    const std::vector<double> first = tmd.values;
    for (std::size_t dump = 0; dump < later_types.size(); ++dump) {
        tmd.values.insert(tmd.values.end(), first.begin(), first.end());
    }
    tmd.chunk = {2, 4};
    return tmd;
}

}  // namespace

TEST_CASE("build_from_tmd reads nodes and conductors", "[tmm][esatan]") {
    const TemporaryFile file("network", Tmd{});
    const auto model = read(file);
    auto& nodes = model->nodes();

    REQUIRE(nodes.get_num_nodes() == 3);
    REQUIRE(nodes.get_type(2) == 'D');
    REQUIRE(nodes.get_type(99) == 'B');
    REQUIRE(nodes.get_T(1) == Catch::Approx(293.15));
    REQUIRE(nodes.get_T(99) == Catch::Approx(3.15));
    REQUIRE(nodes.get_C(2) == 6.0);
    REQUIRE(nodes.get_qi(2) == 2.0);
    REQUIRE(gl(*model, 1, 2) == 0.5);
    REQUIRE(gl(*model, 2, 99) == 1.0);
    REQUIRE(gr(*model, 1, 99) == 0.1);
    REQUIRE(model->conductive_couplings().source(1, 2) ==
            Origin::esatan_tmm_reader);
}

TEST_CASE("build_from_tmd adds parallel conductors into one coupling",
          "[tmm][esatan]") {
    Tmd tmd;
    tmd.gl = {{1, 2, 0.5}, {2, 3, 1.0}, {2, 1, 0.25}, {1, 2, 4.0}};
    tmd.gr = {{1, 3, 0.01}, {3, 1, 0.02}};
    const TemporaryFile file("parallel", tmd);
    std::shared_ptr<ThermalMathematicalModel> model;
    const Texts records =
        records_of(spdlog::level::info, [&] { model = read(file); });

    REQUIRE(gl(*model, 1, 2) == 4.75);
    REQUIRE(gl(*model, 2, 99) == 1.0);
    REQUIRE(gr(*model, 1, 99) == Catch::Approx(0.03));
    // The first one is about the quantities that this file does not have.
    REQUIRE(records.size() == 3U);
    REQUIRE(records.at(1) ==
            "build_from_tmd: 2 pairs of nodes have parallel conductors, added "
            "into one coupling each: GL(1, 2) x3, GR(1, 99) x2");
    REQUIRE(records.at(2) ==
            "build_from_tmd: 3 nodes, 2 GL and 1 GR read from dump 1 of 1 "
            "(time 0 s) of '" +
                file.path() + "'");
}

TEST_CASE("build_from_tmd leaves out the conductors that are off",
          "[tmm][esatan]") {
    Tmd tmd;
    // One of two parallel ones, and the only one between two nodes.
    tmd.gl = {{1, 2, 0.5}, {1, 2, 4.0}, {2, 3, 1.0}};
    tmd.gl_status = {1.0, -2.0, -2.0};
    tmd.gr = {{1, 3, 0.1}, {2, 3, 0.2}};
    tmd.gr_status = {1.0, -2.0};
    const TemporaryFile file("off", tmd);
    const auto model = read(file);
    REQUIRE(gl(*model, 1, 2) == 0.5);
    REQUIRE(model->conductive_couplings().to_arrays().values.size() == 1U);
    REQUIRE(gr(*model, 1, 99) == 0.1);
    REQUIRE(model->radiative_couplings().to_arrays().values.size() == 1U);
}

TEST_CASE("build_from_tmd warns about the conductors that it does not read",
          "[tmm][esatan]") {
    Tmd tmd;
    tmd.columns = {temperature};
    tmd.values = {20.0, 10.0, -270.0};
    tmd.gl = {{1, 2, 0.5}, {2, 3, -1.0}};
    tmd.gf = {{1, 2, 0.3}, {2, 1, 0.3}};
    const TemporaryFile file("one_way", tmd);
    std::shared_ptr<ThermalMathematicalModel> model;
    const Texts records =
        records_of(spdlog::level::info, [&] { model = read(file); });

    REQUIRE(gl(*model, 1, 2) == 0.5);
    REQUIRE(records.size() == 4U);
    REQUIRE_THAT(records.at(0), ContainsSubstring("1 of 2 couplings rejected"));
    REQUIRE(records.at(2) ==
            "build_from_tmd: the one-way conductors (GF) of '" + file.path() +
                "' are ignored, 2 in all");
    // The negative one is not in the count.
    REQUIRE_THAT(records.at(3), ContainsSubstring("3 nodes, 1 GL and 1 GR"));
}

TEST_CASE("build_from_tmd gives -1 to optical properties that are not defined",
          "[tmm][esatan]") {
    constexpr double undefined = std::numeric_limits<double>::quiet_NaN();
    Tmd tmd;
    tmd.columns = {temperature, absorptivity, emissivity};
    tmd.values = {20.0, undefined, undefined, 10.0, 0.0, 0.8, -270.0, 0.3, 0.0};
    const TemporaryFile file("undefined", tmd);
    const auto model = read(file);
    auto& nodes = model->nodes();
    REQUIRE(nodes.get_aph(1) == -1.0);
    REQUIRE(nodes.get_eps(1) == -1.0);
    REQUIRE(nodes.get_aph(2) == 0.0);
    REQUIRE(nodes.get_eps(2) == 0.8);
    REQUIRE(nodes.get_aph(99) == 0.3);
    REQUIRE(nodes.get_eps(99) == 0.0);
}

TEST_CASE("build_from_tmd reads files without conductors of a kind",
          "[tmm][esatan]") {
    Tmd tmd;
    tmd.gl.clear();
    const TemporaryFile without_gl("without_gl", tmd);
    const auto radiative = read(without_gl);
    REQUIRE(gr(*radiative, 1, 99) == 0.1);
    REQUIRE(radiative->conductive_couplings().to_arrays().values.empty());

    tmd.gr.clear();
    const TemporaryFile without_any("without_any", tmd);
    REQUIRE(read(without_any)->nodes().get_num_nodes() == 3);
}

TEST_CASE("build_from_tmd finds the node quantities by name", "[tmm][esatan]") {
    Tmd tmd;
    tmd.columns = {internal_load, temperature};
    tmd.values = {1.0, 20.0, 2.0, 10.0, 0.0, -270.0};
    const TemporaryFile file("names", tmd);
    std::shared_ptr<ThermalMathematicalModel> model;
    const Texts warnings =
        records_of(spdlog::level::warn, [&] { model = read(file); });

    REQUIRE(model->nodes().get_T(1) == Catch::Approx(293.15));
    REQUIRE(model->nodes().get_qi(2) == 2.0);
    REQUIRE(model->nodes().get_C(1) == 0.0);
    REQUIRE(warnings ==
            Texts{"build_from_tmd: '" + file.path() +
                  "' does not have C, QS, QA, QE, QR, ...: zero in the new "
                  "nodes"});
}

TEST_CASE("build_from_tmd leaves inactive nodes out", "[tmm][esatan]") {
    Tmd tmd;
    // The first node 2 is inactive: only its own conductor goes with it.
    tmd.nodes = {{1, 1, 'D'}, {2, 1, 'X'}, {2, 1, 'B'}};
    tmd.gl = {{1, 2, 0.5}, {1, 3, 2.0}};
    const TemporaryFile file("inactive", tmd);
    const auto model = read(file);
    REQUIRE(model->nodes().get_num_nodes() == 2);
    REQUIRE(model->nodes().get_type(2) == 'B');
    REQUIRE(gl(*model, 1, 2) == 2.0);
}

TEST_CASE("build_from_tmd takes the first dump", "[tmm][esatan]") {
    Tmd tmd;
    tmd.columns = {temperature};
    tmd.times = {0.0, 60.0};
    tmd.values = {20.0, 10.0, -270.0, 25.0, 15.0, -265.0};
    tmd.kelvin_offset = 0.0;
    const TemporaryFile file("first_dump", tmd);
    const auto model = read(file);
    REQUIRE(model->nodes().get_T(1) == 20.0);
    REQUIRE(gl(*model, 2, 99) == 1.0);
}

TEST_CASE("build_from_tmd over a model that has some of the nodes",
          "[tmm][esatan]") {
    Tmd tmd;
    tmd.gr.emplace_back(2, 3, 0.05);
    const TemporaryFile file("over", tmd);
    auto model = std::make_shared<ThermalMathematicalModel>("over");
    pycanha::Node node(2);
    node.set_T(400.0);
    node.set_type('B');
    model->add_node(node);
    model->add_node(NodeNum{99});
    model->conductive_couplings().add_coupling(2, 99, 6.0);
    const std::vector<NodeNum> first{2};
    const std::vector<NodeNum> second{99};
    const std::vector<double> value{0.7};
    static_cast<void>(model->add_radiative_couplings(
        first, second, value, pycanha::CouplingMerge::OVERWRITE,
        Origin::radiative));

    const Texts warnings = records_of(spdlog::level::warn, [&] {
        ESATANReader(*model).build_from_tmd(file.path());
    });

    REQUIRE(model->nodes().get_num_nodes() == 3);
    REQUIRE(model->nodes().get_T(1) == Catch::Approx(293.15));
    REQUIRE(model->nodes().get_T(2) == 400.0);
    REQUIRE(model->nodes().get_type(2) == 'B');
    // The coupling of the user stays, and the computed one does not.
    REQUIRE(gl(*model, 2, 99) == 6.0);
    REQUIRE(gr(*model, 2, 99) == 0.05);
    REQUIRE(gl(*model, 1, 2) == 0.5);
    REQUIRE(warnings.size() == 3U);
    REQUIRE_THAT(warnings.at(0), ContainsSubstring("the value the user set"));
    REQUIRE_THAT(warnings.at(1), ContainsSubstring("does not have QS"));
    REQUIRE_THAT(warnings.at(2),
                 ContainsSubstring("2 of 3 nodes of '" + file.path() +
                                   "' are already in the model") &&
                     ContainsSubstring("are read: 2, 99"));
}

TEST_CASE("build_from_tmd twice gives the same model", "[tmm][esatan]") {
    Tmd tmd;
    tmd.gl = {{1, 2, 0.5}, {1, 2, 0.25}, {2, 3, 1.0}};
    const TemporaryFile file("twice", tmd);
    const auto model = read(file);
    ESATANReader(*model).build_from_tmd(file.path());
    REQUIRE(model->nodes().get_num_nodes() == 3);
    REQUIRE(gl(*model, 1, 2) == 0.75);
    REQUIRE(gl(*model, 2, 99) == 1.0);
    REQUIRE(gr(*model, 1, 99) == 0.1);
}

TEST_CASE("build_from_tmd makes the submodels of the file",
          "[tmm][esatan][submodels]") {
    const TemporaryFile file("submodels", with_submodels());
    auto model = std::make_shared<ThermalMathematicalModel>("submodels");
    // One that the model already has keeps its id.
    static_cast<void>(model->add_submodel("other"));
    const SubmodelId inner = model->add_submodel("box__inner");
    ESATANReader(*model).build_from_tmd(file.path());

    auto& nodes = model->nodes();
    const auto box = model->submodel_id("box").value_or(ROOT_SUBMODEL);
    REQUIRE(box != ROOT_SUBMODEL);
    REQUIRE(model->submodel_id("BOX__INNER") == inner);
    REQUIRE_FALSE(model->submodel_id("empty").has_value());
    REQUIRE(nodes.get_num_nodes() == 5);
    REQUIRE(nodes.get_T(1) == Catch::Approx(283.15));
    REQUIRE(nodes.get_T(1, box) == Catch::Approx(293.15));
    REQUIRE(nodes.get_T(1, inner) == Catch::Approx(303.15));

    auto& conductive = model->conductive_couplings();
    REQUIRE(conductive.to_arrays_sm().values.size() == 3U);
    REQUIRE(conductive.get_coupling_value(1, 1, ROOT_SUBMODEL, box) ==
            Catch::Approx(0.3));
    REQUIRE(conductive.get_coupling_value(1, 2, box, box) == 0.3);
    REQUIRE(conductive.get_coupling_value(2, 1, box, inner) == 0.4);
    REQUIRE(model->radiative_couplings().get_coupling_value(
                1, 99, inner, ROOT_SUBMODEL) == 0.05);
}

TEST_CASE("a .TMD file that is not right leaves the model as it was",
          "[tmm][esatan]") {
    Tmd tmd;
    std::string problem;
    SECTION("a node is active twice") {
        tmd.nodes = {{1, 1, 'D'}, {1, 1, 'D'}, {99, 1, 'B'}};
        problem = "node 1 is active more than once";
    }
    SECTION("a node of a submodel is active twice") {
        tmd = with_submodels();
        std::get<0>(tmd.nodes.at(3)) = 1;
        problem = "node box:1 is active more than once";
    }
    SECTION("two submodels would have one name") {
        tmd = with_submodels();
        tmd.models.at(2) = "MAIN:Box";
        problem = "the submodel Box has a name that is not valid";
    }
    SECTION("a submodel would be the main model") {
        tmd = with_submodels();
        tmd.models.at(1) = "MAIN:ROOT";
        problem = "the submodel ROOT has a name that is not valid";
    }
    SECTION("a node is in a model that does not exist") {
        std::get<1>(tmd.nodes.at(1)) = 2;
        problem = "'models' has no row 2";
    }
    SECTION("a conductor, of the last ones read, names an unknown node") {
        tmd.gr.emplace_back(1, 4, 0.1);
        problem = "'conductorsGR' names a node that is not in the file";
    }
    const TemporaryFile file("wrong", tmd);
    ThermalMathematicalModel model("wrong");
    REQUIRE_THROWS_MATCHES(
        ESATANReader(model).build_from_tmd(file.path()), std::runtime_error,
        MessageMatches(ContainsSubstring("'" + file.path() + "': " + problem)));
    REQUIRE(model.nodes().get_num_nodes() == 0);
    REQUIRE(model.submodel_ids().size() == 1U);
    ThermalData data;
    if (!problem.starts_with("'conductors")) {
        REQUIRE_THROWS_AS(
            pycanha::read_tmd_transient(file.path(), data, "wrong"),
            std::runtime_error);
    }
}

TEST_CASE("a .TMD file that lacks something says what", "[tmm][esatan]") {
    const TemporaryFile file("lacks", Tmd{});
    std::string problem;
    {
        const H5::H5File handle(file.path(), H5F_ACC_RDWR);
        const H5::Group analysis = handle.openGroup("AnalysisSet1");
        SECTION("the offset of the temperatures") {
            analysis.removeAttr("TAbs");
            problem = "'TAbs', the offset of the temperatures";
        }
        SECTION("the values of the conductors") {
            analysis.unlink("DataGroup1/conductorDataGL");
            problem = "'conductorDataGL' is missing";
        }
        SECTION("everything") {
            handle.unlink("AnalysisSet1");
            problem = "it is not a .TMD file";
        }
    }
    ThermalMathematicalModel model("lacks");
    REQUIRE_THROWS_MATCHES(ESATANReader(model).build_from_tmd(file.path()),
                           std::runtime_error,
                           MessageMatches(ContainsSubstring(problem)));
    REQUIRE(model.nodes().get_num_nodes() == 0);
}

TEST_CASE("a .TMD file that was not written to its end says so",
          "[tmm][esatan]") {
    const TemporaryFile file("cut", Tmd{});
    std::filesystem::resize_file(file.path(),
                                 std::filesystem::file_size(file.path()) / 2);
    ThermalMathematicalModel model("cut");
    REQUIRE_THROWS_MATCHES(
        ESATANReader(model).build_from_tmd(file.path()), std::runtime_error,
        MessageMatches(ContainsSubstring("it is not complete")));
}

TEST_CASE("the errors of HDF5 are std::runtime_error, and it does not print",
          "[tmm][esatan]") {
    // Counts what HDF5 would print, in place of its own function.
    int printed = 0;
    const H5E_auto2_t count = [](hid_t /*stack*/, void* counter) -> herr_t {
        ++*static_cast<int*>(counter);
        return 0;
    };
    H5E_auto2_t previous = nullptr;
    void* previous_data = nullptr;
    H5Eget_auto2(H5E_DEFAULT, &previous, &previous_data);
    H5Eset_auto2(H5E_DEFAULT, count, &printed);

    const TemporaryFile file("text");
    std::ofstream(file.path()) << "not HDF5";
    ThermalMathematicalModel model("text");
    ThermalData data;
    const auto not_hdf5 =
        MessageMatches(ContainsSubstring("it is not an HDF5 file"));
    REQUIRE_THROWS_MATCHES(ESATANReader(model).build_from_tmd(file.path()),
                           std::runtime_error, not_hdf5);
    REQUIRE_THROWS_MATCHES(
        ESATANReader(model).build_from_tmd(file.path() + ".no"),
        std::runtime_error, not_hdf5);
    REQUIRE_THROWS_MATCHES(
        pycanha::read_tmd_transient(file.path(), data, "text"),
        std::runtime_error, not_hdf5);
    REQUIRE(printed == 0);

    // The function that was there is back.
    H5E_auto2_t current = nullptr;
    void* current_data = nullptr;
    H5Eget_auto2(H5E_DEFAULT, &current, &current_data);
    REQUIRE(current == count);
    REQUIRE(current_data == &printed);
    H5Eset_auto2(H5E_DEFAULT, previous, previous_data);
}

TEST_CASE("read_tmd_transient reads every dump by pieces of any size",
          "[tmm][esatan][thermaldata]") {
    constexpr std::size_t num_dumps = 7;
    constexpr std::size_t num_nodes = 5;
    Tmd tmd;
    tmd.nodes = {
        {10, 1, 'D'}, {11, 1, 'X'}, {12, 1, 'D'}, {13, 1, 'B'}, {14, 1, 'D'}};
    tmd.gl.clear();
    tmd.gr.clear();
    tmd.times.clear();
    tmd.values.clear();
    // Dump d and node n have T = 100 d + n, C = T + 0.25 and QI = T + 0.5.
    for (std::size_t dump = 0; dump < num_dumps; ++dump) {
        tmd.times.push_back(30.0 * static_cast<double>(dump));
        for (std::size_t node = 0; node < num_nodes; ++node) {
            const auto value = static_cast<double>((100 * dump) + node);
            tmd.values.insert(tmd.values.end(),
                              {value, value + 0.25, value + 0.5});
        }
    }
    SECTION("one piece") {}
    SECTION("pieces that do not fill the file") { tmd.chunk = {3, 2}; }
    SECTION("a piece for each value of a node") { tmd.chunk = {1, 1}; }

    const TemporaryFile file("pieces", tmd);
    ThermalData data;
    const std::vector<Index> numbers = pycanha::read_tmd_transient(
        file.path(), data, "run", /*overwrite=*/false,
        {DataModelAttribute::QI, DataModelAttribute::T});
    // The inactive node is not there.
    REQUIRE(numbers == std::vector<Index>{10, 12, 13, 14});

    const auto& run = data.models().get_model("run");
    REQUIRE(run.C().num_timesteps() == 0);
    REQUIRE(run.T().num_timesteps() == 7);
    REQUIRE(run.QI().times()(6) == 180.0);
    const std::array<double, 4> nodes{0.0, 2.0, 3.0, 4.0};
    for (Index dump = 0; dump < 7; ++dump) {
        for (Index column = 0; column < 4; ++column) {
            const double value = (100.0 * static_cast<double>(dump)) +
                                 nodes.at(pycanha::to_sizet(column));
            CAPTURE(dump, column);
            REQUIRE(run.QI().values()(dump, column) == value + 0.5);
            REQUIRE(run.T().values()(dump, column) ==
                    Catch::Approx(value + 273.15));
        }
    }
}

TEST_CASE("read_tmd_transient raises for a node inactive only in some dumps",
          "[tmm][esatan][thermaldata][submodels]") {
    Tmd tmd;
    std::string label;
    SECTION("a node of the main model, in the second dump") {
        tmd = with_later_types({"XBDDDX", "DBDDDX"});
        label = "1";
    }
    SECTION("a node of a submodel, in the last dump") {
        tmd = with_later_types({"DBDDDX", "DBDDXX"});
        label = "box__inner:1";
    }
    SECTION("a node that is inactive in the first dump") {
        tmd = with_later_types({"DBDDDB", "DBDDDB"});
        label = "empty:7";
    }
    const TemporaryFile file("some_dumps", tmd);
    ThermalData data;
    REQUIRE_THROWS_MATCHES(
        pycanha::read_tmd_transient(file.path(), data, "run"),
        std::runtime_error,
        MessageMatches(ContainsSubstring("'" + file.path() + "': node " +
                                         label +
                                         " is inactive only in some dumps")));
    REQUIRE_FALSE(data.models().has_model("run"));
    // The network is the one of the first dump.
    REQUIRE(read(file)->nodes().get_num_nodes() == 5);
}

TEST_CASE("read_tmd_transient reads nodes that become boundary or diffusive",
          "[tmm][esatan][thermaldata]") {
    const TemporaryFile file("new_types",
                             with_later_types({"BDDDDX", "DBDBDX"}));
    ThermalData data;
    REQUIRE(pycanha::read_tmd_transient(file.path(), data, "run") ==
            std::vector<Index>{1, 99, 1, 2, 1});
}

TEST_CASE("read_tmd_transient finds the quantities by name",
          "[tmm][esatan][thermaldata]") {
    Tmd tmd;
    tmd.columns = {internal_load, temperature};
    tmd.values = {1.0, 20.0, 2.0, 10.0, 0.0, -270.0};
    const TemporaryFile file("series_names", tmd);
    ThermalData data;
    const Texts warnings = records_of(spdlog::level::warn, [&] {
        static_cast<void>(pycanha::read_tmd_transient(
            file.path(), data, "run", /*overwrite=*/false,
            {DataModelAttribute::T, DataModelAttribute::C,
             DataModelAttribute::QI}));
    });
    const auto& run = data.models().get_model("run");
    REQUIRE(run.T().values()(0, 0) == Catch::Approx(293.15));
    REQUIRE(run.QI().values()(0, 1) == 2.0);
    REQUIRE(run.C().num_timesteps() == 0);
    REQUIRE(warnings == Texts{"read_tmd_transient: '" + file.path() +
                              "' does not have C: their series are empty"});
}

TEST_CASE("read_tmd_transient labels nodes and constants with their submodel",
          "[tmm][esatan][thermaldata][submodels]") {
    Tmd tmd = with_submodels();
    tmd.constants = {"K", "K", "K"};
    tmd.constant_models = {1, 2, 3};
    tmd.constant_values = {1.0, 2.0, 3.0};
    const TemporaryFile file("labels", tmd);
    const std::vector<Index> numbers{1, 99, 1, 2, 1};
    const Texts constants{"K", "BOX__K", "BOX__INNER__K"};

    SECTION("with the ids of the network") {
        ThermalMathematicalModel model("labels");
        const SubmodelId inner = model.add_submodel("box__inner");
        REQUIRE(pycanha::read_tmd_transient(file.path(), model.thermal_data(),
                                            "run") == numbers);
        // The one that the network did not have is there now.
        const auto box = model.submodel_id("box").value_or(ROOT_SUBMODEL);
        REQUIRE(box != ROOT_SUBMODEL);
        REQUIRE(model.nodes().get_num_nodes() == 0);
        const auto& run = model.thermal_data().models().get_model("run");
        REQUIRE(run.node_submodels() ==
                std::vector<SubmodelId>{ROOT_SUBMODEL, ROOT_SUBMODEL, box, box,
                                        inner});
        REQUIRE(run.submodel_names() == Texts{"root", "box__inner", "box"});
        REQUIRE(run.constants().real_names() == constants);
        REQUIRE(run.constants().real_values()(0, 2) == 3.0);
    }
    SECTION("in the order of the file without a network") {
        ThermalData data;
        REQUIRE(pycanha::read_tmd_transient(file.path(), data, "run") ==
                numbers);
        const auto& run = data.models().get_model("run");
        const auto id = [](std::uint16_t value) {
            return static_cast<SubmodelId>(value);
        };
        REQUIRE(run.node_submodels() ==
                std::vector<SubmodelId>{id(0), id(0), id(1), id(1), id(2)});
        REQUIRE(run.submodel_names() == Texts{"root", "box", "box__inner"});
    }
}

// NOLINTEND(readability-function-cognitive-complexity)
// NOLINTEND(misc-include-cleaner)
