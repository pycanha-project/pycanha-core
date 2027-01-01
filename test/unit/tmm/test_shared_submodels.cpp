#include <catch2/catch_test_macros.hpp>
#include <memory>
#include <stdexcept>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

using pycanha::NodeNum;
using pycanha::SubmodelId;
using pycanha::ThermalMathematicalModel;
using pycanha::ThermalModel;
using pycanha::gmm::GeometryModel;

TEST_CASE("shared submodels: one registry for the network and the geometry",
          "[submodels][thermalmodel]") {
    ThermalModel model("model");
    const SubmodelId ctr = model.submodels().add("ctr");
    const SubmodelId plm = model.tmm().add_submodel("plm");
    REQUIRE(model.gmm().submodels().find("plm") == plm);

    // Nodes can go into a submodel that the network did not add itself.
    const std::vector<NodeNum> numbers{1, 2};
    REQUIRE(
        model.tmm()
            .add_nodes(pycanha::NodeBatch{.type = 'D', .numbers = numbers}, ctr)
            .accepted == 2U);
    REQUIRE(model.tmm().nodes().get_idx_from_node_num(2, ctr) == 1);

    model.submodels().rename(ctr, "controller");
    REQUIRE(model.tmm().submodel_id("controller") == ctr);
    REQUIRE(model.tmm().nodes().node_label_from_idx(0) == "controller:1");

    model.tmm().remove_submodel(ctr);
    REQUIRE_FALSE(model.gmm().submodels().contains(ctr));
    REQUIRE(model.tmm().nodes().num_nodes() == 0);
}

TEST_CASE("shared submodels: joining a network and a geometry",
          "[submodels][thermalmodel]") {
    auto geometry = std::make_shared<GeometryModel>("geometry");
    const SubmodelId ctr = geometry->submodels().add("ctr");

    // A network without submodels takes the ones of the geometry.
    const ThermalModel first(
        "first", std::make_shared<ThermalMathematicalModel>("a"), geometry);
    REQUIRE(first.tmm().submodel_id("ctr") == ctr);

    // One with the same names and ids shares them, and the first network
    // keeps them too.
    auto same = std::make_shared<ThermalMathematicalModel>("b");
    static_cast<void>(same->add_submodel("ctr"));
    ThermalModel second("second", same, geometry);
    second.submodels().rename(ctr, "box");
    REQUIRE(first.tmm().submodel_name(ctr) == "box");
    REQUIRE(second.tmm().submodel_name(ctr) == "box");

    auto other = std::make_shared<ThermalMathematicalModel>("c");
    const SubmodelId plm = other->add_submodel("plm");
    REQUIRE_THROWS_AS(ThermalModel("third", other, geometry),
                      std::invalid_argument);

    // A geometry without submodels takes the ones of the network.
    const ThermalModel fourth("fourth", other,
                              std::make_shared<GeometryModel>("empty"));
    REQUIRE(fourth.gmm().submodels().find("plm") == plm);
}

TEST_CASE("shared submodels: a copy has its own registry",
          "[submodels][thermalmodel][copy]") {
    ThermalModel model("model");
    const SubmodelId ctr = model.submodels().add("ctr");
    const auto copy_of_model = model.copy();
    copy_of_model->submodels().rename(ctr, "box");
    REQUIRE(model.submodels().name(ctr) == "ctr");
    REQUIRE(copy_of_model->tmm().submodel_name(ctr) == "box");
    REQUIRE(copy_of_model->gmm().submodels().name(ctr) == "box");
}
