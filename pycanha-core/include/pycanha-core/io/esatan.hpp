/// Readers of .TMD files, the HDF5 files with the results of ESATAN-TMS.
/**
 * Both readers find the node quantities by their names in the file, take the
 * temperatures to kelvin with the offset that the file gives (TAbs), and leave
 * out the inactive nodes, with their conductors.
 *
 * The main model of the file is ROOT. A submodel keeps its name in lower case,
 * and one inside another has both names: BOX:INNER is "box__inner". A submodel
 * without active nodes is not made.
 *
 * A file that cannot be read, that lacks something needed, or that gives one
 * active node twice raises std::runtime_error with the name of the file and
 * what is wrong. The model and the thermal data are then as they were.
 */
#pragma once

#include <string>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"

namespace pycanha {

class ThermalData;
class ThermalMathematicalModel;

/**
 * @brief Reads node quantities of every dump of a .TMD file, and its user
 * constants, into the data model @p model_name of @p thermal_data.
 *
 * It makes no nodes and no couplings. A quantity that the file does not have
 * leaves its series empty, with a warning. The constants of a submodel have
 * its name before theirs, as the file writes it: BOX__INNER__K.
 *
 * The columns have the submodel ids of the network of @p thermal_data, where
 * a submodel that is only in the file is added, empty. Without a network, the
 * ids follow the order of the file.
 *
 * A node that is inactive only in some dumps raises std::runtime_error with its
 * label. One that changes between diffusive and boundary does not.
 *
 * @return The node number of each column. DataModel::node_submodels() has the
 * submodels.
 * @throws std::invalid_argument for a repeated attribute or one that is not a
 * node quantity.
 * @throws std::runtime_error when the data model exists and @p overwrite is
 * false.
 */
std::vector<Index> read_tmd_transient(
    const std::string& filepath, ThermalData& thermal_data,
    const std::string& model_name, bool overwrite = false,
    const std::vector<DataModelAttribute>& attributes = {
        DataModelAttribute::T, DataModelAttribute::C, DataModelAttribute::QA,
        DataModelAttribute::QE, DataModelAttribute::QI, DataModelAttribute::QR,
        DataModelAttribute::QS});

/// Builds the network of a thermal model from a .TMD file.
class ESATANReader {
  public:
    explicit ESATANReader(ThermalMathematicalModel& model);

    /**
     * @brief Adds the nodes and the conductors of the first dump of a .TMD
     * file to the model.
     *
     * Parallel conductors, several between the same two nodes, are added into
     * one coupling. It replaces the one that the model has between those
     * nodes, unless the user gave it. So reading a file twice changes nothing.
     * The conductors that are off are left out, and the one-way ones (GF) too,
     * with a warning.
     *
     * A node that the model already has keeps its type and its values, with a
     * warning. A quantity that the file does not have is zero in the new
     * nodes, with a warning. An emissivity or an absorptivity that the file has
     * as not defined is -1.
     */
    void build_from_tmd(const std::string& filepath);

  private:
    ThermalMathematicalModel& _model;
};

}  // namespace pycanha
