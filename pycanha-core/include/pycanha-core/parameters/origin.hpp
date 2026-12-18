#pragma once

#include <cstdint>
#include <string_view>

namespace pycanha {

// Who wrote a formula, a table or a coupling. A generator owns what it wrote
// under its origin: a regeneration removes or overwrites it, then writes it
// again. Anything added one at a time is a user formula, table or coupling.
enum class Origin : std::uint8_t {
    user,
    // The conduction builder that turns the geometry into the network.
    conduction_builder,
    // The reader of geometry models in the .erg / .etms format.
    etms_reader,
    // The readers of thermal models (.d and .TMD files).
    esatan_tmm_reader,
    // The reader of geometry models in the STEP-TAS format.
    steptas_gmm_reader,
    // The writer of the loads of an orbit, as tables against time.
    orbital_loads,
    // The radiative computation and the retracer, which write radiative
    // couplings.
    radiative,
};

// The three precedence ranks of an origin, lowest first: a value made by a
// higher rank is never replaced by one made by a lower rank. A file is the
// user's model, so it ranks above what pycanha computes, and below what the
// user sets by hand.
enum class OriginRank : std::uint8_t {
    generated,
    file,
    user,
};

[[nodiscard]] constexpr OriginRank rank(Origin origin) noexcept {
    switch (origin) {
        case Origin::user:
            return OriginRank::user;
        case Origin::etms_reader:
        case Origin::esatan_tmm_reader:
        case Origin::steptas_gmm_reader:
            return OriginRank::file;
        case Origin::conduction_builder:
        case Origin::orbital_loads:
        case Origin::radiative:
            return OriginRank::generated;
    }
    return OriginRank::generated;
}

// The enumerator name, e.g. "conduction_builder".
[[nodiscard]] std::string_view to_string(Origin origin) noexcept;

}  // namespace pycanha
