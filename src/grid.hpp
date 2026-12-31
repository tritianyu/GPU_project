#pragma once

#include "types.hpp"

#include <complex>
#include <string>
#include <vector>

namespace pf {

// Bus order follows the input bus table, skipping the reference and type 4.
// Each block is [theta] (PV) or [theta, |V|] (PQ). The corresponding rows
// are [P] or [P, Q]. Voltages and powers use per unit, angles use radians.
struct Grid {
    int n = 0;
    std::vector<int> ids, off;
    std::vector<std::vector<int>> adj;

    Vec start(bool flat) const;
    Vec mismatch(const Vec& x) const;  // F = S_calculated - S_specified
    CSR jacobian(const Vec& x) const;
    bool positive(const Vec& x) const;

    // Controlled PV -> PQ conversion for the structural test. The internal
    // bus index i is zero-based. The limit is total online generation at i.
    // The returned grid needs a new state vector and all-new symbolic maps.
    double qmax_mvar(int i) const;
    Grid with_pq(int i, double q_generation_mvar) const;

private:
    using Complex = std::complex<double>;
    struct Entry {
        int j;
        Complex y;
    };
    // Rows of Y for nonreference buses. Column ids.size() is the fixed
    // reference phasor and is retained in the network equations only.
    std::vector<std::vector<Entry>> yrows_;
    std::vector<Complex> spec_;
    Vec vm_, va_, qmax_, qload_;
    double base_mva_ = 0.0;
    std::vector<int> row_ptr_, columns_;
    void build_pattern();
    std::vector<Complex> voltage(const Vec& x) const;
    friend Grid read_grid(const std::string&);
    friend Grid read_grid_with_pq(const std::string&, int);
};

// MATPOWER v2 static numeric case files (mpc.baseMVA, bus, gen, branch).
// One connected network with a single reference. No MATLAB interpreter,
// ZIP model, controls, automatic reactive-limit handling or OPF constraints.
// Indices and CSR offsets must fit a signed 32-bit integer.
Grid read_grid(const std::string& path);

// Independent cold rebuild for validating a PV -> PQ transition. The
// external bus ID is converted at its aggregate online Qmax before indexing.
Grid read_grid_with_pq(const std::string& path, int external_id);

} // namespace pf
