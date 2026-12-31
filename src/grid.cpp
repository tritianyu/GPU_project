#include "grid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace pf {
namespace {

using C = std::complex<double>;
using Rows = std::vector<Vec>;
constexpr double rad = 3.14159265358979323846 / 180.0;
constexpr int int_max = std::numeric_limits<int>::max();

struct Case {
    double base = 0.0;
    Rows bus, gen, branch;
};

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

int integer(double x) {
    require(x >= 0.0 && x <= int_max && x == std::floor(x),
            "expected nonnegative 32-bit bus index or type");
    return static_cast<int>(x);
}

std::string trim(const std::string& line) {
    constexpr auto ws = " \t\r\n";
    const auto a = line.find_first_not_of(ws);
    if (a == std::string::npos) return {};
    return line.substr(a, line.find_last_not_of(ws) - a + 1);
}

// Use strtod to accept the Inf/-Inf generator limits in the PEGASE tables.
// Keep the reader deliberately limited to literal data, never MATLAB code.
Vec numeric_row(const std::string& line, bool allow_q_limits) {
    Vec out;
    const char* p = line.c_str();
    while (*p) {
        if (*p == ' ' || *p == '\t' || *p == '\r' || *p == ',') {
            ++p;
            continue;
        }
        char* end = nullptr;
        const double x = std::strtod(p, &end);
        if (p == end || (*end && *end != ',' && *end != ' ' && *end != '\t' && *end != '\r'))
            throw std::runtime_error("expected literal numeric data");
        const bool limit = allow_q_limits && (out.size() == 3 || out.size() == 4);
        if (!std::isfinite(x) && !(limit && std::isinf(x)))
            throw std::runtime_error("nonfinite field");
        out.push_back(x);
        p = end;
    }
    return out;
}

Case parse(const std::string& path) {
    std::ifstream input(path);
    require(input.good(), "cannot open MATPOWER file " + path);
    Case c;
    Rows* matrix = nullptr;
    std::string line;
    int number = 0;
    try {
        while (std::getline(input, line)) {
            ++number;
            line = trim(line.substr(0, line.find('%')));
            if (line.empty()) continue;
            if (!matrix) {
                if (line.compare(0, 3, "mpc") != 0) continue;
                auto eq = line.find('=');
                require(eq != std::string::npos, "expected mpc assignment");
                std::string name = trim(line.substr(0, eq));
                line = trim(line.substr(eq + 1));
                if (name == "mpc.version" || name == "mpc.baseMVA") {
                    if (!line.empty() && line.back() == ';') line.pop_back();
                    if (name == "mpc.version") {
                        require(trim(line) == "'2'", "only MATPOWER v2 is supported");
                    } else {
                        Vec base = numeric_row(line, false);
                        require(base.size() == 1 && base[0] > 0.0, "invalid baseMVA");
                        c.base = base[0];
                    }
                    continue;
                }
                if (name == "mpc.bus") matrix = &c.bus;
                else if (name == "mpc.gen") matrix = &c.gen;
                else if (name == "mpc.branch") matrix = &c.branch;
                else {
                    if (name.find('(') != std::string::npos)
                        throw std::runtime_error("indexed MATLAB assignments are unsupported");
                    continue;  // e.g. gencost, bus names
                }
                require(matrix->empty() && !line.empty() && line.front() == '[',
                        "expected unique literal matrix");
                line.erase(0, 1);
            }
            const auto close = line.find(']');
            if (close != std::string::npos) {
                const auto tail = trim(line.substr(close + 1));
                require(tail.empty() || tail == ";", "unexpected matrix suffix");
                line.resize(close);
            }
            std::size_t pos = 0;
            while (pos < line.size()) {
                const auto sep = line.find(';', pos);
                auto row = numeric_row(line.substr(pos, sep - pos), matrix == &c.gen);
                if (!row.empty()) {
                    std::size_t min_size = matrix == &c.bus ? 13 : matrix == &c.gen ? 10 : 11;
                    require(row.size() >= min_size, "missing bus, generator or branch fields");
                    matrix->push_back(std::move(row));
                }
                if (sep == std::string::npos) break;
                pos = sep + 1;
            }
            if (close != std::string::npos) matrix = nullptr;
        }
        require(input.eof() && !matrix, "truncated case file");
        require(c.base > 0 && !c.bus.empty() && !c.gen.empty() && !c.branch.empty(),
                "missing required case data");
    } catch (const std::runtime_error& e) {
        throw std::runtime_error(path + ":" + std::to_string(number) + ": " + e.what());
    }
    return c;
}

struct Bus {
    int id, type;
    double vm, va, qload;
    C spec, shunt;
    double qmax = 0.0;
    bool online = false;
    int internal = -1;
};

} // namespace

Grid read_grid(const std::string& path) {
    return read_grid_with_pq(path, -1);
}

Grid read_grid_with_pq(const std::string& path, int external_id) {
    const Case c = parse(path);
    const double base = c.base;
    require(c.bus.size() <= static_cast<std::size_t>(int_max / 2), "too many buses");
    std::vector<Bus> buses;
    std::unordered_map<int, std::size_t> index;
    for (const Vec& r : c.bus) {
        const int id = integer(r[0]), type = integer(r[1]);
        require(type >= 1 && type <= 4, "invalid bus type");
        require(index.emplace(id, buses.size()).second, "duplicate bus id");
        buses.push_back(Bus{id, type, r[7], rad * r[8], r[3],
                            C(-r[2], -r[3]) / base, C(r[4], r[5]) / base});
    }
    auto lookup = [&](double id) -> Bus& {
        auto it = index.find(integer(id));
        if (it == index.end()) throw std::runtime_error("unknown external bus id");
        return buses[it->second];
    };
    for (const Vec& r : c.gen) {
        Bus& b = lookup(r[0]);
        if (r[7] <= 0.0 || b.type == 4) continue;
        b.online = true;
        b.spec += C(r[1], r[2]) / base;
        b.qmax += r[3];
        if (b.type == 2 || b.type == 3) b.vm = r[5];
    }

    if (external_id != -1) {
        Bus& b = lookup(external_id);
        require(b.type == 2 && b.online && std::isfinite(b.qmax),
                "cold PV -> PQ rebuild requires an online PV bus with finite Qmax");
        b.type = 1;
        b.spec = C(b.spec.real(), (b.qmax - b.qload) / base);
    }

    Grid grid;
    grid.base_mva_ = base;
    Bus* ref = nullptr;
    for (Bus& b : buses) {
        if (b.type == 4) continue;
        if (!b.online) b.type = 1;   // no voltage regulation without an online generator
        require(b.vm > 0.0, "invalid initial voltage magnitude");
        if (b.type == 3) {
            require(!ref, "multiple reference buses are unsupported");
            ref = &b;
        }
    }
    require(ref != nullptr, "need one reference bus with an online generator");
    grid.off.push_back(0);
    for (Bus& b : buses) {
        if (b.type == 4 || b.type == 3) continue;
        b.internal = static_cast<int>(grid.ids.size());
        grid.ids.push_back(b.id);
        grid.vm_.push_back(b.vm);
        grid.va_.push_back(b.va);
        grid.qload_.push_back(b.qload);
        grid.qmax_.push_back(b.qmax);
        grid.spec_.push_back(b.spec);
        grid.off.push_back(grid.off.back() + (b.type == 1 ? 2 : 1));
    }
    const int nb = static_cast<int>(grid.ids.size());
    require(nb > 0, "no nonreference buses");
    ref->internal = nb;
    grid.vm_.push_back(ref->vm);
    grid.va_.push_back(ref->va);

    // Use ordered maps to coalesce parallel circuits while preserving
    // structural entries even if their numerical contributions cancel.
    std::vector<std::map<int, C>> y(nb + 1);
    for (const Bus& b : buses)
        if (b.internal >= 0) y[b.internal][b.internal] = b.shunt;
    for (const Vec& r : c.branch) {
        if (r[10] <= 0.0) continue;
        const int f = lookup(r[0]).internal, t = lookup(r[1]).internal;
        if (f < 0 || t < 0) continue;
        const C z(r[2], r[3]);
        require(z != C{} && r[8] >= 0, "zero impedance or negative transformer tap");
        const C series = 1.0 / z;
        const C end = series + C(0.0, 0.5 * r[4]);
        const C tap = std::polar(r[8] == 0 ? 1.0 : r[8], rad * r[9]);
        y[f][f] += end / std::norm(tap);
        y[f][t] -= series / std::conj(tap);
        y[t][f] -= series / tap;
        y[t][t] += end;
    }

    // Test connectivity before cutting the reference: the induced graph
    // can legitimately have more than one component.
    std::vector<bool> reached(nb + 1);
    reached[nb] = true;
    std::vector<int> todo{nb};
    for (std::size_t k = 0; k < todo.size(); ++k) {
        for (const auto& entry : y[todo[k]]) {
            const int j = entry.first;
            if (!reached[j]) {
                reached[j] = true;
                todo.push_back(j);
            }
        }
    }
    require(todo.size() == y.size(), "in-service network disconnected from reference");
    grid.adj.resize(nb);
    grid.yrows_.resize(nb);
    for (int i = 0; i < nb; ++i) {
        for (const auto& e : y[i]) {
            grid.yrows_[i].push_back({e.first, e.second});
            if (e.first != i && e.first != nb) grid.adj[i].push_back(e.first);
        }
    }
    grid.build_pattern();
    return grid;
}

void Grid::build_pattern() {
    n = off.back();
    row_ptr_.assign(1, 0);
    columns_.clear();
    const int nb = static_cast<int>(ids.size());
    for (int i = 0; i < nb; ++i) {
        for (int row = off[i]; row < off[i + 1]; ++row) {
            for (const auto& e : yrows_[i]) {
                if (e.j == nb) continue;
                for (int col = off[e.j]; col < off[e.j + 1]; ++col) {
                    if (columns_.size() == static_cast<std::size_t>(int_max))
                        throw std::overflow_error("Jacobian exceeds 32-bit CSR offsets");
                    columns_.push_back(col);
                }
            }
            row_ptr_.push_back(static_cast<int>(columns_.size()));
        }
    }
}

Vec Grid::start(bool flat) const {
    Vec x(n);
    for (int i = 0; i < static_cast<int>(ids.size()); ++i) {
        x[off[i]] = flat ? va_.back() : va_[i];
        if (off[i + 1] - off[i] == 2) x[off[i] + 1] = flat ? 1.0 : vm_[i];
    }
    return x;
}

bool Grid::positive(const Vec& x) const {
    if (x.size() != static_cast<std::size_t>(n)) return false;
    for (int i = 0; i < static_cast<int>(ids.size()); ++i) {
        if (!std::isfinite(x[off[i]])) return false;
        if (off[i + 1] - off[i] != 2) continue;
        const double v = x[off[i] + 1];
        if (!(v > 0.0) || !std::isfinite(v)) return false;
    }
    return true;
}

std::vector<C> Grid::voltage(const Vec& x) const {
    if (!positive(x)) throw std::invalid_argument("invalid voltage state");
    const int nb = static_cast<int>(ids.size());
    std::vector<C> u(nb + 1);
    for (int i = 0; i < nb; ++i) {
        const double vm = off[i + 1] - off[i] == 2 ? x[off[i] + 1] : vm_[i];
        u[i] = std::polar(vm, x[off[i]]);
    }
    u[nb] = std::polar(vm_.back(), va_.back());
    return u;
}

Vec Grid::mismatch(const Vec& x) const {
    const auto u = voltage(x);
    Vec f(n);
    for (int i = 0; i < static_cast<int>(ids.size()); ++i) {
        C current{};
        for (const auto& e : yrows_[i]) current += e.y * u[e.j];
        const C mismatch = u[i] * std::conj(current) - spec_[i];
        f[off[i]] = mismatch.real();
        if (off[i + 1] - off[i] == 2) f[off[i] + 1] = mismatch.imag();
    }
    return f;
}

CSR Grid::jacobian(const Vec& x) const {
    const auto u = voltage(x);
    const int nb = static_cast<int>(ids.size());
    CSR jmat;
    jmat.n = n;
    jmat.ptr = row_ptr_;
    jmat.col = columns_;
    jmat.val.resize(columns_.size());
    for (int i = 0; i < nb; ++i) {
        C current{};
        for (const auto& e : yrows_[i]) current += e.y * u[e.j];
        const C s = u[i] * std::conj(current);
        const bool qi = off[i + 1] - off[i] == 2;
        int p = row_ptr_[off[i]], q = row_ptr_[off[i] + 1];
        for (const auto& e : yrows_[i]) {
            const int j = e.j;
            if (j == nb) continue;
            // T_ij = U_i * conj(Y_ij U_j). Differentiating both voltage
            // factors gives i*(delta_ij S_i - T_ij) and (delta_ij S_i + T_ij)/V_j.
            const C t = u[i] * std::conj(e.y * u[j]);
            const C diagonal = i == j ? s : C{};
            const C da = C(0.0, 1.0) * (diagonal - t);
            jmat.val[p++] = da.real();
            if (qi) jmat.val[q++] = da.imag();
            if (off[j + 1] - off[j] == 2) {
                const C dv = (diagonal + t) / x[off[j] + 1];
                jmat.val[p++] = dv.real();
                if (qi) jmat.val[q++] = dv.imag();
            }
        }
    }
    return jmat;
}

double Grid::qmax_mvar(int i) const {
    if (i < 0 || i >= static_cast<int>(ids.size()))
        throw std::out_of_range("invalid internal bus index");
    return qmax_[i];
}

Grid Grid::with_pq(int i, double q_generation_mvar) const {
    if (i < 0 || i >= static_cast<int>(ids.size()) || off[i + 1] - off[i] != 1)
        throw std::invalid_argument("with_pq requires a nonreference PV bus index");
    if (!std::isfinite(q_generation_mvar))
        throw std::invalid_argument("with_pq requires a finite reactive generation");
    Grid copy = *this;
    copy.spec_[i].imag((q_generation_mvar - qload_[i]) / base_mva_);
    for (std::size_t k = static_cast<std::size_t>(i) + 1; k < copy.off.size(); ++k)
        ++copy.off[k];
    copy.build_pattern();
    return copy;
}

} // namespace pf
