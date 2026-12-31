#include "sparse.hpp"

#ifdef PF_KLU
#include <klu.h>
#endif

namespace pf {
namespace {

int slot(const CSR& a, int i, int j) {
    auto first = a.col.begin() + a.ptr[i];
    auto last = a.col.begin() + a.ptr[i + 1];
    const auto it = std::lower_bound(first, last, j);
    if (it == last || *it != j) throw std::runtime_error("missing diagonal block entry");
    return static_cast<int>(it - a.col.begin());
}

void check_pivot(double x, int row, const char* method) {
    if (x == 0.0 || !std::isfinite(x)) {
        throw std::runtime_error(std::string(method) + " invalid pivot at row " +
                                 std::to_string(row));
    }
}

// Minimum-degree seed for each connected component. Neighbors are queued
// by (degree, internal bus index). Variables inside a PQ block stay paired.
std::vector<int> bus_order(const Grid& g, bool rcm) {
    const int nb = static_cast<int>(g.ids.size());
    std::vector<int> roots(nb);
    std::iota(roots.begin(), roots.end(), 0);
    if (!rcm) return roots;

    auto less = [&](int a, int b) {
        const auto da = g.adj[a].size(), db = g.adj[b].size();
        return da == db ? a < b : da < db;
    };
    std::sort(roots.begin(), roots.end(), less);
    std::vector<int> order, next;
    std::vector<bool> seen(nb);
    order.reserve(nb);
    for (int root : roots) {
        if (seen[root]) continue;
        const auto start = order.size();
        seen[root] = true;
        order.push_back(root);
        for (auto k = start; k < order.size(); ++k) {
            next.clear();
            for (int j : g.adj[order[k]]) {
                if (seen[j]) continue;
                seen[j] = true;
                next.push_back(j);
            }
            std::sort(next.begin(), next.end(), less);
            order.insert(order.end(), next.begin(), next.end());
        }
        std::reverse(order.begin() + start, order.end());
    }
    return order;
}

// L rows depend only on earlier L rows. This same schedule is valid for
// row-oriented ILU(0) factorization because the pivot row is complete
// before its upper entries are read. U has its own reverse dependency DAG.
Levels build_levels(const CSR& a, const std::vector<int>& diag, bool lower) {
    std::vector<int> label(a.n, 0);
    int count = 0;
    for (int r = 0; r < a.n; ++r) {
        const int i = lower ? r : a.n - 1 - r;
        const int begin = lower ? a.ptr[i] : diag[i] + 1;
        const int end = lower ? diag[i] : a.ptr[i + 1];
        for (int k = begin; k < end; ++k)
            label[i] = std::max(label[i], label[a.col[k]] + 1);
        count = std::max(count, label[i] + 1);
    }
    Levels out;
    out.ptr.assign(count + 1, 0);
    out.rows.resize(a.n);
    for (int lev : label) ++out.ptr[lev + 1];
    std::partial_sum(out.ptr.begin(), out.ptr.end(), out.ptr.begin());
    auto cursor = out.ptr;
    for (int r = 0; r < a.n; ++r) {
        const int i = lower ? r : a.n - 1 - r;
        out.rows[cursor[label[i]]++] = i;
    }
    return out;
}

#ifdef PF_KLU
class KluDirect final : public Direct {
    klu_common common_{};
    klu_symbolic* symbolic_ = nullptr;
    std::vector<int> source_ptr_, source_col_, ap_, ai_, map_;
    Vec ax_;

    void analyze(const CSR& a) {
        if (symbolic_) klu_free_symbolic(&symbolic_, &common_);
        source_ptr_ = a.ptr;
        source_col_ = a.col;
        ap_.assign(a.n + 1, 0);
        ai_.resize(a.col.size());
        ax_.resize(a.col.size());
        map_.resize(a.col.size());
        for (int j : a.col) ++ap_[j + 1];
        std::partial_sum(ap_.begin(), ap_.end(), ap_.begin());
        auto cursor = ap_;
        for (int i = 0; i < a.n; ++i) {
            for (int k = a.ptr[i]; k < a.ptr[i + 1]; ++k) {
                const int t = cursor[a.col[k]]++;
                ai_[t] = i;
                map_[t] = k;
            }
        }
        symbolic_ = klu_analyze(a.n, ap_.data(), ai_.data(), &common_);
        if (!symbolic_ || common_.status != KLU_OK)
            throw std::runtime_error("KLU symbolic analysis failed, status=" +
                                     std::to_string(common_.status));
    }

public:
    KluDirect() {
        require(klu_defaults(&common_) != 0, "klu_defaults failed");
        common_.halt_if_singular = 1;
    }
    KluDirect(const KluDirect&) = delete;
    KluDirect& operator=(const KluDirect&) = delete;
    ~KluDirect() override {
        if (symbolic_) klu_free_symbolic(&symbolic_, &common_);
    }

    Vec solve(const CSR& a, const Vec& b) override {
        require(a.n > 0 && b.size() == static_cast<std::size_t>(a.n) &&
                a.val.size() == a.col.size(), "KLU dimension mismatch");
        if (!symbolic_ || a.ptr != source_ptr_ || a.col != source_col_) analyze(a);
        for (std::size_t k = 0; k < map_.size(); ++k) ax_[k] = a.val[map_[k]];
        Vec x = b;
        // Keep only symbolic ordering across Newton steps. Numerical
        // factors, including pivot decisions, are fresh for each Jacobian.
        klu_numeric* factors = klu_factor(ap_.data(), ai_.data(), ax_.data(),
                                          symbolic_, &common_);
        bool ok = factors && common_.status == KLU_OK;
        if (ok) ok = klu_solve(symbolic_, factors, a.n, 1, x.data(), &common_) != 0;
        const int status = common_.status;
        if (factors) klu_free_numeric(&factors, &common_);
        if (!ok || status != KLU_OK)
            throw std::runtime_error("KLU numeric solve failed, status=" +
                                     std::to_string(status));
        for (double v : x)
            if (!std::isfinite(v)) throw std::runtime_error("KLU nonfinite solution");
        return x;
    }
};
#endif

} // namespace

std::unique_ptr<Direct> make_klu() {
#ifdef PF_KLU
    return std::make_unique<KluDirect>();
#else
    throw std::runtime_error("KLU is unavailable. Rebuild with SuiteSparse KLU support.");
#endif
}

CSR diagonal_inverse(const Grid& g, const CSR& a, bool block) {
    require(g.n == a.n, "Jacobi dimension mismatch");
    CSR z;
    z.n = a.n;
    z.ptr.reserve(a.n + 1);
    z.ptr.push_back(0);
    auto append = [&](int col, double value) {
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite Jacobi inverse");
        z.col.push_back(col);
        z.val.push_back(value);
    };
    for (int bus = 0; bus < static_cast<int>(g.ids.size()); ++bus) {
        const int i = g.off[bus], end = g.off[bus + 1];
        if (!block || end == i + 1) {
            for (int r = i; r < end; ++r) {
                const double d = a.val[slot(a, r, r)];
                check_pivot(d, r, "Jacobi");
                append(r, 1.0 / d);
                z.ptr.push_back(static_cast<int>(z.col.size()));
            }
        } else {
            const double h = a.val[slot(a, i, i)];
            const double b = a.val[slot(a, i, i + 1)];
            const double c = a.val[slot(a, i + 1, i)];
            const double d = a.val[slot(a, i + 1, i + 1)];
            const double det = h * d - b * c;
            check_pivot(det, i, "block Jacobi");
            append(i, d / det);
            append(i + 1, -b / det);
            z.ptr.push_back(static_cast<int>(z.col.size()));
            append(i, -c / det);
            append(i + 1, h / det);
            z.ptr.push_back(static_cast<int>(z.col.size()));
        }
    }
    return z;
}

void Ilu::symbolic(const Grid& g, const CSR& a, bool rcm) {
    require(g.n == a.n, "ILU dimension mismatch");
    perm.clear();
    perm.reserve(a.n);
    for (int i : bus_order(g, rcm))
        for (int k = g.off[i]; k < g.off[i + 1]; ++k) perm.push_back(k);
    std::vector<int> inverse(a.n);
    for (int i = 0; i < a.n; ++i) inverse[perm[i]] = i;

    lu.n = a.n;
    lu.ptr.assign(1, 0);
    lu.col.resize(a.col.size());
    lu.val.assign(a.col.size(), 0.0);
    pos.resize(a.col.size());
    diag.assign(a.n, -1);
    std::vector<std::pair<int, int>> row;
    int dst = 0;
    for (int i = 0; i < a.n; ++i) {
        const int src = perm[i];
        row.clear();
        for (int k = a.ptr[src]; k < a.ptr[src + 1]; ++k)
            row.emplace_back(inverse[a.col[k]], k);
        std::sort(row.begin(), row.end());
        for (const auto& entry : row) {
            if (entry.first == i) diag[i] = dst;
            lu.col[dst] = entry.first;
            pos[dst++] = entry.second;
        }
        lu.ptr.push_back(dst);
        if (diag[i] < 0) throw std::runtime_error("ILU(0) missing structural pivot");
    }
    low = build_levels(lu, diag, true);
    up = build_levels(lu, diag, false);
}

void Ilu::factor(const CSR& a) {
    require(a.n == lu.n && a.val.size() == pos.size(),
            "call ILU symbolic analysis after a structure change");
    for (std::size_t t = 0; t < pos.size(); ++t) lu.val[t] = a.val[pos[t]];
    // Dense index scratch for the active row only. Updates whose columns
    // are absent from this row are discarded (zero fill, no pivot shifts).
    std::vector<int> where(a.n, -1);
    for (int i = 0; i < lu.n; ++i) {
        const int start = lu.ptr[i], end = lu.ptr[i + 1];
        for (int k = start; k < end; ++k) where[lu.col[k]] = k;
        for (int k = start; k < diag[i]; ++k) {
            const int j = lu.col[k];
            const double lij = lu.val[k] / lu.val[diag[j]];
            lu.val[k] = lij;
            for (int t = diag[j] + 1; t < lu.ptr[j + 1]; ++t) {
                const int target = where[lu.col[t]];
                if (target >= start) lu.val[target] -= lij * lu.val[t];
            }
        }
        check_pivot(lu.val[diag[i]], i, "ILU(0)");
        for (int t = start; t < end; ++t)
            if (!std::isfinite(lu.val[t])) throw std::runtime_error("nonfinite ILU(0) factor");
    }
}

void Ilu::apply(const double* x, double* y, double* tmp) const {
    // tmp receives the right-hand side in the permuted coordinates.
    // The strictly lower part stores L with an implicit unit diagonal.
    for (int i = 0; i < lu.n; ++i) {
        double v = x[perm[i]];
        for (int k = lu.ptr[i]; k < diag[i]; ++k) v -= lu.val[k] * tmp[lu.col[k]];
        tmp[i] = v;
    }
    for (int i = lu.n - 1; i >= 0; --i) {
        double v = tmp[i];
        for (int k = diag[i] + 1; k < lu.ptr[i + 1]; ++k) v -= lu.val[k] * tmp[lu.col[k]];
        tmp[i] = v / lu.val[diag[i]];
        y[perm[i]] = tmp[i];
    }
}

} // namespace pf
