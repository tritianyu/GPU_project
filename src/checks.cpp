#include "checks.hpp"
#include "spai.hpp"

#include <fstream>
#include <iostream>
#include <tuple>

namespace pf {
namespace {

bool close(double a, double b) {
    return std::abs(a - b) <= 1.e-12 * (1.0 + std::abs(a) + std::abs(b))
           && std::isfinite(a) && std::isfinite(b);
}

void same_values(const Vec& a, const Vec& b, const char* message) {
    require(a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), close), message);
}

// Color columns that share an equation differently. For each color one
// centered difference checks every structural entry in that group. A final
// dense direction also probes derivatives missing from the sparse pattern.
void finite_differences(const Grid& g, const Vec& x) {
    const CSR a = g.jacobian(x);
    std::vector<Ints> rows(g.n);
    Vec scale(g.n, 1.0);
    for (int i = 0; i < g.n; ++i) {
        for (int k = a.ptr[i]; k < a.ptr[i + 1]; ++k) {
            rows[a.col[k]].push_back(i);
            scale[i] += std::abs(a.val[k]);
        }
    }
    Ints color(g.n, -1), mark(g.n, -1);
    int count = 0;
    for (int j = 0; j < g.n; ++j) {
        for (int i : rows[j]) {
            for (int k = a.ptr[i]; k < a.ptr[i + 1]; ++k) {
                int c = color[a.col[k]];
                if (c >= 0) mark[c] = j;
            }
        }
        int c = 0;
        while (c < count && mark[c] == j) ++c;
        color[j] = c;
        count = std::max(count, c + 1);
    }
    const double h = std::cbrt(std::numeric_limits<double>::epsilon());
    double worst = 0.0;
    Vec v(g.n), xp(g.n), xm(g.n);
    for (int c = 0; c <= count; ++c) {
        for (int j = 0; j < g.n; ++j) {
            v[j] = c == count ? std::sin(1.7 * (j + 1)) : double(color[j] == c);
            xp[j] = x[j] + h * v[j];
            xm[j] = x[j] - h * v[j];
        }
        const Vec fp = g.mismatch(xp), fm = g.mismatch(xm);
        for (int i = 0; i < g.n; ++i) {
            double exact = 0.0;
            for (int k = a.ptr[i]; k < a.ptr[i + 1]; ++k)
                exact += a.val[k] * v[a.col[k]];
            const double fd = (fp[i] - fm[i]) / (2.0 * h);
            const double err = std::abs(fd - exact) / scale[i];
            if (!(err < 1.e-7))
                throw std::runtime_error("finite difference failed at reduced equation " +
                                         std::to_string(i) + ", direction " + std::to_string(c));
            worst = std::max(worst, err);
        }
    }
    std::cout << "Jacobian directions=" << count + 1 << " max_scaled_error=" << worst << '\n';
}

void check_reference_path() {
    // Locate the fixture from either the build-time source path or project root.
    const std::string source = __FILE__;
    std::string path = source.substr(0, source.find_last_of("/\\") + 1) + "../data/check3.m";
    if (!std::ifstream(path)) path = "data/check3.m";
    const Grid g = read_grid(path);
    require(g.ids == Ints{30, 20} && g.adj[0].empty() && g.adj[1].empty(),
            "reference bus created a spurious edge");
    const CSR j = g.jacobian(g.start(true));
    const Ints ptr{0, 1, 2}, col{0, 1};
    require(j.ptr == ptr && j.col == col, "reduced path Jacobian must be diagonal");
    same_values(j.val, {10.0, 5.0}, "missing reference branch contribution");
    Options opts;
    opts.method = "two";
    Pattern pattern(g, j, opts);
    Choice full(pattern, Support::Two);
    Layout layout(g, pattern, full.mask, false, false);
    require(layout.z.ptr == ptr && layout.z.col == col && pattern.extra[0].empty() &&
            pattern.extra[1].empty(), "two-hop pattern crosses the reference bus");
    Fits fits(2);
    fit_cpu(layout, pattern, j, fits, 1);
    same_values(layout.z.val, {0.1, 0.2}, "incorrect reference path inverse");
}

auto fields(const Tile& t) {
    return std::tie(t.p, t.q, t.d, t.q1, t.row, t.gather, t.ngather, t.slot,
                    t.target0, t.target1, t.extra, t.count, t.residual);
}

void same_layout(const Layout& a, const Layout& b) {
    require(a.z.n == b.z.n && a.z.ptr == b.z.ptr && a.z.col == b.z.col &&
            a.slots == b.slots && a.rows == b.rows && a.nr == b.nr &&
            a.entries.size() == b.entries.size() && a.tiles.size() == b.tiles.size(),
            "different layout after a cold rebuild");
    for (std::size_t k = 0; k < a.tiles.size(); ++k)
        if (fields(a.tiles[k]) != fields(b.tiles[k]))
            throw std::runtime_error("stale tile dimensions or offsets after PV switch");
    for (std::size_t k = 0; k < a.entries.size(); ++k) {
        const auto& x = a.entries[k];
        const auto& y = b.entries[k];
        if (x.row != y.row || x.col != y.col || x.csr != y.csr)
            throw std::runtime_error("stale gather map after PV switch");
    }
}

} // namespace

void check_model(const Grid& g, const Options& o) {
    check_reference_path();
    const Vec x = g.start(o.flat);
    finite_differences(g, x);
    // Flat lossless starts can make angle/magnitude cross derivatives vanish.
    Vec probe = x;
    for (int j = 0; j < g.n; ++j) probe[j] += 0.005 * std::sin(0.9 * (j + 1));
    finite_differences(g, probe);
}

void check_switch(const Grid& g, const Options& o) {
    int b = 0;
    const int nb = static_cast<int>(g.ids.size());
    while (b < nb && (g.off[b + 1] - g.off[b] != 1 || !std::isfinite(g.qmax_mvar(b)))) ++b;
    require(b < nb, "switch check needs a PV bus with finite total Qmax");
    const Grid changed = g.with_pq(b, g.qmax_mvar(b));
    const Grid fresh = read_grid_with_pq(o.file, g.ids[b]);
    require(changed.n == g.n + 1 && changed.ids == g.ids && changed.adj == g.adj &&
            changed.ids == fresh.ids && changed.off == fresh.off && changed.adj == fresh.adj,
            "PV switch changed the wrong bus or graph");
    // Insert the original regulated voltage, including for a flat start.
    // The remaining PV and PQ state variables retain their old values.
    const int added = g.off[b] + 1;
    const Vec old_x = g.start(o.flat);
    Vec x = old_x;
    x.insert(x.begin() + added, changed.start(false)[added]);
    same_values(changed.start(false), fresh.start(false), "changed starting state");
    const Vec before = g.mismatch(old_x), after = changed.mismatch(x);
    same_values(after, fresh.mismatch(x), "inconsistent injection at PV switch");
    const CSR old = g.jacobian(old_x), a = changed.jacobian(x), f = fresh.jacobian(x);
    require(a.n == f.n && a.ptr == f.ptr && a.col == f.col, "incorrect rebuilt Jacobian pattern");
    same_values(a.val, f.val, "incorrect rebuilt Jacobian values");
    // Deleting the newly introduced Q equation and |V| variable must
    // recover the old Jacobian at exactly the same physical voltages.
    for (int i = 0; i < g.n; ++i) {
        const int row = i + (i >= added);
        require(close(before[i], after[row]), "switch changed an old mismatch equation");
        int k = old.ptr[i];
        for (int p = a.ptr[row]; p < a.ptr[row + 1]; ++p) {
            if (a.col[p] == added) continue;
            if (k >= old.ptr[i + 1] || old.col[k] != a.col[p] - (a.col[p] > added) ||
                !close(old.val[k], a.val[p]))
                throw std::runtime_error("switch changed an old Jacobian entry");
            ++k;
        }
        require(k == old.ptr[i + 1], "switch dropped old Jacobian entries");
    }
    finite_differences(changed, x);
    Options fixed = o;
    fixed.method = "cap64";
    const Pattern pa(changed, a, fixed), pfresh(fresh, f, fixed);
    require(pa.base == pfresh.base && pa.cp == pfresh.cp && pa.row == pfresh.row &&
            pa.pos == pfresh.pos, "stale one-hop pattern after PV switch");
    Ints mask(nb, 0);
    const Layout la(changed, pa, mask, false, fixed.separatePQ);
    const Layout lf(fresh, pfresh, mask, false, fixed.separatePQ);
    same_layout(la, lf);
    require(la.z.ptr == a.ptr && la.z.col == a.col,
            "one-hop slots must coincide with the new structural Jacobian");
    const Choice cap(pa, Support::Cap64), reference(pfresh, Support::Cap64);
    require(cap.mask == reference.mask && pa.extra == pfresh.extra,
            "stale Cap64 pattern after PV switch");
    const Layout mixed(changed, pa, cap.mask, false, fixed.separatePQ);
    same_layout(mixed, Layout(fresh, pfresh, reference.mask, false, fixed.separatePQ));
    require(mixed.oversize == la.oversize, "Cap64 changed the size exceptions");
    std::cout << "PV->PQ bus=" << g.ids[b] << " Qmax_MVAr=" << g.qmax_mvar(b)
              << " n_before=" << g.n << " n_after=" << changed.n
              << " one_hop_nnz=" << la.z.val.size() << " cap64_nnz=" << mixed.z.val.size() << '\n';
}

} // namespace pf
