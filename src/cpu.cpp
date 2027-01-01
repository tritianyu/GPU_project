#include "gmres.hpp"
#include "spai.hpp"
#include "sparse.hpp"

namespace pf {
namespace {

void spmv(const CSR& a, const double* x, double* y) {
    for (int i = 0; i < a.n; ++i) {
        double row = 0.0;
        for (int k = a.ptr[i]; k < a.ptr[i + 1]; ++k)
            row += a.val[k] * x[a.col[k]];
        y[i] = row;
    }
}

double dot(const double* x, const double* y, int n) {
    return std::inner_product(x, x + n, y, 0.0);
}

double length(const double* x, int n) {
    const double v = std::sqrt(dot(x, x, n));
    if (!std::isfinite(v)) throw std::runtime_error("nonfinite linear residual or basis");
    return v;
}

// Keep the Arnoldi basis in contiguous columns. No column of Z*V is saved.
// One extra preconditioner application suffices for each true residual check.
class CpuOps {
    const CSR& j_;
    const Vec& b_;
    const CSR* z_;
    const Ilu* ilu_;
    int n_;
    Vec v_, dx_, r_, t_, tmp_, coeff_;

    double* basis(int i) { return v_.data() + std::size_t(i) * n_; }

    void apply(const double* src, Step& s) {
        if (!z_ && !ilu_) {
            std::copy_n(src, n_, t_.data());
            return;
        }
        const auto begin = Clock::now();
        if (ilu_) ilu_->apply(src, t_.data(), tmp_.data());
        else spmv(*z_, src, t_.data());
        s.apply += ms(begin);
        ++s.apps;
    }

public:
    CpuOps(const CSR& j, const Vec& b, int restart, const CSR* z, const Ilu* ilu)
        : j_(j), b_(b), z_(z), ilu_(ilu), n_(j.n),
          v_((std::size_t(restart) + 1) * n_), dx_(n_), r_(n_), t_(n_), tmp_(n_),
          coeff_(restart) {}

    double reset() {
        std::fill(dx_.begin(), dx_.end(), 0.0);
        r_ = b_;
        return length(b_.data(), n_);
    }

    void start(double beta) {
        double* v0 = basis(0);
        for (int k = 0; k < n_; ++k) v0[k] = r_[k] / beta;
    }

    bool column(int i, double* h, Step& s) {
        apply(basis(i), s);
        double* w = basis(i + 1);
        spmv(j_, t_.data(), w);
        const double original = length(w, n_);
        if (s.it == 0) {
            for (int k = 0; k < n_; ++k) tmp_[k] = w[k] - v_[k];
            s.rhob = length(tmp_.data(), n_);
        }
        std::fill_n(h, i + 1, 0.0);
        // CGS2: form the complete projection before subtracting any term.
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k <= i; ++k) {
                coeff_[k] = dot(basis(k), w, n_);
                h[k] += coeff_[k];
            }
            for (int k = 0; k <= i; ++k) {
                const double* v = basis(k);
                const double c = coeff_[k];
                for (int row = 0; row < n_; ++row) w[row] -= c * v[row];
            }
        }
        h[i + 1] = length(w, n_);
        if (h[i + 1] <= 1e-12 * original) return true;
        const double scale = 1.0 / h[i + 1];
        for (int k = 0; k < n_; ++k) w[k] *= scale;
        return false;
    }

    double update(const Vec& y, Step& s) {
        // The previous residual is dead here, so reuse its storage for V*y.
        std::fill(r_.begin(), r_.end(), 0.0);
        for (int k = 0; k < static_cast<int>(y.size()); ++k) {
            const double* v = basis(k);
            for (int row = 0; row < n_; ++row) r_[row] += y[k] * v[row];
        }
        apply(r_.data(), s);
        for (int row = 0; row < n_; ++row) dx_[row] += t_[row];
        spmv(j_, dx_.data(), r_.data());
        for (int row = 0; row < n_; ++row) r_[row] = b_[row] - r_[row];
        return length(r_.data(), n_);
    }

    Correction result() {
        const double slope = dot(b_.data(), r_.data(), n_) - dot(b_.data(), b_.data(), n_);
        return {std::move(dx_), slope};
    }
};

class CpuEngine final : public Engine {
    const Grid& g_;
    Options o_;
    std::unique_ptr<Direct> direct_;
    std::unique_ptr<Ilu> ilu_;
    std::unique_ptr<Pattern> pattern_;
    std::unique_ptr<Choice> current_, pending_;
    std::unique_ptr<Layout> layout_;
    Fits fits_;
    Vec initial_;
    bool mixed_ = false;

    void install(std::unique_ptr<Choice> c, bool screen, Step& s) {
        const auto begin = Clock::now();
        current_ = std::move(c);
        layout_.reset();
        layout_ = std::make_unique<Layout>(g_, *pattern_, current_->mask, screen,
                                            o_.separatePQ);
        ++s.layouts;
        s.symbolic += ms(begin);
    }

    Fits fit(Layout& a, const CSR& j, Step& s) {
        s.oversize += a.oversize;
        const auto begin = Clock::now();
        Fits local(static_cast<int>(a.tiles.size()));
        fit_cpu(a, *pattern_, j, local, o_.threads);
        auto combined = combine(g_, a, local, o_.separatePQ);
        s.fit += ms(begin);
        return combined;
    }

    Correction direct(const CSR& j, const Vec& b, Step& s) {
        const auto begin = Clock::now();
        if (!direct_) direct_ = make_klu();
        Vec dx = direct_->solve(j, b);
        Vec r(j.n);
        spmv(j, dx.data(), r.data());
        for (int i = 0; i < j.n; ++i) r[i] = b[i] - r[i];
        const double normb = length(b.data(), j.n);
        const double normr = length(r.data(), j.n);
        s.linear = normb > 0.0 ? normr / normb : normr;
        ++s.checks;
        const double slope = dot(b.data(), r.data(), j.n) - dot(b.data(), b.data(), j.n);
        s.linearTime += ms(begin);
        require(normr <= s.eta * normb, "KLU failed the true residual test");
        return {std::move(dx), slope};
    }

public:
    CpuEngine(const Grid& g, const Options& o) : g_(g), o_(o) {}

    void construction(const CSR& j, Step& s) override {
        require(o_.spai(), "fit mode requires SPAI");
        const bool first = !pattern_;
        if (first) {
            const auto begin = Clock::now();
            pattern_ = std::make_unique<Pattern>(g_, j, o_);
            auto c = initial_choice(*pattern_, o_, pending_);
            s.symbolic += ms(begin);
            install(std::move(c), o_.screens(), s);
        } else if (pending_) {
            install(std::move(pending_), false, s);
            mixed_ = o_.selects();
        }
        fits_ = fit(*layout_, j, s);

        if (first && o_.selects()) {
            if (o_.method == "oracle") {
                // The exact marginal gains are for calibration only. Do not
                // expose the full inverse to the first one-hop linear solve.
                const auto begin = Clock::now();
                Choice full(*pattern_, Support::Two);
                Layout all(g_, *pattern_, full.mask, false, o_.separatePQ);
                ++s.layouts;
                s.symbolic += ms(begin);
                fits_.trial = fit(all, j, s).gain;
            }
            const auto begin = Clock::now();
            initial_ = fits_.trial;
            pending_ = std::make_unique<Choice>(choose(*pattern_, fits_, o_));
            s.select += ms(begin);
            if (o_.immediate) {
                install(std::move(pending_), false, s);
                mixed_ = true;
                fits_ = fit(*layout_, j, s);
            }
        }
        stats(*pattern_, *current_, fits_, mixed_, s);
    }

    CSR snapshot() override {
        require(bool(layout_), "no SPAI available");
        return layout_->z;
    }

    void dump(const std::string& path) override {
        if (layout_) dump_tiles(path, g_, *pattern_, *current_, fits_, initial_);
    }

    Correction solve(const CSR& j, const Vec& b, Step& s) override {
        require(j.n == g_.n && b.size() == std::size_t(j.n), "CPU solve dimension mismatch");
        if (o_.method == "klu") return direct(j, b, s);
        CSR diagonal;
        const CSR* z = nullptr;
        if (o_.spai()) {
            construction(j, s);
            z = &layout_->z;
        } else if (o_.method == "ilu") {
            if (!ilu_) {
                const auto begin = Clock::now();
                ilu_ = std::make_unique<Ilu>();
                ilu_->symbolic(g_, j, o_.rcm);
                s.symbolic += ms(begin);
            }
            const auto begin = Clock::now();
            ilu_->factor(j);
            s.fit += ms(begin);
            s.nnz = static_cast<int>(ilu_->lu.val.size());
            s.levels = static_cast<int>(ilu_->low.ptr.size() + ilu_->up.ptr.size() - 2);
        } else if (o_.method == "jacobi" || o_.method == "block") {
            const auto begin = Clock::now();
            diagonal = diagonal_inverse(g_, j, o_.method == "block");
            s.fit += ms(begin);
            s.nnz = static_cast<int>(diagonal.val.size());
            z = &diagonal;
        } else {
            require(o_.method == "none", "unsupported CPU method " + o_.method);
        }
        const auto begin = Clock::now();
        try {
            CpuOps ops(j, b, std::min(o_.restart, o_.limit), z, ilu_.get());
            auto result = gmres(ops, o_, s);
            s.linearTime += ms(begin);
            return result;
        } catch (...) {
            s.linearTime += ms(begin);
            throw;
        }
    }
};

} // namespace

std::unique_ptr<Engine> cpu_engine(const Grid& g, const Options& o) {
    return std::make_unique<CpuEngine>(g, o);
}

} // namespace pf
