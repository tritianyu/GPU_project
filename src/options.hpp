#pragma once
#include "grid.hpp"
#include "tile.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
namespace pf {
using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
inline void require(bool ok, const std::string& msg) { if (!ok) throw std::runtime_error(msg); }
constexpr double na = std::numeric_limits<double>::quiet_NaN();

struct Options {
    std::string file, method="gain", backend="cpu", mode="solve", out="runs", tag;
    bool flat=true, split=false, overlap=true, exactWidths=false, separatePQ=false;
    bool adaptive=false, rcm=false, immediate=false, delay=false, profile=false, library=false;
    int pmax=maxTileRows,qmax=maxTileCols,nu=4,restart=50,limit=500,outer=20,repeat=1,warmup=0;
    int threads=1;
    double eta=1e-2, tol=1e-8, bw=1, bn=.25;
    bool selects() const { return method=="gain" || method=="loss" || method=="cost"
                                  || method=="oracle" || method=="mapped"; }
    bool spai() const { return selects() || method=="one" || method=="two" || method=="cap64"; }
    bool screens() const { return selects() && method!="loss" && method!="oracle"; }
};

struct Step {
    int layouts=0,oversize=0; // cumulative within this step, including immediate refits
    int k=0,it=0,cycles=0,checks=0,apps=0,back=0,nnz=0,nsel=0,eligible=0,fallback=0,levels=0;
    double f0=na, f1=na, eta=na, linear=na, rhob=na, alpha=na;
    double loss=na, gain=na, bound=na, ratio=na, work=na, fill=na;
    double assembly=0,symbolic=0,fit=0,select=0,apply=0,linearTime=0,hostWait=0,elapsed=0;
    double transfer=0,deviceFit=na,join=na,peak=na,repair=0;
    std::vector<int> lengths;
    Vec cycleResiduals; // true relative residual after each projected update
    bool valid=false;
};
struct Correction { Vec dx; double slope=na; };
struct Engine {
    virtual ~Engine() = default;
    virtual Correction solve(const CSR&,const Vec&,Step&)=0;
    // End of a symbolic selection branch, including speculative last work.
    virtual void join(Step&) {}
    virtual void construction(const CSR&,Step&){ throw std::runtime_error("fit mode requires SPAI"); }
    virtual CSR snapshot(){throw std::runtime_error("no SPAI available");}
    virtual void dump(const std::string&) {}
};
std::unique_ptr<Engine> cpu_engine(const Grid&,const Options&);
#ifdef PF_WITH_CUDA
std::unique_ptr<Engine> gpu_engine(const Grid&,const Options&);
std::string gpu_info();
#endif
} // namespace pf
