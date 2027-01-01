#pragma once
#include "options.hpp"
#include "tile.hpp"
#include <cstdint>

namespace pf {
using Ints=std::vector<int>;
using Count=long long;
struct Meta {
    int p1,q1,p2,q2,d;
    bool eligible;
    Count w,n; // QR units are thirds of a flop
    double mapped;
};
struct Pattern {
    Ints cp,row,pos; // structural CSC view of J, referencing CSR
    std::vector<Ints> base,extra;
    std::vector<Meta> info;
    Count w0=0,n0=0,bw=0,bn=0;
    int nbus=0;
    Pattern(const Grid&, const CSR&, const Options&);
};
struct Layout {
    CSR z;
    std::vector<Tile> tiles;
    Ints rows, slots, extra;
    std::vector<Entry> entries;
    int nr=0,oversize=0;
    Layout(const Grid&,const Pattern&,const Ints& mask,bool screen,bool separatePQ);
};
struct Fits {
    Vec loss, gain, trial;
    explicit Fits(int n=0):loss(n),gain(n),trial(n){}
};
enum class Support { One, Two, Cap64 };
struct Choice {
    Ints mask;
    double lambda=0,mu=0;
    Count usedW=0,usedN=0;
    explicit Choice(const Pattern&,Support support=Support::One);
    void reject(const Pattern&,const Fits&,int j);
};
// Static delayed mode fixes the second mask now, before fitting the first Jacobian.
std::unique_ptr<Choice> initial_choice(const Pattern&,const Options&,std::unique_ptr<Choice>& next);
double density(const Meta&,double loss,double trial,const Options&);
Choice choose(const Pattern&,const Fits&,const Options&);
void local_cpu(int id, Layout&,const Pattern&,const CSR&,Fits&);
void fit_cpu(Layout&,const Pattern&,const CSR&,Fits&,int threads);
Fits combine(const Grid&, const Layout&,const Fits&, bool separatePQ);
void stats(const Pattern&,const Choice&,const Fits&,bool mixed,Step&);
void dump_tiles(const std::string&,const Grid&,const Pattern&,const Choice&,const Fits&,const Vec&);
void profile_shapes(const Grid&,const CSR&,const Options&,const std::string&);
void validate_patterns(const Grid&,const CSR&,const Options&,const std::string&);
} // namespace pf
