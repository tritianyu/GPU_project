#pragma once
#include "options.hpp"
namespace pf {
struct Levels { std::vector<int> ptr, rows; };
struct Ilu {
    CSR lu; // sorted rows in permuted system
    std::vector<int> perm, pos, diag; // perm[new]=old, pos[lu-slot]=J-slot
    Levels low, up;
    void symbolic(const Grid&,const CSR&, bool rcm);
    void factor(const CSR&);
    void apply(const double* x,double* y,double* tmp) const; // tmp length n
};
struct Direct { virtual ~Direct()=default; virtual Vec solve(const CSR&,const Vec&)=0; };
std::unique_ptr<Direct> make_klu();
CSR diagonal_inverse(const Grid&,const CSR&,bool block);
}
