#pragma once
#include "options.hpp"

namespace pf {
// Fixed right preconditioner throughout one solve. The host owns the small
// Hessenberg QR. Ops owns the long vectors on the chosen processor.
template<class Ops>
Correction gmres(Ops& a,const Options& o,Step& s) {
    const int m=std::min(o.restart,o.limit);
    const double bnorm=a.reset();
    require(std::isfinite(bnorm)&&bnorm>0,"invalid right-hand side");
    double beta=bnorm;
    s.linear=1;
    Vec H(size_t(m+1)*m),g(m+1),c(m),sn(m);
    while(s.it<o.limit) {
        ++s.cycles;
        s.lengths.push_back(0);
        a.start(beta);
        std::fill(g.begin(),g.end(),0.);
        g[0]=beta;
        for(int i=0;i<m;++i) {
            double* h=H.data()+size_t(i)*(m+1);
            std::fill_n(h,i+2,0.);
            const bool stop=a.column(i,h,s);
            ++s.it;
            ++s.lengths.back();
            for(int k=0;k<i;++k) {
                double old=h[k];
                h[k]=c[k]*old+sn[k]*h[k+1];
                h[k+1]=-sn[k]*old+c[k]*h[k+1];
            }
            const double r=std::hypot(h[i],h[i+1]);
            require(std::isfinite(r)&&r>0,"singular/nonfinite Hessenberg column");
            c[i]=h[i]/r; sn[i]=h[i+1]/r; h[i]=r; h[i+1]=0;
            g[i+1]=-sn[i]*g[i]; g[i]*=c[i];
            if(!stop && i+1<m && s.it<o.limit && std::abs(g[i+1])>s.eta*bnorm)
                continue;
            Vec y(g.begin(),g.begin()+i+1);
            for(int k=i;k>=0;--k) {
                const double* col=H.data()+size_t(k)*(m+1);
                y[k]/=col[k];
                require(std::isfinite(y[k]),"nonfinite projected correction");
                for(int l=0;l<k;++l) y[l]-=col[l]*y[k];
            }
            ++s.checks;
            beta=a.update(y,s);
            s.linear=beta/bnorm;
            s.cycleResiduals.push_back(s.linear);
            require(std::isfinite(s.linear),"nonfinite true residual");
            if(s.linear<=s.eta) return a.result();
            require(!stop,"Arnoldi breakdown before true residual passed");
            break;  // restart with the recomputed residual
        }
    }
    throw std::runtime_error("GMRES iteration limit");
}
} // namespace pf
