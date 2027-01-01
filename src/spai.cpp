#include "spai.hpp"
#include <lapacke.h>
#include <climits>
#include <exception>
#include <fstream>
#include <iomanip>
#include <tuple>

namespace pf {
namespace {
int sz(size_t n) {
    require(n<=static_cast<size_t>(INT_MAX),"32-bit structural offset overflow");
    return static_cast<int>(n);
}
void unique_sort(Ints& a) {
    std::sort(a.begin(),a.end());
    a.erase(std::unique(a.begin(),a.end()),a.end());
}
Count work(int p,int q) {
    // Keep individual work counts and subsequent sums inside signed 64 bits.
    require(p>=q && q>0 && p<100000,"invalid local dimensions");
    return (6LL*p-2LL*q)*q*q;
}
void add(Count& a,Count x) {
    require(x>=0 && a<=LLONG_MAX-x,"QR counter overflow");
    a+=x;
}
void append_bus(Ints& cols,int b,const Grid& g) {
    for(int u=g.off[b];u<g.off[b+1];++u) cols.push_back(u);
}
void append_rows(Ints& rows,const Pattern& f,const Ints& cols) {
    for(int u:cols) rows.insert(rows.end(),f.row.begin()+f.cp[u],f.row.begin()+f.cp[u+1]);
    unique_sort(rows);
}
// Exploratory cost in reduction stages times active warp groups, not seconds.
// Oversize tasks require a separate calibration, so use only for regular candidates.
double stages(int p,int q,int d) {
    int c=p<=32?1:2, rounds=q;
    for(int t=1;t<=q;++t) rounds+=(q-t+d+c-1)/c;
    return double(rounds)*(p<=32?5:6)*(p<=32?1:4);
}
void check_stream(const std::ofstream& f) {require(bool(f),"could not write diagnostics");}
}
Pattern::Pattern(const Grid& g,const CSR& j,const Options& o) {
    nbus=sz(g.ids.size());
    cp.assign(j.n+1,0); row.resize(j.col.size()); pos.resize(j.col.size());
    for(int c:j.col) ++cp[c+1];
    std::partial_sum(cp.begin(),cp.end(),cp.begin());
    Ints at=cp;
    for(int i=0;i<j.n;++i)
        for(int s=j.ptr[i];s<j.ptr[i+1];++s) {
            int k=at[j.col[s]]++; row[k]=i; pos[k]=s;
        }
    base.resize(nbus); extra.resize(nbus);
    Count sumw=0,sumn=0;
    for(int b=0;b<nbus;++b) {
        auto& a=base[b]; auto& e=extra[b];
        append_bus(a,b,g);
        for(int i:g.adj[b]) append_bus(a,i,g);
        unique_sort(a);
        if(o.method!="one" || o.mode=="shapes" || o.mode=="validate") {
            for(int i:g.adj[b]) for(int k:g.adj[i])
                if(!std::binary_search(a.begin(),a.end(),g.off[k])) append_bus(e,k,g);
            unique_sort(e);
        }
        Ints r; for(int u=g.off[b];u<g.off[b+1];++u) r.push_back(u);
        append_rows(r,*this,a);
        int p=sz(r.size()),q=sz(a.size()),d=g.off[b+1]-g.off[b];
        append_rows(r,*this,e);
        int p2=sz(r.size()),q2=q+sz(e.size());
        Count w=work(p2,q2)-work(p,q),n=Count(d)*(q2-q);
        bool elig=q2>q && p2<=o.pmax && q2<=o.qmax;
        info.push_back({p,q,p2,q2,d,elig,w,n,stages(p2,q2,d)-stages(p,q,d)});
        add(w0,work(p,q)); add(n0,Count(d)*q);
        add(sumw,w); add(sumn,n);
    }
    require(sumw<=LLONG_MAX-w0,"QR total overflow");
    auto budget=[](double fraction, Count base, Count total){
        long double p=static_cast<long double>(fraction)*base;
        return p>=total ? total : static_cast<Count>(std::floor(p));
    };
    bw=budget(o.bw,w0,sumw); bn=budget(o.bn,n0,sumn);
}
Choice::Choice(const Pattern& f,Support support):mask(f.nbus) {
    if(support==Support::One) return;
    for(int b=0;b<f.nbus;++b) {
        const auto& m=f.info[b];
        if(!m.n || (support==Support::Cap64 && !fitsTile(m.p2,m.q2))) continue;
        mask[b]=1; usedW+=m.w; usedN+=m.n;
    }
}
std::unique_ptr<Choice> initial_choice(const Pattern& f,const Options& o,
                                       std::unique_ptr<Choice>& next) {
    // Both backends use exactly the same structural decision. No Jacobian
    // values, trial residuals, numerical cutoffs or global fill budget enter it.
    if(o.method=="cap64") {
        auto fixed=std::make_unique<Choice>(f,Support::Cap64);
        if(!o.delay) return fixed;
        next=std::move(fixed);
    }
    return std::make_unique<Choice>(f,o.method=="two"?Support::Two:Support::One);
}
void Choice::reject(const Pattern& f,const Fits& fit,int j) {
    lambda=fit.trial[j]/f.info[j].w; mu=fit.trial[j]/f.info[j].n;
}
double density(const Meta& a,double l,double g,const Options& o) {
    if(!a.eligible) return 0;
    if(o.method=="cost") return g>0 ? 1./a.w : 0.;
    if(o.method=="mapped") return g/a.mapped;
    return (o.method=="loss"?l:g)/a.w;
}
Choice choose(const Pattern& f,const Fits& fit,const Options& o) {
    Choice c(f); Ints order; Vec s(f.nbus);
    for(int b=0;b<f.nbus;++b) {
        s[b]=density(f.info[b],fit.loss[b],fit.trial[b],o);
        require(std::isfinite(s[b]),"nonfinite score");
        if(s[b]>0) order.push_back(b);
    }
    // Internal indices use the original file order, also used by the stable GPU sort.
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return s[a]>s[b];});
    for(int b:order) {
        auto& m=f.info[b];
        if(c.usedW+m.w>f.bw || c.usedN+m.n>f.bn) { c.reject(f,fit,b); break; }
        c.usedW+=m.w; c.usedN+=m.n; c.mask[b]=1;
    }
    return c;
}
Layout::Layout(const Grid& g,const Pattern& f,const Ints& mask,bool screen,bool separate) {
    z.n=g.n; z.ptr.assign(g.n+1,0);
    // Each bus owns an entire column block. Counting by output row gives its CSR address.
    for(int b=0;b<f.nbus;++b) {
        const Meta& m=f.info[b];
        for(int i:f.base[b]) z.ptr[i+1]+=m.d;
        if(mask[b]) for(int i:f.extra[b]) z.ptr[i+1]+=m.d;
    }
    Count nz=0;
    for(int i=0;i<g.n;++i) {
        nz+=z.ptr[i+1]; require(nz<=INT_MAX,"SPAI CSR size overflow");
        z.ptr[i+1]=static_cast<int>(nz);
    }
    z.col.resize(nz); z.val.resize(nz); slots.reserve(nz);
    Ints dest=z.ptr, local(g.n,-1);
    for(int b=0;b<f.nbus;++b) {
        Ints cols=f.base[b],r;
        int q1=sz(cols.size()),d=f.info[b].d;
        if(mask[b]) cols.insert(cols.end(),f.extra[b].begin(),f.extra[b].end());
        for(int i=0;i<d;++i) r.push_back(g.off[b]+i);
        append_rows(r,f,cols);
        for(int i=0;i<sz(r.size());++i) local[r[i]]=i;
        Tile a{};
        a.p=sz(r.size()); a.q=sz(cols.size()); a.q1=q1;
        a.row=sz(rows.size()); rows.insert(rows.end(),r.begin(),r.end());
        a.gather=sz(entries.size());
        for(int k=0;k<a.q;++k)
            for(int s=f.cp[cols[k]];s<f.cp[cols[k]+1];++s)
                entries.push_back({local[f.row[s]],k,f.pos[s]});
        a.ngather=sz(entries.size())-a.gather;
        a.extra=sz(extra.size());
        if(screen && f.info[b].eligible && !mask[b]) {
            a.count=sz(f.extra[b].size());
            extra.insert(extra.end(),f.extra[b].begin(),f.extra[b].end());
        }
        a.d=separate?1:d;
        for(int t=0;t<d;t+=a.d) {
            a.slot=sz(slots.size()); a.residual=nr;
            nr=sz(size_t(nr)+size_t(a.p)*a.d);
            a.target0=local[g.off[b]+t]; a.target1=a.d==2?local[g.off[b]+1]:-1;
            for(int h=t;h<t+a.d;++h) for(int i:cols) {
                int slot=dest[i]++;
                z.col[slot]=g.off[b]+h; slots.push_back(slot);
            }
            if(!fitsTile(a.p,a.q)) ++oversize;
            tiles.push_back(a);
        }
    }
}

namespace {
// Use Householder reflectors in-place. The old columns must be first, even with split PQ.
struct Fit { Vec x,r; double loss=0,gain=0; };
Fit qr(const Tile& t,const Layout& a,const CSR& j,int q,bool residual) {
    const int p=t.p,d=t.d;
    Vec mat(size_t(p)*q),rhs(size_t(p)*d),tau(q);
    double norm=0;
    for(int k=t.gather;k<t.gather+t.ngather;++k) {
        Entry e=a.entries[k];
        if(e.col<q) {
            double v=j.val[e.csr]; mat[e.row+size_t(e.col)*p]=v; norm+=v*v;
        }
    }
    require(norm>0&&std::isfinite(norm),"zero/nonfinite local matrix");
    rhs[t.target0]=1;
    if(d==2) rhs[t.target1+p]=1;
    auto factor=[&](bool pivot,std::vector<lapack_int>& jp) {
        if(pivot) {
            std::fill(mat.begin(),mat.end(),0.);
            for(int k=t.gather;k<t.gather+t.ngather;++k) {
                Entry e=a.entries[k];
                if(e.col<q) mat[e.row+size_t(e.col)*p]=j.val[e.csr];
            }
            require(LAPACKE_dgeqp3(LAPACK_COL_MAJOR,p,q,mat.data(),p,jp.data(),tau.data())==0,
                    "pivoted QR failed");
        } else {
            require(LAPACKE_dgeqrf(LAPACK_COL_MAJOR,p,q,mat.data(),p,tau.data())==0,"QR failed");
        }
        for(int i=0;i<q;++i)
            if(!(std::abs(mat[size_t(i)*p+i])>1e-12*std::sqrt(norm))) return false;
        return true;
    };
    std::vector<lapack_int> perm(q,0);
    bool pivot=!factor(false,perm);
    if(pivot) require(factor(true,perm),"rank deficient local fit");
    require(LAPACKE_dormqr(LAPACK_COL_MAJOR,'L','T',p,d,q,mat.data(),p,tau.data(),rhs.data(),p)==0,
            "applying Q^T failed");
    Fit f; f.x.resize(size_t(q)*d);
    double tail=0;
    for(int h=0;h<d;++h) for(int i=t.q1;i<p;++i) {
        double v=rhs[i+h*p]; (i<q?f.gain:tail)+=v*v;
    }
    f.loss=tail+f.gain;
    if(pivot && q>t.q1) {
        f.loss=qr(t,a,j,t.q1,false).loss;
        f.gain=std::max(0.,f.loss-tail);
    }
    require(LAPACKE_dtrtrs(LAPACK_COL_MAJOR,'U','N','N',q,d,mat.data(),p,rhs.data(),p)==0,
            "local triangular solve failed");
    for(int h=0;h<d;++h) for(int i=0;i<q;++i) {
        double x=rhs[i+h*p];
        require(std::isfinite(x),"nonfinite inverse entry");
        f.x[(pivot?perm[i]-1:i)+h*q]=x;
        rhs[i+h*p]=0;
    }
    if(residual) {
        require(LAPACKE_dormqr(LAPACK_COL_MAJOR,'L','N',p,d,q,mat.data(),p,tau.data(),rhs.data(),p)==0,
                "recovering residual failed");
        f.r=std::move(rhs);
    }
    return f;
}
}
void local_cpu(int id,Layout& a,const Pattern& f,const CSR& j,Fits& results) {
    auto t=a.tiles[id]; Fit x=qr(t,a,j,t.q,t.count!=0);
    for(int k=0;k<t.q*t.d;++k) a.z.val[a.slots[t.slot+k]]=x.x[k];
    double best[2]={};
    for(int l=0;l<t.count;++l) {
        int col=a.extra[t.extra+l];
        double den=0,dot[2]={};
        auto begin=a.rows.begin()+t.row, end=begin+t.p;
        for(int s=f.cp[col];s<f.cp[col+1];++s) {
            double v=j.val[f.pos[s]]; den+=v*v;
            auto at=std::lower_bound(begin,end,f.row[s]);
            if(at!=end && *at==f.row[s])
                for(int h=0;h<t.d;++h) dot[h]+=v*x.r[(at-begin)+t.p*h];
        }
        require(den>0 && std::isfinite(den),"zero/nonfinite candidate column");
        for(int h=0;h<t.d;++h) best[h]=std::max(best[h],dot[h]*dot[h]/den);
    }
    results.loss[id]=x.loss; results.gain[id]=x.gain; results.trial[id]=best[0]+best[1];
}
void fit_cpu(Layout& a,const Pattern& f,const CSR& j,Fits& r,int threads) {
    if(threads==1) {
        for(int i=0;i<int(a.tiles.size());++i) local_cpu(i,a,f,j,r);
        return;
    }
#ifdef _OPENMP
    std::exception_ptr failure;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<int(a.tiles.size());++i) {
        try {local_cpu(i,a,f,j,r);}
        catch(...) {
            #pragma omp critical(pf_error)
            { if(!failure) failure=std::current_exception(); }
        }
    }
    if(failure) std::rethrow_exception(failure);
#else
    throw std::runtime_error("OpenMP is not enabled");
#endif
}
Fits combine(const Grid& g,const Layout& a,const Fits& r,bool separate) {
    if(!separate) return r;
    Fits out(sz(g.ids.size()));
    for(size_t b=0;b<g.ids.size();++b)
        for(int i=g.off[b];i<g.off[b+1];++i) {
            out.loss[b]+=r.loss[i]; out.trial[b]+=r.trial[i]; out.gain[b]+=r.gain[i];
        }
    (void)a;
    return out;
}
void stats(const Pattern& f,const Choice& c,const Fits& r,bool mixed,Step& s) {
    s.eligible=0; s.nsel=0; s.loss=0; s.gain=0;
    s.work=(f.w0+c.usedW)/3.; s.fill=double(f.n0+c.usedN)/f.n0;
    double sum=0,workbound=c.lambda*f.bw,storagebound=c.mu*f.bn,mw=0,mn=0;
    for(int i=0;i<f.nbus;++i) {
        auto m=f.info[i]; bool chosen=c.mask[i]!=0;
        s.nsel+=chosen; s.loss+=r.loss[i]-r.gain[i]; s.gain+=r.gain[i];
        if(!m.eligible) continue;
        ++s.eligible;
        if(!mixed) continue;  // dual bounds apply only to budgeted selection
        double u=chosen?r.gain[i]:r.loss[i];
        sum+=u; workbound+=std::max(0.,u-c.lambda*m.w);
        storagebound+=std::max(0.,u-c.mu*m.n);
        mw=std::max(mw,u/m.w); mn=std::max(mn,u/m.n);
    }
    if(mixed) {
        require(c.usedW<=f.bw && c.usedN<=f.bn,"pattern exceeds budget");
        s.bound=std::min({sum,workbound,storagebound,f.bw*mw,f.bn*mn});
        s.ratio=s.bound>0?s.gain/s.bound:na;
    }
    s.nnz=sz(f.n0+c.usedN);
}
void dump_tiles(const std::string& path,const Grid& g,const Pattern& f,const Choice& c,
                const Fits& r,const Vec& initial) {
    std::ofstream out(path);
    out<<"bus,d,p1,q1,p2,q2,eligible,w,n,selected,loss1,delta,g0,degree\n"<<std::setprecision(17);
    for(int b=0;b<f.nbus;++b) {
        auto a=f.info[b];
        out<<g.ids[b]<<','<<a.d<<','<<a.p1<<','<<a.q1<<','<<a.p2<<','<<a.q2<<','
           <<a.eligible<<','<<a.w/3.<<','<<a.n<<','<<c.mask[b]<<','<<r.loss[b]<<','
           <<(c.mask[b]?r.gain[b]:na)<<','<<(initial.empty()?na:initial[b])<<','<<g.adj[b].size()<<'\n';
    }
    check_stream(out);
}
void profile_shapes(const Grid& g,const CSR& j,const Options& o,const std::string& path) {
    Pattern f(g,j,o); Choice c(f); Fits r(f.nbus);
    // The omitted loss share needs one initial fit, but never a two-hop fit.
    Layout one(g,f,c.mask,false,false);
    fit_cpu(one,f,j,r,1);
    dump_tiles(path,g,f,c,r,{});
    if(path=="/dev/null") return;
    auto suffix=path.rfind(".tiles.csv");
    std::ofstream out(path.substr(0,suffix)+".caps.csv");
    out<<"pmax,qmax,buses,oversize_base,expandable,eligible,eligible_fraction,excluded_loss_share\n"
       <<std::setprecision(17);
    for(int q:{16,32,64}) {
        int large=0,all=0,allowed=0;
        double omitted=0,loss=0;
        for(int i=0;i<f.nbus;++i) {
            const auto& a=f.info[i];
            large+=!fitsTile(a.p1,a.q1);
            if(a.q1==a.q2) continue;
            ++all; loss+=r.loss[i];
            if(a.p2<=2*q && a.q2<=q) ++allowed;
            else omitted+=r.loss[i];
        }
        out<<2*q<<','<<q<<','<<f.nbus<<','<<large<<','<<all<<','<<allowed<<','
           <<(all?double(allowed)/all:na)<<','<<(loss>0?omitted/loss:na)<<'\n';
    }
    check_stream(out);
}
void validate_patterns(const Grid& g,const CSR& j,const Options& o,const std::string& path) {
    Pattern f(g,j,o);
    Choice base(f),both(f,Support::Two);
    Layout a(g,f,base.mask,true,false),b(g,f,both.mask,false,false);
    Fits l(f.nbus),r(f.nbus);
    fit_cpu(a,f,j,l,1); fit_cpu(b,f,j,r,1);
    auto check=[&](const Layout& z,int bus,double expected) {
        auto t=z.tiles[bus];
        double norm=0;
        for(int h=0;h<t.d;++h) {
            Vec u(j.n);
            int k=g.off[bus]+h;
            u[k]=1;
            // Direct residual using assembled CSR, independent of QR tail bookkeeping.
            for(int row=0;row<j.n;++row) {
                auto p=z.z.col.begin()+z.z.ptr[row],end=z.z.col.begin()+z.z.ptr[row+1];
                auto it=std::lower_bound(p,end,k);
                if(it==end||*it!=k) continue;
                double x=z.z.val[it-z.z.col.begin()];
                for(int s=f.cp[row];s<f.cp[row+1];++s) u[f.row[s]]-=j.val[f.pos[s]]*x;
            }
            norm+=std::inner_product(u.begin(),u.end(),u.begin(),0.);
        }
        require(std::abs(norm-expected)<1e-7*(1+expected),"direct SPAI residual mismatch");
    };
    for(int i=0;i<f.nbus;++i) {
        require(std::abs(l.loss[i]-r.loss[i])<1e-8,"nested QR identity");
        require(l.trial[i]<=r.gain[i]+1e-8 && r.gain[i]<=r.loss[i]+1e-8,"gain bound");
        check(a,i,l.loss[i]); check(b,i,r.loss[i]-r.gain[i]);
    }
    // Replay the proposed selection at the initial operating point. Recount
    // costs and row lengths from graph distances, independently of Layout.
    Options policy=o; policy.method="gain";
    Choice picked=choose(f,l,policy);
    Layout mixed(g,f,picked.mask,false,false);
    Fits m(f.nbus);
    fit_cpu(mixed,f,j,m,1);
    Step step;
    stats(f,picked,m,true,step);
    Count usedW=0,usedN=0;
    double totalGain=0;
    Ints stamp(f.nbus,-1);
    for(int i=0;i<f.nbus;++i) {
        if(picked.mask[i]) {
            require(f.info[i].eligible,"ineligible selected bus");
            usedW+=f.info[i].w; usedN+=f.info[i].n;
            totalGain+=r.gain[i];
        }
        check(mixed,i,l.loss[i]-(picked.mask[i]?r.gain[i]:0.));
        stamp[i]=i;
        int length=f.info[i].d;
        for(int b:g.adj[i]) {stamp[b]=i; length+=f.info[b].d;}
        for(int b:g.adj[i]) for(int k:g.adj[b]) if(stamp[k]!=i) {
            stamp[k]=i;
            if(picked.mask[k]) length+=f.info[k].d;
        }
        for(int u=g.off[i];u<g.off[i+1];++u)
            require(mixed.z.ptr[u+1]-mixed.z.ptr[u]==length,"row-length identity");
    }
    require(picked.usedW==usedW && picked.usedN==usedN && usedW<=f.bw && usedN<=f.bn,
            "incorrect prefix totals");
    require(std::abs(step.gain-totalGain)<1e-7*(1+totalGain) && step.bound+1e-7>=totalGain,
            "inconsistent gain diagnostic");
    dump_tiles(path,g,f,both,r,l.trial);
}
}
