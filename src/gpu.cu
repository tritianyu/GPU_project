#include "gmres.hpp"
#include "spai.hpp"
#include "ilu.cuh"
#include "local_api.cuh"
#include "select.cuh"
#include <cublas_v2.h>
#include <cusparse.h>
#include <map>

namespace pf {
namespace {
void check(cudaError_t v) {
    if(v!=cudaSuccess) throw std::runtime_error(std::string("CUDA: ")+cudaGetErrorString(v));
}
void check(cublasStatus_t v) {
    if(v!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS error "+std::to_string(int(v)));
}
void check(cusparseStatus_t v) {
    if(v!=CUSPARSE_STATUS_SUCCESS) throw std::runtime_error("cuSPARSE error "+std::to_string(int(v)));
}
struct Stream {
    cudaStream_t s=nullptr;
    Stream(){check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}
    ~Stream(){cudaStreamDestroy(s);}
    operator cudaStream_t()const{return s;}
    void wait() const {check(cudaStreamSynchronize(s));}
};
struct Event {
    cudaEvent_t e=nullptr;
    Event(){check(cudaEventCreate(&e));}
    ~Event(){cudaEventDestroy(e);}
    void mark(cudaStream_t s){check(cudaEventRecord(e,s));}
    double since(const Event& begin)const{
        float t=0; check(cudaEventElapsedTime(&t,begin.e,e)); return t;
    }
};
struct Handles {
    cublasHandle_t bl=nullptr;
    cusparseHandle_t sp=nullptr;
    explicit Handles(cudaStream_t s) {
        check(cublasCreate(&bl));
        try {
            check(cublasSetStream(bl,s)); check(cusparseCreate(&sp));
            check(cusparseSetStream(sp,s));
        } catch(...) { if(sp) cusparseDestroy(sp); cublasDestroy(bl); throw; }
    }
    ~Handles(){cusparseDestroy(sp); cublasDestroy(bl);}
};
template<class T> struct Dev {
    T* p=nullptr;
    size_t size=0;
    Dev()=default;
    Dev(const Dev&)=delete;
    Dev& operator=(const Dev&)=delete;
    ~Dev(){if(p) cudaFree(p);}
    void alloc(size_t n) {
        if(size==n) return;
        if(p) check(cudaFree(p));
        p=nullptr; size=0;
        if(n) check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));
        size=n;
    }
    void put(const std::vector<T>& v,cudaStream_t s) {
        alloc(v.size());
        if(size) check(cudaMemcpyAsync(p,v.data(),size*sizeof(T),cudaMemcpyHostToDevice,s));
    }
    void get(std::vector<T>& v,cudaStream_t s) const {
        v.resize(size);
        if(size) check(cudaMemcpyAsync(v.data(),p,size*sizeof(T),cudaMemcpyDeviceToHost,s));
    }
};
struct Matrix {
    Dev<int> ptr,col,ids;
    Dev<double> val;
    int n=0;
    struct Group {int width,offset,count;};
    std::vector<Group> groups;
    void init(const CSR& a,const Stream& s,int nu=0) {
        n=a.n; ptr.put(a.ptr,s); col.put(a.col,s); val.alloc(a.val.size());
        if(!nu) return;
        std::map<int,Ints> buckets;
        for(int i=0;i<n;++i) {
            int g=1;
            while(g<32 && 1LL*g*nu<a.ptr[i+1]-a.ptr[i]) g*=2;
            buckets[g].push_back(i);
        }
        Ints order;
        for(auto& k:buckets) {
            groups.push_back({k.first,int(order.size()),int(k.second.size())});
            order.insert(order.end(),k.second.begin(),k.second.end());
        }
        ids.put(order,s); s.wait();
    }
    void product(const double* x,double* y,cudaStream_t s) const {
        if(groups.empty()) launch_rows(ptr.p,col.p,val.p,x,y,nullptr,n,4,s);
        for(auto k:groups) launch_rows(ptr.p,col.p,val.p,x,y,ids.p+k.offset,k.count,k.width,s);
        check(cudaGetLastError());
    }
};
struct LibraryProduct {
    cusparseSpMatDescr_t A=nullptr;
    cusparseDnVecDescr_t x=nullptr,y=nullptr;
    Dev<unsigned char> work;
    const double one=1,zero=0;
    ~LibraryProduct(){
        if(A) cusparseDestroySpMat(A);
        if(x) cusparseDestroyDnVec(x);
        if(y) cusparseDestroyDnVec(y);
    }
    void init(cusparseHandle_t h,Matrix& a,double* in,double* out) {
        check(cusparseCreateCsr(&A,a.n,a.n,a.val.size,a.ptr.p,a.col.p,a.val.p,
              CUSPARSE_INDEX_32I,CUSPARSE_INDEX_32I,CUSPARSE_INDEX_BASE_ZERO,CUDA_R_64F));
        check(cusparseCreateDnVec(&x,a.n,in,CUDA_R_64F));
        check(cusparseCreateDnVec(&y,a.n,out,CUDA_R_64F));
        size_t bytes=0;
        check(cusparseSpMV_bufferSize(h,CUSPARSE_OPERATION_NON_TRANSPOSE,&one,A,x,&zero,y,
                                     CUDA_R_64F,CUSPARSE_SPMV_ALG_DEFAULT,&bytes));
        work.alloc(bytes);
    }
    void apply(cusparseHandle_t h,double* in,double* out) {
        check(cusparseDnVecSetValues(x,in)); check(cusparseDnVecSetValues(y,out));
        check(cusparseSpMV(h,CUSPARSE_OPERATION_NON_TRANSPOSE,&one,A,x,&zero,y,
                           CUDA_R_64F,CUSPARSE_SPMV_ALG_DEFAULT,work.p));
    }
};

struct Batch {
    Layout host;
    Matrix z;
    Dev<Tile> tiles;
    Dev<Entry> entries;
    Dev<int> rows,slots,extra,ids,flags,cp,crow,cpos;
    Dev<double> loss,gain,trial,residual;
    Ints initial;
    struct Group {int P,Q,start,n;};
    std::vector<Group> groups;
    Fits raw;
    bool screen;
    Batch(const Grid& g,const Pattern& f,const Choice& c,bool selecting,const Options& o,const Stream& s)
        :host(g,f,c.mask,selecting && o.screens(),o.separatePQ),initial(host.tiles.size()),
         raw(host.tiles.size()),screen(selecting && o.screens()) {
        z.init(host.z,s,o.library?0:o.nu);
        tiles.put(host.tiles,s); rows.put(host.rows,s); entries.put(host.entries,s);
        slots.put(host.slots,s); extra.put(host.extra,s);
        auto n=host.tiles.size();
        loss.alloc(n); gain.alloc(n); flags.alloc(n);
        if(selecting) trial.alloc(n);
        if(screen) {
            cp.put(f.cp,s); crow.put(f.row,s); cpos.put(f.pos,s);
            if(o.split) residual.alloc(host.nr);
        }
        std::map<std::pair<int,int>,Ints> buckets;
        for(int i=0;i<int(n);++i) {
            Tile t=host.tiles[i];
            if(!fitsTile(t.p,t.q)) {initial[i]=1; continue;}
            buckets[{t.p<=32?32:64,o.exactWidths?t.q:8*((t.q+7)/8)}].push_back(i);
        }
        Ints order;
        for(auto& k:buckets) {
            groups.push_back({k.first.first,8*((k.first.second+7)/8),int(order.size()),int(k.second.size())});
            order.insert(order.end(),k.second.begin(),k.second.end());
        }
        ids.put(order,s); s.wait();
    }
    LocalData view(const double* j) {
        return {tiles.p,rows.p,entries.p,slots.p,j,extra.p,cp.p,crow.p,cpos.p,
                z.val.p,loss.p,gain.p,trial.p,flags.p,residual.p};
    }
    void fit(const double* dj,const CSR& j,const Pattern& f,const Options& o,
             const Stream& s,Step& step) {
        step.oversize+=host.oversize;
        flags.put(initial,s);
        std::unique_ptr<Event> before,after;
        if(o.profile) {
            before=std::make_unique<Event>(); after=std::make_unique<Event>();
            before->mark(s);
        }
        int mode=!screen?0:o.split?2:1;
        for(auto q:groups) launch_fit(view(dj),ids.p+q.start,q.n,q.P,q.Q,mode,s);
        check(cudaGetLastError());
        if(after) after->mark(s);
        Ints bad; flags.get(bad,s); loss.get(raw.loss,s); gain.get(raw.gain,s);
        if(trial.p) trial.get(raw.trial,s);
        s.wait();
        if(o.profile) step.deviceFit=(std::isnan(step.deviceFit)?0:step.deviceFit)+after->since(*before);
        if(std::find(bad.begin(),bad.end(),1)==bad.end()) return;
        auto repair=Clock::now();
        // A slow path is charged in full, including copies. Bad slots are
        // overwritten before either stream sees the inverse or its scores.
        z.val.get(host.z.val,s); s.wait();
        for(int i=0;i<int(bad.size());++i) if(bad[i]) {
            local_cpu(i,host,f,j,raw);
            ++step.fallback;
        }
        z.val.put(host.z.val,s); loss.put(raw.loss,s); gain.put(raw.gain,s);
        if(trial.p) trial.put(raw.trial,s);
        s.wait();
        step.repair+=ms(repair);
    }
};
struct Interval {Event a,b;};
// Fixed supports need no selection stream, sort workspace or fork/join events.
struct Selection {
    Stream stream;
    Event fork,done,joined;
    std::unique_ptr<DeviceSelector,decltype(&drop_selector)> selector;
    Selection(const Pattern& f,const Options& o):selector(new_selector(f,o,stream),drop_selector) {}
};
struct GPU final:Engine {
    const Grid& g;
    Options o;
    int n;
    Stream stream;
    Handles h;
    Matrix J,diagonal;
    std::unique_ptr<Pattern> f;
    std::unique_ptr<Choice> current,next;
    std::unique_ptr<Batch> batch;
    std::unique_ptr<LibraryProduct> lib;
    std::unique_ptr<GpuIlu,decltype(&drop_ilu)> ilu{nullptr,drop_ilu};
    std::unique_ptr<Selection> selection;
    Fits scores;
    Vec initialTrial;
    bool pending=false,mixed=false,window=false;
    int levels=0;
    std::vector<std::unique_ptr<Interval>> events;
    Dev<double> rhs,dx,r,V,tmp,scratch,col,second;
    double bnorm=0,slope=na;
    const double one=1,negative=-1,zero=0;
    size_t free0=0;

    GPU(const Grid& grid,const Options& opts):g(grid),o(opts),n(grid.n),h(stream) {
        size_t total; check(cudaMemGetInfo(&free0,&total));
        if(o.mode!="fit") {
            int m=std::min(o.restart,o.limit);
            rhs.alloc(n); dx.alloc(n); r.alloc(n); tmp.alloc(n); scratch.alloc(n);
            V.alloc(size_t(n)*(m+1)); col.alloc(m+4); second.alloc(m+1);
        }
    }
    ~GPU() override {
        cudaStreamSynchronize(stream);
        if(selection) cudaStreamSynchronize(selection->stream);
    }
    void system(const CSR& j,Step& s) {
        if(!J.n) {
            auto t=Clock::now();
            J.init(j,stream); stream.wait(); s.symbolic+=ms(t);
        }
        auto t=Clock::now(); J.val.put(j.val,stream); stream.wait(); s.transfer+=ms(t);
    }
    void construct_batch(Step& s) {
        auto t=Clock::now();
        lib.reset(); batch.reset();
        batch=std::make_unique<Batch>(g,*f,*current,o.selects() && !mixed,o,stream);
        ++s.layouts;
        if(o.library && o.mode!="fit") {
            lib=std::make_unique<LibraryProduct>(); lib->init(h.sp,batch->z,V.p,tmp.p);
        }
        s.symbolic+=ms(t);
    }
    void factor(const CSR& j,Step& s) {
        auto t=Clock::now();
        batch->fit(J.val.p,j,*f,o,stream,s);
        scores=combine(g,batch->host,batch->raw,o.separatePQ);
        s.fit+=ms(t);
        stats(*f,*current,scores,mixed,s);
    }
    void begin_selection() {
        auto& a=*batch;
        auto& branch=*selection;
        branch.fork.mark(stream); window=true;
        check(cudaStreamWaitEvent(branch.stream,branch.fork.e,0));
        if(a.screen && o.split) launch_screen(a.view(J.val.p),int(a.host.tiles.size()),branch.stream);
        check(cudaGetLastError());
        start_selection(branch.selector.get(),a.loss.p,a.trial.p);
        branch.done.mark(branch.stream); pending=true;
    }
    void finish(Step& s) {
        if(!pending) return;
        auto& branch=*selection;
        next=std::make_unique<Choice>(finish_selection(branch.selector.get(),*f));
        branch.stream.wait();
        s.select=branch.done.since(branch.fork);
        if(o.split && batch->screen) {
            Ints bad;
            batch->flags.get(bad,branch.stream);
            batch->trial.get(batch->raw.trial,branch.stream); branch.stream.wait();
            require(std::count(bad.begin(),bad.end(),1)==s.fallback,"nonfinite split screen");
            scores=combine(g,batch->host,batch->raw,o.separatePQ);
        }
        initialTrial=scores.trial;
        pending=false;
    }
    void join(Step& s) override {
        if(window) {
            auto& branch=*selection;
            check(cudaStreamWaitEvent(stream,branch.done.e,0)); branch.joined.mark(stream);
            finish(s); stream.wait();
            s.join=branch.joined.since(branch.fork); window=false;
            // Charge the same selection teardown to both dynamic schedules.
            auto t=Clock::now();
            selection.reset();
            s.symbolic+=ms(t);
        } else stream.wait();
        if(o.profile) {
            for(auto& e:events) s.apply+=e->b.since(e->a);
            events.clear();
            size_t avail,total; check(cudaMemGetInfo(&avail,&total));
            s.peak=double(free0-std::min(free0,avail));
        } else {s.apply=na; s.peak=na;}
    }
    void construction(const CSR& j,Step& s) override {
        require(o.spai() && !window,"SPAI construction requires completed selection");
        system(j,s);
        if(!f) {
            auto t=Clock::now();
            f=std::make_unique<Pattern>(g,j,o);
            current=initial_choice(*f,o,next);
            if(o.selects()) selection=std::make_unique<Selection>(*f,o);
            s.symbolic+=ms(t);
            construct_batch(s);
        } else if(next) {
            current=std::move(next); mixed=o.selects(); construct_batch(s);
        }
        factor(j,s);
        if(!mixed && o.selects()) {
            begin_selection();
            if(!o.overlap || o.immediate) finish(s);
            if(o.immediate) {
                current=std::move(next); mixed=true; construct_batch(s); factor(j,s);
            }
        }
    }
    CSR snapshot() override {
        require(bool(batch),"no SPAI available");
        batch->z.val.get(batch->host.z.val,stream); stream.wait();
        return batch->host.z;
    }
    void dump(const std::string& path) override {
        if(!batch) return;
        dump_tiles(path,g,*f,*current,scores,initialTrial);
    }
    void prepare_control(const CSR& j,Step& s) {
        system(j,s);
        if(o.method=="none") return;
        auto t=Clock::now();
        if(o.method=="ilu") {
            if(!ilu) {
                Ilu structure; structure.symbolic(g,j,o.rcm);
                levels=int(structure.low.ptr.size()+structure.up.ptr.size())-2;
                ilu.reset(new_ilu(structure,stream)); stream.wait();
                s.symbolic+=ms(t); t=Clock::now();
            }
            s.levels=levels; s.nnz=int(j.val.size()); factor_ilu(ilu.get(),J.val.p);
        } else {
            auto a=diagonal_inverse(g,j,o.method=="block");
            if(!diagonal.n) diagonal.init(a,stream,o.nu);
            diagonal.val.put(a.val,stream); stream.wait(); s.nnz=int(a.val.size());
        }
        s.fit+=ms(t);
    }
    Correction solve(const CSR& j,const Vec& b,Step& s) override {
        auto t=Clock::now(); rhs.put(b,stream); stream.wait(); s.transfer+=ms(t);
        if(o.spai()) construction(j,s); else prepare_control(j,s);
        t=Clock::now();
        try {auto result=gmres(*this,o,s); s.linearTime=ms(t); return result;}
        catch(...) {s.linearTime=ms(t); throw;}
    }
    void copy(const double* x,double* y) {
        check(cudaMemcpyAsync(y,x,n*sizeof(double),cudaMemcpyDeviceToDevice,stream));
    }
    void apply(double* x,double* y,Step& s) {
        if(o.method=="none") {copy(x,y); return;}
        if(o.profile) {
            events.push_back(std::make_unique<Interval>());
            events.back()->a.mark(stream);
        }
        if(ilu) apply_ilu(ilu.get(),x,y);
        else if(lib) lib->apply(h.sp,x,y);
        else (batch?batch->z:diagonal).product(x,y,stream);
        ++s.apps;
        if(o.profile) events.back()->b.mark(stream);
    }
    double reset() {
        copy(rhs.p,r.p); check(cudaMemsetAsync(dx.p,0,n*sizeof(double),stream));
        check(cublasDnrm2(h.bl,n,rhs.p,1,&bnorm)); return bnorm;
    }
    void normalize(double* w,double beta) {
        double scale=1/beta; check(cublasDscal(h.bl,n,&scale,w,1));
    }
    void start(double beta){copy(r.p,V.p); normalize(V.p,beta);}
    void basis(cublasOperation_t op,int m,const double* in,double* out,bool subtract=false) {
        check(cublasDgemv(h.bl,op,n,m,subtract?&negative:&one,V.p,n,in,1,
                          subtract?&one:&zero,out,1));
    }
    void norm_device(double* w,double* out) {
        check(cublasSetPointerMode(h.bl,CUBLAS_POINTER_MODE_DEVICE));
        check(cublasDnrm2(h.bl,n,w,1,out));
        check(cublasSetPointerMode(h.bl,CUBLAS_POINTER_MODE_HOST));
    }
    bool column(int i,double* out,Step& s) {
        int m=i+1;
        double* v=V.p+size_t(i)*n; double* w=v+n;
        apply(v,tmp.p,s); J.product(tmp.p,w,stream);
        norm_device(w,col.p+m+1);
        if(!s.it) {
            copy(w,scratch.p); check(cublasDaxpy(h.bl,n,&negative,v,1,scratch.p,1));
            norm_device(scratch.p,col.p+m+2);
        }
        basis(CUBLAS_OP_T,m,w,col.p); basis(CUBLAS_OP_N,m,col.p,w,true);
        basis(CUBLAS_OP_T,m,w,second.p); basis(CUBLAS_OP_N,m,second.p,w,true);
        check(cublasDaxpy(h.bl,m,&one,second.p,1,col.p,1));
        norm_device(w,col.p+m);
        Vec hv(m+2+int(!s.it));
        auto t=Clock::now();
        check(cudaMemcpyAsync(hv.data(),col.p,hv.size()*sizeof(double),cudaMemcpyDeviceToHost,stream));
        stream.wait(); s.hostWait+=ms(t);
        std::copy_n(hv.begin(),m+1,out);
        if(!s.it) s.rhob=hv[m+2];
        require(std::isfinite(hv[m+1])&&std::isfinite(hv[m]),"nonfinite Arnoldi vector");
        bool stop=hv[m]<=1e-12*hv[m+1];
        if(!stop) normalize(w,hv[m]);
        return stop;
    }
    double update(const Vec& y,Step& s) {
        check(cudaMemcpyAsync(col.p,y.data(),y.size()*sizeof(double),cudaMemcpyHostToDevice,stream));
        basis(CUBLAS_OP_N,int(y.size()),col.p,scratch.p);
        apply(scratch.p,tmp.p,s);
        check(cublasDaxpy(h.bl,n,&one,tmp.p,1,dx.p,1));
        J.product(dx.p,tmp.p,stream); copy(rhs.p,r.p);
        check(cublasDaxpy(h.bl,n,&negative,tmp.p,1,r.p,1));
        norm_device(r.p,col.p);
        check(cublasSetPointerMode(h.bl,CUBLAS_POINTER_MODE_DEVICE));
        check(cublasDdot(h.bl,n,rhs.p,1,r.p,1,col.p+1));
        check(cublasSetPointerMode(h.bl,CUBLAS_POINTER_MODE_HOST));
        double pair[2];
        check(cudaMemcpyAsync(pair,col.p,sizeof(pair),cudaMemcpyDeviceToHost,stream)); stream.wait();
        slope=pair[1]-bnorm*bnorm;
        return pair[0];
    }
    Correction result() {
        Vec x; dx.get(x,stream); stream.wait(); return {std::move(x),slope};
    }
};
} // namespace
std::unique_ptr<Engine> gpu_engine(const Grid& g,const Options& o) {
    return std::make_unique<GPU>(g,o);
}
} // namespace pf
