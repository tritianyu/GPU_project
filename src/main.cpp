#include "spai.hpp"
#include "checks.hpp"
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace pf {
namespace fs=std::filesystem;
namespace {
const char* help=R"(pfbench --case data/case118.m [options]
  --backend cpu|gpu                       default cpu
  --method cap64|gain|mapped|loss|cost|one|two|oracle|none|jacobi|block|ilu|klu
  --delay (cap64 only: use one hop on the first system)
  --mode solve|linear|fit|validate|switch|shapes
  --tag NAME --out runs --warmup 0 --repeat 1
  --restart 50 --limit 500 --outer 20 --eta 0.01 --tol 1e-8 --adaptive --case-start
  --bw 1 --bn 0.25 --pmax 64 --qmax 32 --immediate --separate-pq
  --threads 1 (CPU fit) --rcm (ILU) --profile
  --split --serial --exact-widths --nu 4 --library (CUDA)
)";
Options parse(int argc,char** argv) {
    Options o;
    for(int i=1;i<argc;++i) {
        const std::string k=argv[i];
        auto arg=[&](){require(++i<argc,"missing argument to "+k);return std::string(argv[i]);};
        auto integer=[&](){
            auto str=arg(); size_t end; int v=std::stoi(str,&end);
            require(end==str.size() && v>=0 && v<100000000,"invalid "+k);
            return v;
        };
        auto real=[&](){
            auto str=arg(); size_t end; double v=std::stod(str,&end);
            require(end==str.size()&&std::isfinite(v),"invalid "+k);return v;
        };
        if(k=="--case") o.file=arg();
        else if(k=="--method") o.method=arg();
        else if(k=="--backend") o.backend=arg();
        else if(k=="--mode") o.mode=arg();
        else if(k=="--out") o.out=arg();
        else if(k=="--tag") o.tag=arg();
        else if(k=="--repeat") o.repeat=integer();
        else if(k=="--warmup") o.warmup=integer();
        else if(k=="--restart") o.restart=integer();
        else if(k=="--limit") o.limit=integer();
        else if(k=="--outer") o.outer=integer();
        else if(k=="--threads") o.threads=integer();
        else if(k=="--pmax") o.pmax=integer();
        else if(k=="--qmax") o.qmax=integer();
        else if(k=="--nu") o.nu=integer();
        else if(k=="--eta") o.eta=real();
        else if(k=="--tol") o.tol=real();
        else if(k=="--bw") o.bw=real();
        else if(k=="--bn") o.bn=real();
        else if(k=="--case-start") o.flat=false;
        else if(k=="--adaptive") o.adaptive=true;
        else if(k=="--split") o.split=true;
        else if(k=="--serial") o.overlap=false;
        else if(k=="--exact-widths") o.exactWidths=true;
        else if(k=="--separate-pq") o.separatePQ=true;
        else if(k=="--immediate") o.immediate=true;
        else if(k=="--delay") o.delay=true;
        else if(k=="--rcm") o.rcm=true;
        else if(k=="--profile") o.profile=true;
        else if(k=="--library") o.library=true;
        else throw std::runtime_error("unknown flag "+k);
    }
    require(!o.file.empty(),"missing --case");
    require(o.backend=="cpu"||o.backend=="gpu","unknown backend");
    require(o.spai()||o.method=="jacobi"||o.method=="block"||o.method=="ilu"||
            o.method=="none"||o.method=="klu","unknown method");
    bool check=o.mode=="shapes"||o.mode=="switch"||o.mode=="validate";
    require(check||o.mode=="fit"||o.mode=="linear"||o.mode=="solve","unknown mode");
    require(o.mode!="fit"||o.spai(),"fit requires SPAI");
    require(o.backend=="cpu"||(!check && o.method!="oracle" && o.method!="klu" && o.threads==1),
            "checks, oracle, KLU and OpenMP require CPU");
    require(o.backend=="gpu"||(!o.split&&o.overlap&&!o.exactWidths&&!o.library),
            "split, serial, exact widths and library require GPU");
    require(!o.split||o.screens(),"split requires a screening method");
    require(!o.immediate||o.selects(),"immediate requires selection");
    require(!o.delay||o.method=="cap64","--delay is only for static cap64");
    require(o.method!="cap64"||(o.pmax==maxTileRows&&o.qmax==maxTileCols),
            "cap64 uses the fixed CUDA tile limits 64 x 32");
    require(!o.rcm||o.method=="ilu","rcm requires ILU");
    require(!o.library||o.spai(),"library requires SPAI");
    require(o.repeat&&o.threads&&o.restart&&o.limit&&o.outer&&o.nu&&o.pmax&&o.qmax,
            "positive repetition count, dimensions and limits required");
    require(o.eta>0&&o.eta<1&&o.tol>0&&o.bw>=0&&o.bn>=0,"invalid tolerances or budgets");
    if(o.tag.empty()) o.tag=fs::path(o.file).stem().string()+"_"+o.backend+"_"+o.method+
        (o.delay?"_delayed_":"_")+o.mode;
    for(unsigned char c:o.tag) require(std::isalnum(c)||c=='_'||c=='-'||c=='.',"invalid tag");
    return o;
}
std::unique_ptr<Engine> make_engine(const Grid& g,const Options& o) {
    if(o.backend=="cpu") return cpu_engine(g,o);
#ifdef PF_WITH_CUDA
    return gpu_engine(g,o);
#else
    throw std::runtime_error("built without CUDA");
#endif
}
double maxnorm(const Vec& v) {
    double a=0;
    for(double x:v) {
        require(std::isfinite(x),"nonfinite mismatch");
        a=std::max(a,std::abs(x));
    }
    return a;
}
double square(const Vec& v){return std::inner_product(v.begin(),v.end(),v.begin(),0.);}
struct Trial {
    std::vector<Step> steps;
    Vec x;
    double finalMismatch=na,total=0;
    int accepted=0;
    std::string failure;
};
void dump_inverse(const CSR& a,const std::string& path) {
    std::ofstream out(path);
    out<<"row,col,value\n"<<std::setprecision(17);
    for(int i=0;i<a.n;++i)
        for(int p=a.ptr[i];p<a.ptr[i+1];++p) out<<i<<','<<a.col[p]<<','<<a.val[p]<<'\n';
    require(bool(out),"error writing inverse");
}

Trial execute(const Grid& g,const Options& o,const std::string& prefix,bool save) {
    Trial t;
    std::unique_ptr<Engine> engine;
    auto tic=Clock::now(),tick=tic;
    try {
        t.x=g.start(o.flat);
        Vec F=g.mismatch(t.x);
        t.finalMismatch=maxnorm(F);
        const double initial=std::sqrt(square(F));
        if(o.mode=="shapes"||o.mode=="validate"||o.mode=="switch") {
            if(o.mode=="switch") check_switch(g,o);
            else {
                auto j=g.jacobian(t.x);
                auto path=save?prefix+".tiles.csv":"/dev/null";
                if(o.mode=="validate") {check_model(g,o); validate_patterns(g,j,o,path);}
                else profile_shapes(g,j,o,path);
            }
        } else while(true) {
            if(o.mode=="solve" && t.finalMismatch<=o.tol) break;
            require(t.accepted<o.outer,"Newton iteration limit");
            tick=Clock::now();
            auto& s=t.steps.emplace_back();
            s.k=t.accepted; s.f0=t.finalMismatch;
            const double n2=square(F);
            require(std::isfinite(n2)&&(n2>0 || o.mode=="fit"),"invalid starting residual");
            s.eta=(o.adaptive&&initial>0)?std::min(.01,std::sqrt(n2)/initial):o.eta;
            auto j=g.jacobian(t.x);
            Vec rhs=F; for(auto& x:rhs) x=-x;
            s.assembly=ms(tick);
            if(!engine) engine=make_engine(g,o);
            if(o.mode=="fit") {
                engine->construction(j,s); engine->join(s); s.valid=true; s.elapsed=ms(tick); break;
            }
            Correction d;
            try { d=engine->solve(j,rhs,s); }
            catch(...) {
                try {engine->join(s);} catch(...) {}
                throw;
            }
            engine->join(s);
            require(s.linear<=s.eta && d.slope<0 && std::isfinite(d.slope),"invalid linear correction");
            if(o.mode=="linear") {s.valid=true; s.elapsed=ms(tick); break;}
            Vec x(g.n);
            for(s.back=0;s.back<=12;++s.back) {
                s.alpha=std::ldexp(1.,-s.back);
                for(int i=0;i<g.n;++i) x[i]=t.x[i]+s.alpha*d.dx[i];
                if(!g.positive(x)) continue;
                Vec f=g.mismatch(x);
                const double trial=square(f);
                if(std::isfinite(trial)&&trial<=n2+2e-4*s.alpha*d.slope) {
                    s.f1=maxnorm(f); F.swap(f); t.x.swap(x); t.finalMismatch=s.f1;
                    ++t.accepted; s.valid=true; break;
                }
            }
            if(!s.valid) {s.back=12; throw std::runtime_error("line search exhausted");}
            s.elapsed=ms(tick);
        }
    } catch(const std::exception& e) {
        t.failure=e.what();
        if(!t.steps.empty()&&!t.steps.back().valid) t.steps.back().elapsed=ms(tick);
    }
    t.total=ms(tic);
    if(save && t.failure.empty() && engine && o.profile && o.spai() && !t.steps.empty()) {
        engine->dump(prefix+".tiles.csv");
        dump_inverse(engine->snapshot(),prefix+".inverse.csv");
    }
    return t;
}
struct Writer {
    std::ofstream summary,steps,state;
    explicit Writer(const std::string& p):summary(p+".csv"),steps(p+".steps.csv"),state(p+".state.csv") {
        summary<<std::setprecision(17)<<"case,backend,method,tag,mode,run,status,total_ms,newton,gmres,setup_ms,apply_ms,applications,final_mismatch,reason,restart,limit,n\n";
        steps<<std::setprecision(17)<<"run,k,valid,before,after,eta,linear_rel,rho_b,alpha,halvings,gmres,cycles,checks,applications,nnz,levels,eligible,selected,fallback,loss,gain,bound,ratio,work,fill,assembly_ms,symbolic_ms,fit_ms,device_fit_ms,select_ms,join_ms,apply_ms,linear_ms,host_wait_ms,transfer_ms,sampled_bytes,step_ms,fallback_ms,cycle_lengths,layouts,oversize,cycle_residuals\n";
        state<<std::setprecision(17)<<"run,bus,theta,vm\n";
        require(summary&&steps&&state,"cannot open CSV output");
    }
    void write(const Options& o,const Grid& g,int run,const Trial& t) {
        int it=0,apps=0;
        double setup=0,apply=o.backend=="gpu"&&!o.profile?na:0;
        for(auto& a:t.steps) {
            it+=a.it; apps+=a.apps;
            setup+=a.symbolic+a.fit+a.select; apply+=a.apply;
            steps<<run<<','<<a.k<<','<<a.valid<<','<<a.f0<<','<<a.f1<<','<<a.eta<<','<<a.linear
                 <<','<<a.rhob<<','<<a.alpha<<','<<a.back<<','<<a.it<<','<<a.cycles<<','<<a.checks
                 <<','<<a.apps<<','<<a.nnz<<','<<a.levels<<','<<a.eligible<<','<<a.nsel<<','<<a.fallback
                 <<','<<a.loss<<','<<a.gain<<','<<a.bound<<','<<a.ratio<<','<<a.work<<','<<a.fill
                 <<','<<a.assembly<<','<<a.symbolic<<','<<a.fit<<','<<a.deviceFit<<','<<a.select
                 <<','<<a.join<<','<<a.apply<<','<<a.linearTime<<','<<a.hostWait<<','<<a.transfer
                 <<','<<a.peak<<','<<a.elapsed<<','<<a.repair<<',';
            for(size_t i=0;i<a.lengths.size();++i) steps<<(i?" ":"")<<a.lengths[i];
            steps<<','<<a.layouts<<','<<a.oversize<<',';
            for(size_t i=0;i<a.cycleResiduals.size();++i) steps<<(i?" ":"")<<a.cycleResiduals[i];
            steps<<'\n';
        }
        std::string reason=t.failure;
        for(char& c:reason) if(c==','||c=='\n'||c=='\r'||c=='"') c=' ';
        const char* status=reason.empty()?"ok":"failed";
        summary<<fs::path(o.file).stem().string()<<','<<o.backend<<','<<o.method<<','<<o.tag<<','
               <<o.mode<<','<<run<<','<<status<<','<<t.total<<','<<t.accepted<<','<<it<<','<<setup
               <<','<<apply<<','<<apps<<','<<t.finalMismatch<<','<<reason
               <<','<<o.restart<<','<<o.limit<<','<<g.n<<'\n';
        if(o.mode=="solve" && t.x.size()==size_t(g.n))
            for(size_t b=0;b<g.ids.size();++b) {
                int i=g.off[b];
                state<<run<<','<<g.ids[b]<<','<<t.x[i]<<','<<(g.off[b+1]==i+2?t.x[i+1]:na)<<'\n';
            }
        summary.flush(); steps.flush(); state.flush();
        require(summary&&steps&&state,"CSV write failed");
        std::cout<<o.tag<<" run="<<run<<" "<<status<<" ms="<<t.total<<" steps="<<t.accepted
                 <<" gmres="<<it<<" mismatch="<<t.finalMismatch<<" "<<reason<<'\n';
    }
};
} // namespace
int run(int argc,char** argv) {
    if(argc==1||std::string(argv[1])=="--help") {std::cout<<help; return argc==1?2:0;}
    auto o=parse(argc,argv); auto g=read_grid(o.file);
    fs::create_directories(o.out); auto prefix=(fs::path(o.out)/o.tag).string();
    Writer out(prefix);
    std::cout<<"buses_excl_ref="<<g.ids.size()<<" n="<<g.n<<" nnz_j="<<g.jacobian(g.start(o.flat)).val.size()<<'\n';
#ifdef PF_WITH_CUDA
    if(o.backend=="gpu") std::cout<<gpu_info()<<'\n';
#endif
    bool ok=true;
    for(int i=1-o.warmup;i<=o.repeat;++i) {
        auto trial=execute(g,o,prefix,i==o.repeat);
        if(i>0) {out.write(o,g,i,trial); ok=ok&&trial.failure.empty();}
        else if(!trial.failure.empty()) std::cerr<<"warmup failed: "<<trial.failure<<'\n';
    }
    return ok?0:1;
}
} // namespace pf
int main(int argc,char** argv) {
    try {return pf::run(argc,argv);}
    catch(const std::exception& e){std::cerr<<"pfbench: "<<e.what()<<'\n'; return 2;}
}
