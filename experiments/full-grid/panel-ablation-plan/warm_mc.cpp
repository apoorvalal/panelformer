// Observed-cell nuclear norm matrix completion. Compile with build_warm_mc.sh.
// Column-major, n >= t. The Python interface transposes wide panels.
// For a filled matrix X, the proximal step is X - clip_singular(H_n X H_t).
// Here clip_singular caps singular values at the threshold. Thus we apply no
// shrinkage to the orthogonal projection onto unit and date fixed effects.
// Only missing entries change in the next iteration. Visible cells stay fixed.
#include <algorithm>
#include <cmath>
#include <vector>
#include <stdexcept>
extern "C" {
void dsyrk_(const char*, const char*, const int*, const int*, const double*,
            const double*, const int*, const double*, double*, const int*);
void dgemm_(const char*, const char*, const int*, const int*, const int*,
            const double*, const double*, const int*, const double*, const int*,
            const double*, double*, const int*);
void dsyevd_(const char*, const char*,const int*, double*,const int*,double*,double*,
             const int*,int*,const int*,int*);
}
using std::vector;
struct Solver {
    int n,t,size,lwork,liwork;
    vector<int> iw, missing;
    vector<double> x,old,centered,row,gram,d,w,scratch,h,delta;
    Solver(int n,int t): n(n),t(t),size(n*t),lwork(2*t*t+6*t+16),liwork(5*t+8),
        iw(liwork), x(size),old(size),centered(size),row(n),gram(t*t),d(t),w(lwork),
        scratch(t*t),h(t*t),delta(size){}
    void center(){
        std::fill(row.begin(),row.end(),0.);
        for(int j=0;j<t;j++){
            const double* a=x.data()+j*n;
            for(int i=0;i<n;i++) row[i]+=a[i];
        }
        for(double& a:row) a/=t;
        for(int j=0;j<t;j++){
            const double* a=x.data()+j*n;
            double* u=centered.data()+j*n;
            double sum=0;
            for(int i=0;i<n;i++) {u[i]=a[i]-row[i];sum+=u[i];}
            const double mu=sum/n;
            for(int i=0;i<n;i++) u[i]-=mu;
        }
    }
    double eigen(){
        double one=1.,zero=0.;
        dsyrk_("U","T",&t,&n,&one,centered.data(),&n,&zero,gram.data(),&t);
        int info=0;
        dsyevd_("V","U",&t,gram.data(),&t,d.data(),w.data(),&lwork,iw.data(),&liwork,&info);
        if(info) throw std::runtime_error("eigen");
        return std::sqrt(std::max(0.,d.back()));
    }
    void residual(double threshold){
        double one=1.,zero=0.;
        int j=t;
        while(j>0 && d[j-1]>threshold*threshold) {
            --j;
            const double s=1.-threshold/std::sqrt(d[j]);
            for(int i=j*t;i<(j+1)*t;i++) scratch[i]=s*gram[i];
        }
        int r=t-j;
        if(!r){
            for(int p:missing) delta[p]=centered[p];
            return;
        }
        dgemm_("N","T",&t,&t,&r,&one,&scratch[j*t],&t,&gram[j*t],&t,&zero,h.data(),&t);
        for(int i=0;i<t;i++) h[i*t+i]-=1.;
        double minus=-1.;
        dgemm_("N","N",&n,&t,&t,&minus,centered.data(),&n,h.data(),&t,&zero,delta.data(),&n);
    }
    // Accelerated forward-backward iterations with a gradient restart.
    // At termination check the fixed-point residual on the unaccelerated iterate.
    int fit(double threshold, double tol, bool additive=false){
        old=x;
        double theta=1.;
        double tol2=tol*tol*missing.size();
        for(int step=1;step<=4000;step++){
            center();
            if (!additive){eigen();residual(threshold);}
            auto& u=additive ? centered : delta;
            double dot=0,err=0;
            for(int p:missing){
                err+=u[p]*u[p];
                x[p]-=u[p];
                dot+=u[p]*(x[p]-old[p]);
            }
            if(!std::isfinite(err)) throw std::runtime_error("not finite");
            if(err<=tol2) return step;
            double next=.5*(1+std::sqrt(1+4*theta*theta));
            if(dot>0.) {theta=1.;next=1.;}
            double momentum=(theta-1.)/next;
            for(int p:missing){
                double z=x[p];
                x[p]+=momentum*(z-old[p]);
                old[p]=z;
            }
            theta=next;
        }
        throw std::runtime_error("convergence");
    }
    void initialize(const double* y,const unsigned char* visible){
        missing.clear();
        for(int p=0;p<size;p++) {
            if(!visible[p]) {missing.push_back(p);x[p]=0.;}
            else x[p]=y[p];
        }
        fit(0,1e-10,true);
    }
};

extern "C" int mc_cv(int n,int t, const double* y,const unsigned char* design,
                     int folds, int grid,const double* fractions,double tol,
                     double* cv, double* out,double* diag){
    try {
        Solver s(n,t);
        s.initialize(y,design);
        s.center();
        const double lambda_max=s.eigen()/(n*t-s.missing.size());
        const auto full=s.x;
        std::fill(cv,cv+grid,0.);
        int longest=0,iterations=0;
        if(lambda_max>1e-13){
            for(int k=1;k<=folds;k++){
                const auto* keep=design+k*n*t;
                s.initialize(y,keep);
                const double top=lambda_max*(n*t-s.missing.size());
                for(int j=0;j<grid;j++){
                    int steps=s.fit(top*fractions[j],tol);
                    longest=std::max(steps,longest);
                    iterations+=steps;
                    double sum=0;
                    int num=0;
                    for(int p:s.missing) if(design[p]){
                        const double e=y[p]-s.x[p];
                        sum+=e*e;num++;
                    }
                    cv[j]+=sum/(num*double(folds));
                }
            }
        }
        int best=std::min_element(cv,cv+grid)-cv;
        s.x=full;
        s.missing.clear();
        for(int p=0;p<n*t;p++) if(!design[p]) s.missing.push_back(p);
        int last=0;
        if(best!=0) last=s.fit(lambda_max*(n*t-s.missing.size())*fractions[best],tol*.05);
        std::copy(s.x.begin(),s.x.end(),out);
        diag[0]=lambda_max;
        diag[1]=longest;
        diag[2]=iterations;
        diag[3]=last;
        return best;
    } catch(...){return -1;}
}
