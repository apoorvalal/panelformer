"""Full-panel classical estimates. Use bash env.sh or bash recipe.sh with one BLAS thread.

The existing warm_classical.mc works directly on tall panels by using the smaller
Gram matrix. The donor code below never forms a donors x donors array. It solves
the original least squares simplex on a growing support and checks first-order
optimality over every donor. For nonunique projections, a second strictly convex
problem finds the weights of smallest norm that yield that pre-treatment path.
"""
import numpy as np
from scipy.optimize import nnls
from warm_donors import predict_donors as original_donors

def _basis(a):
    """Well-scaled basis of columns, including the constant. Used for ties."""
    if a.shape[0] > 2*a.shape[1]:
        gram=a.T@a
        try:
            c=np.linalg.cholesky(gram)
            if np.min(np.diag(c))>1e-6*np.max(np.diag(c)):
                return np.ascontiguousarray(a@np.linalg.inv(c).T)
        except np.linalg.LinAlgError:
            pass
    u,s,_=np.linalg.svd(a,full_matrices=False)
    return np.ascontiguousarray(u[:,s>s[0]*np.finfo(float).eps*max(a.shape)])

def _tie(basis, indices, weights):
    """Solve min ||w||^2/2 s.t. B' w=c, w>=0 via its low-dimensional dual.

    The Lagrange multiplier v gives w=(B v)_+, c=B' w0 for the sparse
    feasible weights w0. The dual loss .5||(B v)_+||^2-c'v is piecewise
    quadratic. Solve each local system by semismooth Newton with a line search.
    """
    c=weights@basis[indices]
    v=c.copy()
    best=np.inf
    for k in range(100):
        z=basis@v
        p=z.clip(0)
        grad=basis.T@p-c
        err=np.linalg.norm(grad)
        if err <= 1.e-14 * max(1.,np.linalg.norm(c)):
            return p/p.sum()
        rows=basis[z>0]
        h=rows.T@rows
        try:
            d=np.linalg.solve(h,grad)
            if not (np.isfinite(d).all() and grad@d>0 and np.linalg.norm(d)<1.e5):
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            h.flat[::len(h)+1] += 1.e-10
            d=np.linalg.solve(h,grad)
        diff=basis@d
        a=1.
        # Exact directional derivative at a=1 may be zero, which is usually
        # the case near the solution. Otherwise bracket the one-dimensional
        # minimum when the active set changes.
        cd=c@d
        der=cd - diff@(z-diff).clip(0)
        if der > 1.e-12*max(1.e-12,grad@d):
            lo,hi=0.,1.
            for _ in range(45):
                a=(lo+hi)*.5
                g=cd - diff@(z-a*diff).clip(0)
                if g>0: hi=a
                else: lo=a
                if hi-lo < 1.e-6*a:break
        v -= a*d
        if err < best:
            best=err
            w=p.copy()
    if best < 1.e-8 and w.sum() > 0:
        # Refit the final support directly to avoid conditioning losses at
        # the accuracy limit of the normal equations.
        ix=np.flatnonzero(w>0)
        polish=np.linalg.lstsq(basis[ix].T,c,rcond=None)[0]
        if polish.min()>=-1.e-13:
            w[ix]=polish.clip(0)
        return w/w.sum()
    raise ArithmeticError(f'Minimum-norm simplex residual {best:g}')

def _cohort(donor,adopters,t,block=96):
    """A column-generation QP for many treated units sharing their donor pool.

    On a set of active donors, NNLS on [(D-y)/s,1]' against [0,...,0,1]'
    yields a scalar multiple of the simplex solution, as in warm_donors.py.
    At a solution, (D_i-yhat)'(yhat-y)>=0 for all i. Thus any other weight
    vector fitting the same yhat uses only donors on that exposed face. We
    identify this face numerically and minimize the norm there. The final
    unpenalized simplex objective has a global first-order error certificate.
    """
    x=np.ascontiguousarray(donor[:,:t])
    xmean=x.mean(0)
    x-=xmean
    x2=(x*x).sum(1)
    avg=x2.mean()
    n=len(x)
    # Duplicated adopter prehistories have the same post prediction.
    ys,back=np.unique(adopters,axis=0,return_inverse=True)
    ys-=xmean
    scales=np.sqrt(avg+(ys*ys).sum(1))
    pred=np.empty((len(ys),donor.shape[1]-t))
    if not avg:
        pred[:]=donor[:,t:].mean(0)
        return pred[back]
    all_basis=None
    b=np.zeros(t+1)
    b[t]=1.
    for first in range(0,len(ys),block):
        y=ys[first:first+block]
        scale=scales[first:first+block]
        closest=np.argmin(x2-2*(y@x.T),axis=1)
        residual=x[closest]-y
        nz=[np.array([i]) for i in closest]
        wt=[np.ones(1) for i in closest]
        todo=np.arange(len(y))
        for it in range(300):
            full_grad=residual[todo]@x.T
            next_todo=[]
            for i,g in zip(todo,full_grad):
                s2=scale[i]**2
                upper=(y[i]+residual[i])@residual[i]
                gap=(upper-g.min())/s2
                if gap > 2.e-13:
                    # Add columns with the most negative reduced gradients.
                    k=min(n-1,32)
                    sel=np.union1d(nz[i],np.argpartition(g,k)[:k])
                    a=np.empty((t+1,len(sel)))
                    a[:-1]=((x[sel]-y[i])/scale[i]).T
                    a[-1]=1.
                    fit=nnls(a,b,maxiter=40*len(sel))[0]
                    good=fit>0
                    w=fit[good]/fit.sum()
                    nz[i],wt[i]=sel[good],w
                    residual[i]=w@(x[nz[i]]-y[i])
                    next_todo.append(i)
                    continue
                # If the exposed face consists solely of the support found by
                # NNLS, the basic solution is already unique.
                face=np.flatnonzero(g<=upper+2.e-11*s2)
                sel,w=nz[i],wt[i]
                if len(face)!=len(sel) or not np.array_equal(face,sel):
                    face=np.union1d(face,sel)
                    count=len(face)
                    if count==n:
                        if all_basis is None:
                            all_basis=_basis(np.column_stack((x/np.sqrt(avg),np.ones(n))))
                        basis=all_basis
                    else:
                        basis=_basis(np.column_stack((x[face]/np.sqrt(avg),np.ones(count))))
                    if count>basis.shape[1]:
                        wnew=_tie(basis,np.searchsorted(face,sel),w)
                        forecast=wnew@x[face]
                        delta=forecast-y[i]
                        cert=2*(forecast@delta - (x@delta).min())/s2
                        if (not np.isfinite(cert) or cert>1.e-9 or
                            np.linalg.norm(delta-residual[i]) > 5.e-9*scale[i]):
                            raise ArithmeticError(f'Synth refit gap {cert:g}')
                        sel,w=face,wnew
                pred[first+i]=w@donor[sel,t:]
            if not next_todo: break
            todo=np.array(next_todo)
        else:
            raise ArithmeticError('Synthesis failed to certify simplex optimum')
    return pred[back]


def predict_donors(y,mask):
    """DiD and synthetic-control predictions in y[mask] order."""
    if len(y)<=128:
        return original_donors(y,mask)
    mask=np.asarray(mask,dtype=bool)
    y=np.where(mask,np.nan,np.asarray(y,dtype=np.float64))
    if y.ndim!=2 or mask[:,0].any() or (mask[:,:-1]&~mask[:,1:]).any():
        raise ValueError("Expected absorbing adoption after a pre-period")
    if not np.isfinite(y[~mask]).all():
        raise ValueError('Invalid observed outcome')
    donors=y[~mask[:,-1]]
    if not len(donors):
        raise ValueError("At least one never-treated donor is required")
    mean=donors.mean(axis=0)
    did=np.empty_like(y)
    synth=np.empty_like(y)
    onset=np.argmax(mask,axis=1)
    for t in np.unique(onset[onset>0]):
        ix=np.flatnonzero(onset==t)
        pre=y[ix,:t]
        did[ix,t:]=mean[t:]+(pre-mean[:t]).mean(axis=1,keepdims=True)
        synth[ix,t:]=_cohort(donors,pre,t)
    return did[mask],synth[mask]
