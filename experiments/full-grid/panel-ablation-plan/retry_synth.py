"""Resolve degenerate Synth ties after a numerical failure. Unchanged objective.

Duplicate donor histories have identical rows in the fitted-path constraint.
Factor the matrix of *distinct* histories, weighting by the square root of
multiplicity. This spans exactly the same column space while representing
duplicates identically even if a singular value is very small. Split mass
evenly within each identical group. Certify the tie-break by minimizing the
directional derivative over the fitted face. Original simplex checks still run.
Only previously incomplete bundles are evaluated.
"""
import numpy as np
from scipy.optimize import linprog
import observed_synth as synth
from revision_test import classical

old = synth._minimum_norm

def basis_with_duplicates(a):
    unique, idx, mult = np.unique(a,axis=0,return_inverse=True,return_counts=True)
    scale = np.sqrt(mult)
    u,s,_ = np.linalg.svd(unique*scale[:,None],full_matrices=False)
    u = u[:,s>s[0]*np.finfo(float).eps*max(a.shape)]
    return np.ascontiguousarray((u/scale[:,None])[idx])

def certified(basis, indices, weights):
    try:
        return old(basis,indices,weights)
    except (ArithmeticError,np.linalg.LinAlgError):
        pass
    target = weights @ basis[indices]
    x = np.zeros(len(basis))
    x[indices]=weights
    _,idx,k = np.unique(basis,axis=0,return_inverse=True,return_counts=True)
    x = (np.bincount(idx,weights=x)/k)[idx]
    test=linprog(x,A_eq=basis.T,b_eq=target,bounds=(0,None),method='highs-ds',
                 options=dict(presolve=False,primal_feasibility_tolerance=1e-10,dual_feasibility_tolerance=1e-10))
    if test.success:
        gap = x@x-test.fun
        residual = np.linalg.norm(x@basis-target)
        print("simplex check",basis.shape,gap,residual)
        if abs(gap)<1.e-9 and residual < 1.e-11:
            return x
    raise ArithmeticError("Cannot certify minimum norm")
if __name__=='__main__':
    synth._basis=basis_with_duplicates
    synth._minimum_norm=certified
    classical.main()
