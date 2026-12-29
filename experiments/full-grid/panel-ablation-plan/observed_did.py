"""Unit-specific DiD on observed pre/post pairs. The balanced case is the pre-mean gap estimator."""
import numpy as np

def predict(x,mask,placebo,actual):
    # For a pre date p and target t, use the same donors at both dates.
    controls=(placebo<0)&~actual[:,-1]
    if not (~actual[:,-1]).any():  # all states in the Indian politics study eventually adopt
        controls=placebo<0
    donor=x[controls]
    seen=np.isfinite(donor).astype(float)
    vals=np.nan_to_num(donor,nan=0.)
    counts=seen.T@seen
    level=seen.T@vals
    valid=counts>0
    changes=(level-level.T)/np.maximum(1,counts)
    donor_count=seen.sum(0)
    mean=vals.sum(0)/np.maximum(1,donor_count)
    treated=np.flatnonzero(mask.any(1))
    pre=x[treated]
    observed=np.isfinite(pre)&(np.arange(x.shape[1])<placebo[treated,None])
    history=observed.astype(float)
    used=history@valid
    # Average adopter pre outcomes plus corresponding donor changes over all supported pre dates.
    est=(np.where(observed,pre,0.)@valid+history@changes)/np.maximum(1,used)
    score=mask[treated]
    none=score&(used==0)
    no_donor=none&(donor_count==0)
    if none.any():
        est[none]=np.broadcast_to(mean,est.shape)[none]
    if no_donor.any():
        last=np.where(observed,np.arange(x.shape[1]),-1).max(1)
        carry=np.where(last>=0,pre[np.arange(len(pre)),last],np.nanmean(x))
        est[no_donor]=np.broadcast_to(carry[:,None],est.shape)[no_donor]
    return est[score],dict(no_overlap=int((none&~no_donor).sum()),no_donor=int(no_donor.sum()),
                          no_pre=int((score&~observed.any(1)[:,None]).sum()))
