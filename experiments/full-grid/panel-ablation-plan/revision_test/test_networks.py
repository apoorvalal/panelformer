"""Tiny fixtures; no archive outcomes. bash recipe.sh -m revision_test.networks smoke cuda"""
import time
import sys
import numpy as np

from . import networks as n


def fixture(shape, cases, seed=4):
    rng=np.random.default_rng(seed)
    rows, cols=shape
    y=rng.normal(size=shape)
    y[rng.random(y.shape)<0.03]=np.nan
    y[:,0]=17.
    y[:,-1]=np.nan
    y[-1,-1]=5.
    masks=np.zeros((cases,rows,cols),bool)
    for m in masks:
        m[rng.permutation(rows)[:rows//5],cols//2:]=True
        m[-1,-1]=True
        m&=np.isfinite(y)
    return y,masks


def check(device):
    import torch
    torch.set_num_threads(1)
    net=n.load("warm",device)
    y,m=fixture((20,13),5)
    visible=np.where(m,np.nan,y)
    ref=np.stack(net.predict(visible,m,batch=False))
    batched=np.stack(net.predict(visible,m))
    changed=np.where(m,1.e12,y)
    np.testing.assert_array_equal(np.stack(net.predict(changed,m)),batched)
    np.testing.assert_array_equal(visible[~m],batched[~m])
    assert np.isfinite(batched[m]).all()
    delta=float(np.abs(ref[m]-batched[m]).max())
    print(device,"Full vs batched maximum error", delta,flush=True)
    assert delta < (1.e-4 if device=="cpu" else .03)
    assert np.isfinite(net.predict([visible[0]])[0]).all()
    # Appending an unrelated panel cannot affect the prediction of another.
    mix=visible.copy()
    mix[1:]=mix[1:]*1.e4-1.e6
    np.testing.assert_array_equal(net.predict(mix,m)[0],batched[0])
    # Check public weights and archived inference under the same tiling.
    release=n.bank.WORK/"panelformer-release"
    if (release/"model.safetensors").exists():
        original=type(net.model).from_pretrained(release,device=device)
        assert original.training_info["source_sha256"]==n.CHECKPOINTS["warm"][1]
        np.testing.assert_array_equal(original.impute(y,m[0],tile_size=net.tile), ref[0])
    if device!="cpu":
        for size,count in [((100,20),18), ((1013,22),2), ((4268,10),1)]:
            y,m=fixture(size,count)
            t=time.monotonic()
            outcomes=n.errors(net,y,m,1.)
            n.validate(outcomes,m.sum((1,2)))
            print(device,size,"seconds per panel",round((time.monotonic()-t)/count,4),
                  "peak GB",round(getattr(torch,device).max_memory_allocated()/1e9,3),flush=True)
    print(device,"passed",flush=True)


def test_cpu():
    check("cpu")


if __name__ == "__main__":
    check(sys.argv[1] if len(sys.argv)>1 else "cpu")
