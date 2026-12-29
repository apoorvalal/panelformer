"""Shared forward pass for both device backends."""
from common import PILOT
import numpy as np
import torch
from matrixformer import MatrixFormerImpute
from train_probe import block_forward,checkpoint
from scaling_data import observed_scaling

def load(device):
    torch.set_num_threads(2)
    torch.manual_seed(999)
    gpu=getattr(torch,device)
    assert gpu.is_available() and gpu.is_bf16_supported()
    if device=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    expert=MatrixFormerImpute.from_pretrained(device='cpu', precision='float32',
        local_dir=PILOT/'weights',local_files_only=True)._experts['impute']
    model=expert.model.eval()
    assert sum(p.numel() for p in model.parameters())==77998496
    assert all(p.requires_grad for p in model.parameters())
    initial={key:v.detach().clone() for key,v in model.state_dict().items()}
    return model.to(device),expert.bucket_means.to(device),initial

def predict(model,means,x,idx):
    h=model.feature_encoder(x)
    k=model.feature_encoder.num_cls
    for layer in model.transformer_blocks:
        if torch.is_grad_enabled() and x.device.type=='cuda' and h.numel()>6000000:
            h=checkpoint(block_forward,layer,h,k,use_reentrant=False,preserve_rng_state=False)
        else:h=block_forward(layer,h,k)
    cells=h[:,k:,k:].reshape(-1,h.shape[-1]).index_select(0,idx)
    logits=model.decoder(cells)
    with torch.autocast(x.device.type,enabled=False):
        return torch.softmax(logits.float(),-1) @ means.float()

def batch(y,mask,device):
    sets=[observed_scaling(a,b) for a,b in zip(y,mask)]
    def tensor(a):return torch.as_tensor(np.ascontiguousarray(a,dtype='float32'),device=device)
    x=tensor(np.stack([a[0] for a in sets]))
    idx=torch.as_tensor(np.flatnonzero(mask),device=device)
    target,weight=[tensor(np.concatenate([a[k] for a in sets])) for k in (1,2)]
    return x,idx,target,weight,mask.sum((1,2)).tolist()
