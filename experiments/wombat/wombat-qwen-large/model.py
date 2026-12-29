"""Panel imputation with the pretrained Qwen3-14B base transformer.

Use calendar positions for dates and one common position for exchangeable units.
The only part of Y exposed to the network is the observed untreated submatrix.
"""
from pathlib import Path
import hashlib, json, math
import numpy as np
import torch
from torch import nn
from safetensors import safe_open
from transformers import Qwen3Config,Qwen3Model
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
from int8 import Fixed

ROOT=Path(__file__).resolve().parent
WEIGHTS=ROOT/'base/14'
SHA='0b0bd3732e2c374d483664439ea334928b65f304'
K=64
RANK=8
WIDTH=5120

class Adapt(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.frozen=base
        self.a=nn.Linear(base.in_features,RANK,bias=False)
        self.b=nn.Linear(RANK,base.out_features,bias=False)
        nn.init.zeros_(self.b.weight)
    def forward(self,x):
        return self.frozen(x)+self.b(self.a(x)) * 2.

def pinned():
    rev=json.loads((ROOT/'base/rev14.json').read_text())
    assert rev['sha']==SHA
    index=json.loads((WEIGHTS/'model.safetensors.index.json').read_text())['weight_map']
    files=set(index.values())
    for row in rev['siblings']:
        name=row['rfilename']
        if name in files:
            with (WEIGHTS/name).open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==row['lfs']['sha256']
            files.remove(name)
        if name in ('config.json','model.safetensors.index.json'):
            assert hashlib.sha1(b'blob '+str(row['size']).encode()+b'\0'+(WEIGHTS/name).read_bytes()).hexdigest()==row['blobId']
    assert not files
    return index

def load_base(backbone,index):
    needed={k:tuple(v.shape) for k,v in backbone.named_parameters()}
    assert set('model.'+k for k in needed)==set(index)-{'lm_head.weight','model.embed_tokens.weight'}
    count=sum(math.prod(s) for s in needed.values())
    for shard in sorted(set(index.values())):
        with safe_open(WEIGHTS/shard,framework='pt',device='cpu') as f:
            for full in f.keys():
                if full in ('lm_head.weight','model.embed_tokens.weight'):continue
                key=full.removeprefix('model.')
                v=f.get_tensor(full)
                assert tuple(v.shape)==needed.pop(key) and v.dtype==torch.bfloat16
                w=v.to('xpu')
                path,_,attr=key.rpartition('.')
                assert attr=='weight'
                leaf=backbone.get_submodule(path)
                if isinstance(leaf,nn.Linear):
                    parent,_,name=path.rpartition('.')
                    setattr(backbone.get_submodule(parent),name,Fixed(w))
                else:
                    leaf.weight=nn.Parameter(w,requires_grad=False)
                del w,v
    assert not needed
    return count

def delta(net):
    return {k:p.detach().cpu() for k,p in net.named_parameters() if p.requires_grad}

def restore(net,path):
    saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    assert saved.keys()=={k for k,p in net.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for k,p in net.named_parameters():
            if p.requires_grad:
                assert saved[k].shape==p.shape and saved[k].dtype==p.dtype
                p.copy_(saved[k])


def inputs(y,w,device):
    y=np.asarray(y,dtype=np.float64)
    w=np.asarray(w)
    if y.ndim!=3 or y.shape!=w.shape or not np.isin(w,[0,1]).all():
        raise ValueError("Expected B x N x T observations and a binary mask")
    w=w.astype(bool)
    visible=(~w)&np.isfinite(y)
    values=np.where(visible,y,0.)
    # A deterministic order avoids order-dependent BF16 attention sums.
    # Keys contain only the calendar, missingness and visible values.
    order=np.lexsort(np.concatenate([values,visible,w],axis=2).transpose(2,0,1),axis=1)
    unsort=order.argsort(axis=1)
    visible,values,w=[np.take_along_axis(a,order[:,:,None],axis=1) for a in (visible,values,w)]
    count=visible.sum(1,keepdims=True)
    n=visible.sum((1,2),keepdims=True)
    if (n==0).any():
        raise ValueError('No visible observations in a panel')
    center=values.sum((1,2),keepdims=True)/n
    global_sd=np.sqrt(np.square(np.where(visible,values-center,0.)).sum((1,2),keepdims=True)/n)
    global_sd=np.where(global_sd<1e-8,1.,global_sd)
    col=np.where(count>0,values.sum(1,keepdims=True)/count.clip(1),center)
    delta=np.where(visible,values-col,0.)
    sd=np.sqrt((delta**2).sum(1,keepdims=True)/count.clip(1))+1e-16
    z=delta/sd
    # A period with no visible donor falls back to the visible panel scale.
    sd=np.where(count>0,sd,global_sd)
    observed=visible.astype(np.float64)
    lengths=observed.sum(2,keepdims=True).clip(1)
    anchor=z.sum(2,keepdims=True)/lengths
    B,N,T=z.shape
    # Cosine coordinates of all dates. Extra dates still contribute when T>K.
    basis=np.cos((np.arange(T)[:,None]+.5)*np.arange(K)*np.pi/T)
    basis[:,T:]=0.
    basis[:,1:]*=math.sqrt(2)
    moments=z@basis/math.sqrt(T)
    rows=np.concatenate([moments,observed@basis/math.sqrt(T),w@basis/math.sqrt(T),
                         anchor,observed.mean(2,keepdims=True),
                         w.mean(2,keepdims=True),np.sqrt((z*z).sum(2,keepdims=True)/lengths)],axis=2)
    # Summarize the visible donor histories at each date without unit IDs.
    cov=z.transpose(0,2,1)@moments/count.clip(1).transpose(0,2,1)
    dates=np.concatenate([np.broadcast_to(basis,(B,T,K)),cov,observed.transpose(0,2,1)@moments/N,
         ((col-center)/global_sd).transpose(0,2,1),(sd/global_sd).transpose(0,2,1),
         observed.mean(1)[:,:,None],w.mean(1)[:,:,None]],axis=2)
    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a,dtype=np.float32)).to(device)
    return (tensor(rows),tensor(dates),tensor(anchor),torch.as_tensor(unsort,device=device)),col,sd,global_sd

class PanelQwen(nn.Module):
    def __init__(self):
        super().__init__()
        torch.use_deterministic_algorithms(True)
        index=pinned()
        cfg=Qwen3Config.from_json_file(str(WEIGHTS/'config.json'))
        assert (cfg.num_hidden_layers,cfg.hidden_size,cfg.num_attention_heads,cfg.num_key_value_heads)==(40,5120,40,8)
        assert cfg.attention_dropout==0 and set(cfg.layer_types)=={'full_attention'}
        cfg._attn_implementation='sdpa'
        cfg.vocab_size=1
        cfg.use_cache=False
        cfg.pad_token_id=None
        with torch.device('meta'):
            self.backbone=Qwen3Model(cfg)
        self.backbone.embed_tokens=None
        self.backbone.rotary_emb=Qwen3RotaryEmbedding(config=cfg).to('xpu')
        self.original_count=load_base(self.backbone,index)
        for layer in self.backbone.layers:
            layer.self_attn.is_causal=False
            for name in ('q_proj','v_proj'):
                setattr(layer.self_attn,name,Adapt(getattr(layer.self_attn,name)))
        h=cfg.hidden_size
        def mapper():
            return nn.Sequential(nn.Linear(3*K+4,h),nn.LayerNorm(h))
        self.unit_map=mapper()
        self.date_map=mapper()
        self.head_norm=nn.LayerNorm(h)
        self.unit_head=nn.Linear(h,K+1)
        self.date_head=nn.Linear(h,K+1)
        for head in [self.unit_head,self.date_head]:
            nn.init.normal_(head.weight,std=.002)
            nn.init.zeros_(head.bias)

    def contextualize(self,embeds,t):
        embeds=embeds.to(torch.bfloat16)
        length=embeds.shape[1]
        pos=torch.arange(1,length+1,device=embeds.device)
        pos=torch.where(pos<=t,pos,0)[None,:]
        return self.backbone(inputs_embeds=embeds,position_ids=pos,
                  attention_mask={'full_attention':None},is_causal=False,use_cache=False).last_hidden_state

    def forward(self,rows,dates,anchor,unsort):
        t=dates.shape[1]
        x=torch.cat([self.date_map(dates),self.unit_map(rows)],dim=1)*.025
        h=self.head_norm(self.contextualize(x,t).float())
        u=self.unit_head(h[:,t:])
        d=self.date_head(h[:,:t])
        correction=u[:,:,1:]@d[:,:,1:].transpose(1,2)/math.sqrt(K)
        pred=anchor+correction.float()+u[:,:,:1].float()+d[:,:,:1].transpose(1,2).float()

        return pred.gather(1,unsort[:,:,None].expand_as(pred))

    @torch.inference_mode()
    def predict_numpy(self,y,mask):
        single=np.ndim(y)==2
        x=np.asarray(y)[None] if single else np.asarray(y)
        w=np.asarray(mask)[None] if single else np.asarray(mask)
        # Score each panel in the same slot. BF16 kernel rounding varies
        # with the position of a panel inside a packed XPU inference batch.
        if len(x)>1:
            return np.stack([self.predict_numpy(a,b) for a,b in zip(x,w,strict=True)])
        device=next(self.parameters()).device
        args,col,sd,_=inputs(x,w,device)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type!='cpu'):
            pred=self(*args)
        result=pred.float().cpu().numpy()*sd+col
        if not np.isfinite(result).all():raise FloatingPointError('Nonfinite prediction')
        return result[0] if single else result

def load_checkpoint(path,device):
    p=Path(path)
    assert str(device).startswith('xpu')
    net=PanelQwen().to(device).eval()
    restore(net,p)
    return net
