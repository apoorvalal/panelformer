"""Score a single uncapped panel with the archived MatrixFormer-Impute fits.

Use bash recipe.sh (CPU/CUDA) or bash recipe_xpu.sh (XPU). All keys/values in
each axis participate in a single softmax, at their original rotary positions.
We split the *other* axis, which only indexes independent attention problems.
Very large panels can keep the complete float32 residual stream on the host.
"""
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from common import PILOT, WORK, read, digest
from matrixformer._inference import bucket_means
from matrixformer._model import FrozenModel, apply_rotary

SEEDS = (7201, 7202, 7203)
FITS = {"archive-frozen": (0,), **{f"archive-{start}-{data}50": SEEDS
        for start in ("warm", "cold") for data in ("continuous", "mixed")}}
ASSETS = PILOT / 'reference/matrixformer/assets'
CONFIG = PILOT / 'weights/matrixformer/impute/config.json'


@lru_cache(None)
def _sha(path, stat):
    return digest(path)


def _verify(path, expected):
    info = path.stat()
    if _sha(path, (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)) != expected:
        raise ValueError(f'Checkpoint or manifest changed: {path}')


def checkpoint(name, seed):
    """Return the original model state and its verified archive checksum."""
    seed = int(seed)
    if name not in FITS or seed not in FITS[name]:
        raise ValueError((name,seed))
    if name == 'archive-frozen':
        stem = 'TabImpute-0-7201-0'
    else:
        start = 'TabImpute' if '-warm-' in name else 'scratch'
        stem = f'{start}-0-{seed}-50000'
    if '-mixed' in name:
        base = WORK / 'links'
        info = read(base/'weights'/(stem+'.json'))
        if (info['name'],info['step'],info['epoch']) != (stem.rsplit('-',1)[0],12500,50):
            raise ValueError(stem)
        _verify(base/'manifest.json',info['fp'])
        expected = info['sha']
    else:
        base = WORK / 'cold-warm'
        audit = read(base/'audit.json')
        if not audit['complete']:
            raise ValueError('Incomplete archive')
        _verify(base/'checkpoint-audit.json',audit['checkpoints'])
        expected = read(base/'checkpoint-audit.json')[stem]['sha256']
    path = base/'weights'/(stem+'.pt')
    _verify(path,expected)
    return path, expected


def _query_chunks(module, x, k, step):
    """Bound math-backend memory by splitting queries only, after RoPE."""
    q = module.split_heads(module.q_proj(x))
    keys = module.split_heads(module.k_proj(x))
    v = module.split_heads(module.v_proj(x))
    cos,sin = module.rope(q.size(2)-k,q.device,q.dtype)
    q = apply_rotary(q,cos,sin,k,module.rotary_dimension)
    keys = apply_rotary(keys,cos,sin,k,module.rotary_dimension)
    out = torch.empty_like(v)
    for i in range(0,x.size(1),step):
        out[:,:,i:i+step].copy_(
            F.scaled_dot_product_attention(q[:,:,i:i+step],keys,v,dropout_p=0.0))
    return module.out_proj(out.transpose(1,2).reshape_as(x))


def _attend(module, x, k, query_chunk):
    # XPU and CPU may lack flash attention for head width 48. The fallback
    # also preserves a complete softmax per query. CUDA uses fused SDPA.
    b,n,_ = x.shape
    if query_chunk:
        return _query_chunks(module,x,k,query_chunk)
    cells = b*module.heads*n
    if cells*n <= 24_000_000:
        return module(x,k)
    if x.device.type in ('cuda','xpu'):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        try:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
                return module(x,k)
        except RuntimeError as e:
            if not any(s in str(e).lower() for s in ('no available kernel','no viable backend',
                                                      'no suitable kernel','not supported')):
                raise
    chunk = max(1,min(n,24_000_000//cells))
    return _query_chunks(module,x,k,chunk)


def _row_attention(block, x, k, query_chunk):
    z = _attend(block.self_attention_between_features,block.norm1(x),k,query_chunk)
    return x + block.feature_residual_scale*z


def _ffn(block, x):
    z = block.norm3(x)
    z = F.silu(block.ff_gate(z))*block.ff_value(z)
    return x + block.ffn_residual_scale*block.ff_out(z)


def _staged(model, means, x, idx, tokens, host, query_chunk=0):
    """Chunk complete rows or columns. Never restart RoPE on a submatrix."""
    n,t = x.shape
    enc = model.feature_encoder
    k,h = enc.num_cls, enc.width
    height,width = n+k,t+k
    device = x.device
    home = torch.device('cpu') if host else device
    # Embeddings and residuals stay float32, as in engine.predict.
    hidden = torch.empty((height,width,h),device=home,dtype=torch.float32)
    rows = max(1,tokens//width)
    cols = max(1,tokens//height)
    blocks = model.transformer_blocks
    # The encoder's CLS rows are independent of the observations. Keep a
    # single copy, and perform first row attention before writing the tile.
    for i in range(0,n,rows):
        tile = enc(x[None,i:i+rows])[0]
        start = 0 if i==0 else i+k
        if i:
            tile = tile[k:]
        result = _row_attention(blocks[0],tile,k,query_chunk)
        hidden[start:start+len(tile)].copy_(result)
        del tile,result
    for j,block in enumerate(blocks):
        # In the last block only columns containing targets require output.
        # All rows (including CLS) still supply keys, values and queries.
        first = 0 if j+1 < len(blocks) else k + int(np.min(idx % t))
        for c in range(first,width,cols):
            view = hidden[:,c:c+cols]
            z = view.contiguous().to(device)
            qkv = block.norm2(z).transpose(0,1).contiguous()
            y = _attend(block.self_attention_between_datapoints,qkv,k,query_chunk)
            del qkv
            view.copy_(z + block.datapoint_residual_scale*y.transpose(0,1))
            del z,y,view
        if j+1 < len(blocks):
            # Between cross-unit passes, only row-local operations remain.
            for i in range(0,height,rows):
                view = hidden[i:i+rows]
                z = _ffn(block,view.to(device))
                view.copy_(_row_attention(blocks[j+1],z,k,query_chunk))
                del z,view
    # The final feed-forward network and 5,000-bin decoder are cell-local.
    where = torch.as_tensor((idx//t+k)*width+idx%t+k,device=home)
    flat = hidden.view(-1,h)
    parts = []
    for take in where.split(min(tokens,4096)):
        z = flat.index_select(0,take).to(device)
        logits = model.decoder(_ffn(blocks[-1],z))
        with torch.autocast(device.type,enabled=False):
            parts.append(torch.softmax(logits.float(),-1) @ means.float())
        del z,logits
    return torch.cat(parts)


class FullMatrixFormer:
    def __init__(self,name,seed,device='cuda',*,tokens=16384,host_hidden=None,query_chunk=0):
        self.name,self.seed = name,int(seed)
        self.device = torch.device(device)
        self.tokens = int(tokens)
        self.host_hidden = host_hidden
        self.query_chunk = int(query_chunk)
        if self.tokens<1 or self.query_chunk<0:
            raise ValueError('Invalid streaming tile size')
        self.path,self.sha256 = checkpoint(name,seed)
        revision = read(ASSETS/'checkpoints.json')
        _verify(CONFIG,revision['experts']['impute']['config_sha256'])
        _verify(ASSETS/'borders.pt',revision['borders_sha256'])
        with torch.device('meta'):
            model = FrozenModel(read(CONFIG)['model'])
        state = torch.load(self.path,map_location='cpu',mmap=True,weights_only=True)
        model.load_state_dict(state,strict=True,assign=True)
        self.model = model.eval().to(self.device)
        self.device = next(self.model.parameters()).device
        self.means = bucket_means('cpu').to(self.device)
        self.last_host = None

    def _spill(self,n,t):
        if self.host_hidden is not None:
            return bool(self.host_hidden)
        if self.device.type=='cpu':
            return False
        enc = self.model.feature_encoder
        need = (n+enc.num_cls)*(t+enc.num_cls)*enc.width*4
        # Smaller panels use < 0.5 GiB of hidden states. Offload the largest
        # panels on shared devices, leaving at least 2 GiB for attention.
        if need < 512*2**20:
            return False
        backend = getattr(torch,self.device.type)
        free,total = backend.mem_get_info(self.device)
        allowed = total
        if hasattr(backend,'get_per_process_memory_fraction'):
            allowed = total*backend.get_per_process_memory_fraction(self.device)
        avail = min(free+backend.memory_reserved(self.device),allowed)
        return need + backend.memory_allocated(self.device) + 2*2**30 > avail

    @torch.inference_mode()
    def predict(self,observed,mask):
        """Flat float64 array of treated cell predictions in row-major order."""
        a = np.asarray(observed,dtype=np.float64)
        m = np.asarray(mask)
        if a.ndim!=2 or a.shape!=m.shape or m.dtype.kind not in 'buif' or not np.isin(m,(0,1)).all():
            raise ValueError('Expected equal-size observed matrix and binary mask')
        m = m.astype(bool,copy=False)
        if not m.any():
            raise ValueError('Need at least one hidden cell and visible data on each date')
        visible = np.where(m,np.nan,a)
        if np.isinf(visible).any() or np.isnan(visible).all():
            raise ValueError('Invalid visible observations')
        # Naturally empty columns stay entirely masked. If the sole remaining
        # untreated unit is assigned placebo treatment, use only the visible
        # panel to supply location and scale on that date.
        has_data = np.isfinite(visible).any(axis=0)
        mu = np.empty(a.shape[1])
        sd = np.empty_like(mu)
        mu[has_data] = np.nanmean(visible[:,has_data],axis=0)
        sd[has_data] = np.nanstd(visible[:,has_data],axis=0)+1e-16
        if not has_data.all():
            mu[~has_data] = np.nanmean(visible)
            sd[~has_data] = np.nanstd(visible)+1e-16
        x = torch.as_tensor((visible-mu)/sd,dtype=torch.float32,device=self.device)
        idx = np.flatnonzero(m)
        self.last_host = self._spill(*a.shape)
        with torch.autocast(self.device.type,enabled=self.device.type!='cpu',dtype=torch.bfloat16):
            z = _staged(self.model,self.means,x,idx,self.tokens,self.last_host,self.query_chunk)
        col = idx % a.shape[1]
        pred = mu[col]+sd[col]*z.float().cpu().numpy()
        if not np.isfinite(pred).all():
            raise FloatingPointError('Nonfinite MatrixFormer prediction')
        return pred


def load(name, seed, device='cuda', **kwargs):
    return FullMatrixFormer(name,seed,device,**kwargs)
