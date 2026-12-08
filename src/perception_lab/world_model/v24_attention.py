"""Factorized patch attention for the V2.4 compute/mask preflight, before decoding."""
import torch
from torch import nn
from torch.nn import functional as F


class TokenBlock(nn.Module):
    def __init__(self, width=128, heads=4, dropout=.1):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.pre = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width),
                                nn.GELU(), nn.Dropout(dropout), nn.Linear(2*width, width))

    def forward(self, x, valid, causal=False):
        n, length, width = x.shape
        q, k, v = self.qkv(self.pre(x)).reshape(n,length,3,self.heads,width//self.heads).permute(2,0,3,1,4)
        allowed = valid[:,None,None,:]
        if causal:
            allowed = allowed & torch.ones(length,length,device=x.device,dtype=torch.bool).tril()
        # If there are no valid keys the query is also invalid. Use a finite
        # dummy attention row and zero the result, including residual and biases.
        first = torch.arange(length,device=x.device)==0
        allowed = allowed | (~allowed.any(-1,keepdim=True) & first)
        out = F.scaled_dot_product_attention(q,k,v,attn_mask=allowed,
                                             dropout_p=self.dropout if self.training else 0.)
        x = x + self.out(out.transpose(1,2).reshape(n,length,width))
        return (x + self.ff(x)).masked_fill(~valid[...,None],0.)


class FactorizedPatchPreflight(nn.Module):
    """Accept CNN BEV stems (B,T,M,C,H,W) and causal sensor support (B,T,M,H,W).

    Returns a token grid for each historical prefix. The observed-time bounds do
    not replace per-sensor availability checks when attaching a real data loader.
    """
    def __init__(self, modalities=3, stem_channels=16, stem_hw=40, patch=4, width=128,
                 heads=4, spatial=2, temporal=2, dropout=.1):
        super().__init__()
        if modalities not in (1,3) or stem_hw%patch or width%heads or min(stem_hw,patch,width,heads)<1:
            raise ValueError("Unsupported modality, patch or attention dimensions")
        self.modalities, self.patch, self.stem_hw = modalities, patch, stem_hw
        self.encode = nn.Conv2d(stem_channels,width,patch,stride=patch)
        self.positions = nn.Parameter(torch.empty((stem_hw//patch)**2,width))
        self.sensors = nn.Parameter(torch.empty(modalities,1,width))
        nn.init.normal_(self.positions,std=.02)
        nn.init.normal_(self.sensors,std=.02)
        self.time = nn.Linear(1,width)
        self.spatial = nn.ModuleList(TokenBlock(width,heads,dropout) for _ in range(spatial))
        self.temporal = nn.ModuleList(TokenBlock(width,heads,dropout) for _ in range(temporal))
        self.fusion = TokenBlock(width,heads,dropout) if modalities>1 else None

    def forward(self, stems, valid, seconds_from_anchor):
        b,t,m,c,h,w=stems.shape
        if (m!=self.modalities or (h,w)!=(self.stem_hw,self.stem_hw) or
                valid.shape!=(b,t,m,h,w) or valid.dtype!=torch.bool or seconds_from_anchor.shape!=(b,t)):
            raise ValueError("Incompatible BEV stems, support or timestamp shape")
        if (not torch.isfinite(seconds_from_anchor).all() or (seconds_from_anchor>0).any() or
                (seconds_from_anchor.diff(dim=1)<=0).any() or (seconds_from_anchor[:,-1]!=0).any()):
            raise ValueError("Historical timestamps must increase to the anchor without future inputs")
        x=self.encode(stems.masked_fill(~valid[:,:,:,None],0.).reshape(b*t*m,c,h,w))
        x=x.flatten(2).transpose(1,2)
        p,d=x.shape[1:]
        mask=F.max_pool2d(valid.reshape(-1,1,h,w).float(),self.patch).reshape(b,t,m,p).bool()
        x=x.reshape(b,t,m,p,d)+self.positions+self.sensors+self.time(seconds_from_anchor[...,None])[:,:,None,None,:]
        x=x.masked_fill(~mask[...,None],0.)
        x=x.reshape(-1,p,d)
        for block in self.spatial:
            x=block(x,mask.reshape(-1,p))
        x=x.reshape(b,t,m,p,d).permute(0,2,3,1,4).reshape(-1,t,d)
        time_mask=mask.permute(0,2,3,1).reshape(-1,t)
        for block in self.temporal:
            x=block(x,time_mask,causal=True)
        x=x.reshape(b,m,p,t,d).permute(0,3,2,1,4)
        sensor_mask=mask.transpose(2,3)
        if self.fusion is not None:
            x=self.fusion(x.reshape(-1,m,d),sensor_mask.reshape(-1,m)).reshape(b,t,p,m,d)
        # Sensor evidence can be absent in every modality at a patch.
        return x.sum(3)/sensor_mask.sum(3,keepdim=True).clamp_min(1)
