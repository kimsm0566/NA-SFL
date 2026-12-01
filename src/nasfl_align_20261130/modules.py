"""Simplex ETF, Aux variants and the ETF Server classifier."""
import math
from collections import OrderedDict
import torch
from torch import nn
from torch.nn import functional as F


def simplex_etf(classes=10,dim=512,seed=0):
    """M=sqrt(K/(K-1)) U (I-11^T/K); U: dim x K orthonormal (QR of a seeded Gaussian)."""
    g=torch.Generator().manual_seed(int(seed))
    u,_=torch.linalg.qr(torch.randn(dim,classes,generator=g,dtype=torch.float64))
    k=classes;center=torch.eye(k,dtype=torch.float64)-torch.full((k,k),1./k,dtype=torch.float64)
    return (math.sqrt(k/(k-1))*u@center).float().contiguous()


class ETFHead(nn.Module):
    """Fixed simplex ETF classifier with L2-normalized input and a learnable log-scale."""
    def __init__(self,etf,initial_scale=10.,learnable_scale=True):
        super().__init__()
        self.register_buffer('etf',etf.detach().clone())
        value=torch.tensor(math.log(initial_scale),dtype=torch.float32)
        if learnable_scale:self.log_scale=nn.Parameter(value)
        else:self.register_buffer('log_scale',value)
    def forward(self,h):return self.log_scale.exp()*F.normalize(h,dim=1)@self.etf


def _body(kind):
    if kind=='tiny':return nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(1)),128
    conv={'small':nn.Conv2d(128,256,1,bias=False),
          'medium':nn.Conv2d(128,256,3,stride=2,padding=1,bias=False),
          'medium_pool2':nn.Conv2d(128,256,3,stride=2,padding=1,bias=False)}[kind]
    pool=2 if kind=='medium_pool2' else 1
    return nn.Sequential(conv,nn.BatchNorm2d(256),nn.ReLU(inplace=False),nn.AdaptiveAvgPool2d(pool),nn.Flatten(1)),256*pool*pool


class ConvAux(nn.Module):
    """body -> Linear(->512) projection -> head (linear 512->10 or fixed ETF)."""
    def __init__(self,kind,head,etf=None,initial_scale=10.,learnable_scale=True):
        super().__init__()
        self.body,width=_body(kind);self.proj=nn.Linear(width,512)
        if head=='etf':self.head=ETFHead(etf,initial_scale,learnable_scale)
        elif head=='linear':self.head=nn.Linear(512,10)
        else:raise ValueError(head)
    def forward(self,z):return self.head(self.proj(self.body(z)))


def build_aux(method,etf=None,etf_cfg=None):
    if method['aux']=='MLP128':
        assert method['head']=='linear'
        from lightweight_aux.architectures import build_auxiliary
        return build_auxiliary('MLP128')
    c=etf_cfg or {}
    return ConvAux(method['aux'],method['head'],etf,c.get('initial_scale',10.),c.get('learnable_scale',True))


def etf_server_classifier(etf,etf_cfg):
    """Replaces Sequential(fc=Linear(512,10)). ReLU'd avgpool features are non-negative,
    so a learnable projection precedes the normalized ETF (as in FedETF)."""
    return nn.Sequential(OrderedDict(proj=nn.Linear(512,512),
        etf=ETFHead(etf,etf_cfg['initial_scale'],etf_cfg['learnable_scale'])))


def fixed_keys(state):
    """Fixed ETF buffers are known to every party: never averaged nor transmitted."""
    return [k for k in state if k.endswith('.etf') or k=='etf']


def transmitted_state(module):
    state=module.state_dict();skip=set(fixed_keys(state))
    return {k:v for k,v in state.items() if k not in skip}
