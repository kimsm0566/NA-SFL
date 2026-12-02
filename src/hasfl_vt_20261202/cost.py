"""Per-cut FLOP/byte profile (v2 conventions) and HASFL latency model Eqs.(28)-(39)."""
import numpy as np
import torch
from hasfl_vt_20261202.config import CUTS,SETTINGS


def profile_cuts():
    """Meta-tensor profile of ClientModel/ServerModel for every cut (same counter as v2 system.json)."""
    from models.model import ClientModel,ServerModel
    from simulation.profiles import profile_module
    out={}
    for c in CUTS:
        with torch.device('meta'):
            cm=ClientModel('resnet18_cifar',c);sm=ServerModel('resnet18_cifar',c)
        pc=profile_module(cm,(1,3,32,32));sh=pc['output_shape'][1:];ps=profile_module(sm,tuple([1]+sh))
        assert not pc['unsupported_operations'] and not ps['unsupported_operations']
        out[c]=dict(client_forward_flops_per_sample=pc['forward_flops'],server_forward_flops_per_sample=ps['forward_flops'],
            boundary_shape=sh,activation_bytes_per_sample=4*int(np.prod(sh)),
            client_params=sum(p.numel() for p in cm.parameters()),server_params=sum(p.numel() for p in sm.parameters()),
            client_state_bytes=sum(t.numel()*t.element_size() for t in cm.state_dict().values()))
    return out


class Costs:
    """All quantities per client i, cut c, batch b, link rates in Mbps. Seconds."""
    def __init__(self,system,prof):
        self.s=system;self.p=prof
        self.f=np.array(system['client_tflops'])*1e12;self.fs=system['server_tflops']*1e12
        self.back=system['backward_multiplier'];self.adam=system['adam_flops_per_param'];self.ce=SETTINGS['ce_flops_per_sample']
        assert prof[2]['client_forward_flops_per_sample']==system['client_forward_flops_per_sample']
        assert prof[2]['server_forward_flops_per_sample']==system['server_forward_flops_per_sample']
        assert prof[2]['client_state_bytes']==system['client_model_state_bytes']
        self.total_params=prof[1]['client_params']+prof[1]['server_params']
        g=lambda k:np.array([0.]+[prof[c][k] for c in CUTS],dtype=float)   # index by cut value
        self.cp=g('client_forward_flops_per_sample');self.sp=g('server_forward_flops_per_sample')
        self.act=g('activation_bytes_per_sample');self.cpar=g('client_params');self.delta=g('client_state_bytes')*8

    # affine pieces a + s*b (arrays broadcast over clients / cuts)
    def fp(self,i,c,b):return b*self.cp[c]/self.f[i]                                   # Eq.28
    def ul(self,c,b,ul):return (b*(self.act[c]+17)+24)*8/(ul*1e6)                       # Eq.29 (+v2 metadata)
    def dl(self,c,b,dl):return (b*(self.act[c]+8)+24)*8/(dl*1e6)                        # Eq.32 (+v2 metadata)
    def bp(self,i,c,b):return (self.back*b*self.cp[c]+self.adam*self.cpar[c])/self.f[i]  # Eq.33 (+Adam, v2)
    def server_per_sample(self,c):return ((1+self.back)*self.sp[c]+self.ce)/self.fs     # C_i of Eq.52
    def server(self,cuts,b,Lc):
        """Eqs.30-31 summed over clients + Adam on h_s (once) and every h_{m,i}."""
        cuts=np.asarray(cuts);b=np.asarray(b,float)
        hm=np.sum(self.cpar[Lc]-self.cpar[cuts],axis=-1);hs=self.total_params-self.cpar[Lc]
        return np.sum(b*self.server_per_sample(cuts),axis=-1)+self.adam*(hm+hs)/self.fs
    def model_up(self,c,ul):return self.delta[c]/(ul*1e6)                                # Eq.34 (r_{i,f}=r_i)
    def model_dn(self,c,dl):return self.delta[c]/(dl*1e6)                                # Eq.36
    def lambda_s(self,cuts):cuts=np.asarray(cuts);return len(cuts)*self.delta[cuts].max()-self.delta[cuts].sum()  # Eq.35

    def T_parts(self,cuts,b,links):
        cuts=np.asarray(cuts);b=np.asarray(b,float);n=len(cuts);i=np.arange(n)
        ul=np.array([l['ul_mbps'] for l in links]);dl=np.array([l['dl_mbps'] for l in links]);Lc=int(cuts.max())
        T3=np.max(self.fp(i,cuts,b)+self.ul(cuts,b,ul));T4=np.max(self.dl(cuts,b,dl)+self.bp(i,cuts,b))
        Tsv=float(self.server(cuts,b,Lc))
        # Lambda_s / r_sf = 0: fed server co-located with the main server (v2 has one server)
        T5=np.max(self.model_up(cuts,ul));T6=np.max(self.model_dn(cuts,dl))
        return dict(T3=float(T3),Tserver=Tsv,T4=float(T4),T5=float(T5),T6=float(T6),TS=float(T3+Tsv+T4),TA=float(T5+T6),Lc=Lc,
            lambda_s_bits=float(self.lambda_s(cuts)))

    def describe(self):
        return dict(cuts={c:dict(self.p[c],client_fp_s_per_sample=self.cp[c]/self.f[0],server_s_per_sample=self.server_per_sample(c),
            act_bits_per_sample=self.act[c]*8,model_bits=self.delta[c]) for c in CUTS},total_params=self.total_params)
