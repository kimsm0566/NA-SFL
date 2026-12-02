"""FedOptima FLOP/byte model on top of the v2 system.json conventions."""
import torch
from nasfl_v2_20261128.cost import wire
from fedoptima_vt_20261202.config import SETTINGS


def auxiliary_network():
    from fedoptima_vt_20261202.modules import AuxiliaryNetwork
    return AuxiliaryNetwork


def profile_auxiliary():
    """Same as reference_external/FedOptima/hsfl/runtime.profile_auxiliary (meta tensors)."""
    from simulation.profiles import profile_module
    Aux=auxiliary_network()
    with torch.device('meta'):model=Aux()
    p=profile_module(model,(1,128,16,16));assert not p['unsupported_operations'],p['unsupported_operations']
    state=model.state_dict()
    return dict(forward_flops_per_sample=p['forward_flops'],params=sum(x.numel() for x in model.parameters()),
        state_bytes=sum(t.numel()*t.element_size() for t in state.values()),
        floating_state_elements=sum(t.numel() for t in state.values() if t.is_floating_point()),
        output_shape=p['output_shape'],flops_convention=p['flops_convention'])


class Costs:
    """All times in virtual seconds. Client: FLOPs/client_tflops[cid]; Server: FLOPs/server_tflops."""
    def __init__(self,system,aux):
        self.s=system;self.aux=aux
        self.cp=system['client_forward_flops_per_sample'];self.ap=aux['forward_flops_per_sample']
        self.sp=system['server_forward_flops_per_sample'];self.back=system['backward_multiplier']
        self.adam=system['adam_flops_per_param'];self.ce=SETTINGS['ce_flops_per_sample']

    def client_forward_flops(self,n):return n*self.cp
    def client_rest_flops(self,n):
        # Aux forward + CE + backward(Aux+Client) + Adam(Client+Aux)
        return (n*self.ap+self.ce*n+self.back*n*(self.cp+self.ap)
                +self.adam*(self.s['client_params']+self.aux['params']))
    def server_step_flops(self,m):
        # v2 decoupled server formula (incl. saved input-gradient term) without v2 monitoring (+4m)
        return ((1+self.back)*m*self.sp-m*self.s['saved_server_input_gradient_flops_per_sample']
                +self.adam*self.s['server_params']+self.ce*m)
    def aggregation_flops(self):
        return SETTINGS['aggregation_flops_per_element']*(self.s['client_floating_state_elements']+self.aux['floating_state_elements'])

    def client_forward_s(self,cid,n):return self.client_forward_flops(n)/(self.s['client_tflops'][cid]*1e12)
    def client_rest_s(self,cid,n):return self.client_rest_flops(n)/(self.s['client_tflops'][cid]*1e12)
    def server_step_s(self,m):return self.server_step_flops(m)/(self.s['server_tflops']*1e12)
    def aggregation_s(self):return self.aggregation_flops()/(self.s['server_tflops']*1e12)
    def sd_bytes(self,m):
        # SD FP32 + v2 metadata (int64 labels + int64 IDs + 1B flag/sample + 24B header), as SplitFed upload
        return wire(m,False,coupled=True)['upload_bytes']
    def model_bytes(self):return self.s['client_model_state_bytes']+self.aux['state_bytes']
    def link(self,round_id,cid):return self.s['round_links'][str(round_id)][cid]
    def describe(self):
        return dict(client_forward_flops_per_sample=self.cp,aux_forward_flops_per_sample=self.ap,
            client_rest_flops_128=self.client_rest_flops(128),server_step_flops_128=self.server_step_flops(128),
            server_step_s_128=self.server_step_s(128),aggregation_flops=self.aggregation_flops(),
            aggregation_s=self.aggregation_s(),sd_bytes_128=self.sd_bytes(128),sd_bytes_56=self.sd_bytes(56),
            model_bytes=self.model_bytes(),client_iteration_s_128=[self.client_forward_s(c,128)+self.client_rest_s(c,128) for c in range(len(self.s['client_tflops']))])
