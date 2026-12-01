"""Use the native SD-only dispatcher hook and unchanged SFLV2 completion."""
from dataclasses import replace
import numpy as np
import torch
from torch.nn import functional as F
from phase1_difficulty.probe import ResidualAux,cpu_scores
from phase25_selective.selection import indices
from phase25_selective.runtime import seed
from utils.sflv2 import SFLV2Client,SFLV2Server,_optimizer,_timed,_tensor,sflv2_fp32

class SelectiveClient(SFLV2Client):
    def __init__(self,cid,model,config,mode):
        super().__init__(cid,model,config)
        self.mode=mode;self.gradient_mode='server'
        # Native FedAvg resets auxiliary_optimizer if auxiliary_head is non-None.
        # Observers live separately so neither their weights nor Adam is reset.
        self.auxiliary_head=self.auxiliary_optimizer=None
        before=torch.random.get_rng_state().clone();cbefore=torch.cuda.get_rng_state(self.device).clone()
        with torch.random.fork_rng(devices=[self.device.index]):
            torch.manual_seed(seed('aux_initialization',cid,'B'))
            torch.cuda.manual_seed(seed('aux_initialization',cid,'B'))
            self.observer=ResidualAux().to(self.device)
        assert torch.equal(before,torch.random.get_rng_state()) and torch.equal(cbefore,torch.cuda.get_rng_state(self.device))
        self.observer_optimizer=_optimizer(self.observer,config)
        self.records={};self._observer_loss=None;self._prepared=False;self.observer_steps=0

    def begin(self,job_id,images):
        if self._observer_loss is not None:raise RuntimeError('unconsumed auxiliary graph')
        self._prepared=False
        return super().begin(job_id,images)

    def prepare_sd_upload(self,job_id,begun,labels):
        pending=self.pending
        if pending is None or pending.job_id!=job_id or pending.version!=self.version or self._prepared:
            raise RuntimeError('selection requires one matching, unprepared retained graph')
        z=pending.activation;_tensor(labels,self.device,'Phase2.5 labels')
        assert tuple(z.shape[1:])==(128,16,16) and labels.shape==(len(z),) and labels.dtype==torch.long
        self.observer.train();self.observer_optimizer.zero_grad(set_to_none=True)
        with sflv2_fp32():
            def observe():
                logits=self.observer(z.detach())
                return logits,F.cross_entropy(logits,labels,reduction='mean')
            (logits,loss),forward_s=_timed(self.device,observe)
        score=cpu_scores(logits,labels)
        with torch.no_grad():
            probability=logits.detach().softmax(1)
            score['entropy']=(-(probability*probability.clamp_min(1e-12).log()).sum(1)).cpu().numpy()
        if not bool(torch.isfinite(loss)):raise RuntimeError('nonfinite observer CE')
        chosen=indices(self.mode,int(job_id[0]),job_id,score['ce'],score['entropy'])
        def select():
            index=torch.as_tensor(chosen,device=self.device,dtype=torch.long)
            selected=z if len(chosen)==len(z) else z.index_select(0,index)
            return index,selected,labels.index_select(0,index)
        (index,selected,selected_labels),selection_s=_timed(self.device,select)
        self.pending=replace(pending,activation=selected)
        self._observer_loss=loss;self._prepared=True
        self.records[tuple(job_id)]=dict(scores=score,selected=chosen,labels=labels.detach().cpu().numpy(),
            forward_cuda_s=forward_s,selection_cuda_s=selection_s,backward_step_cuda_s=None)
        return dict(activation=selected.detach().clone(),labels=selected_labels.detach().clone(),
            selected_indices=index.detach().clone(),sampling_compute_s=selection_s)

    def auxiliary_step(self,job_id,labels):
        if self._observer_loss is None or not self._prepared:raise RuntimeError('missing pre-selection auxiliary forward')
        loss=self._observer_loss
        def update():loss.backward();self.observer_optimizer.step()
        with sflv2_fp32():_,elapsed=_timed(self.device,update)
        self.observer_optimizer.zero_grad(set_to_none=True)
        self._observer_loss=None;self.observer_steps+=1
        self.records[tuple(job_id)]['backward_step_cuda_s']=elapsed
        return dict(loss=float(loss.detach()),cuda_s=elapsed,samples=len(labels))

    def complete(self,job_id,gradient):
        if self._observer_loss is not None:raise RuntimeError('auxiliary step must finish before Client completion')
        # pending.activation is the index_select view of the original B-sample
        # forward graph. Native completion applies mean-CE gradient verbatim.
        return super().complete(job_id,gradient)

class SelectedServer(SFLV2Server):
    """Count only real selected inputs; no full-batch oracle or extra forward."""
    def __init__(self,model,config):
        super().__init__(model,config);self.inputs=[]
    def process(self,job_id,activation,labels,*,return_cut_gradient=True):
        assert return_cut_gradient and activation.shape[0]==len(labels)
        result=super().process(job_id,activation,labels,return_cut_gradient=True)
        self.inputs.append(dict(job_id=list(job_id),samples=len(labels),shape=list(activation.shape),
            dtype=str(activation.dtype),sd_bytes=activation.numel()*activation.element_size(),
            gradient_bytes=result['cut_gradient'].numel()*result['cut_gradient'].element_size()))
        return result
