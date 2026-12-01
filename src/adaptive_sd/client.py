"""Only change selection in the existing detached-auxiliary retained graph."""
from dataclasses import replace
import numpy as np
import torch
from torch.nn import functional as F
from phase1_difficulty.probe import cpu_scores
from phase25_selective.client import SelectiveClient,SelectedServer
from utils.sflv2 import _timed,_tensor,sflv2_fp32
from adaptive_sd.selection import indices

class AdaptiveClient(SelectiveClient):
    def __init__(self,cid,model,config,settings):
        super().__init__(cid,model,config,'mix80')
        self.settings=settings;self.plan=None

    def set_plan(self,plan):
        if self.pending is not None or self._observer_loss is not None or (self.plan is not None and plan.round<=self.plan.round):raise ValueError('plans only advance at drained round boundaries')
        self.plan=plan

    def prepare_sd_upload(self,job_id,begun,labels):
        pending=self.pending
        if self.plan is None or int(job_id[0])!=self.plan.round:raise RuntimeError('missing/current-round plan')
        if pending is None or pending.job_id!=job_id or pending.version!=self.version or self._prepared:raise RuntimeError('one matching unprepared graph required')
        z=pending.activation;_tensor(labels,self.device,'Adaptive SD labels')
        assert tuple(z.shape[1:])==(128,16,16) and labels.shape==(len(z),) and labels.dtype==torch.long
        self.observer.train();self.observer_optimizer.zero_grad(set_to_none=True)
        with sflv2_fp32():
            def observe():
                logits=self.observer(z.detach())
                return logits,F.cross_entropy(logits,labels,reduction='mean')
            (logits,loss),forward_s=_timed(self.device,observe)
        score=cpu_scores(logits,labels)
        with torch.no_grad():
            p=logits.detach().softmax(1)
            score['entropy']=(-(p*p.clamp_min(1e-12).log()).sum(1)).cpu().numpy()
        if not bool(torch.isfinite(loss)):raise RuntimeError('nonfinite observer loss')
        ratio=self.plan.rates[self.client_id]
        chosen=indices(score['entropy'],ratio,self.plan.policy,job_id,fraction=self.settings.entropy_fraction)
        def select():
            index=torch.as_tensor(chosen,device=self.device,dtype=torch.long)
            selected=z if len(chosen)==len(z) else z.index_select(0,index)
            return index,selected,labels.index_select(0,index)
        (index,selected,selected_labels),selection_s=_timed(self.device,select)
        self.pending=replace(pending,activation=selected)
        self._observer_loss=loss;self._prepared=True
        self.records[tuple(job_id)]=dict(scores=score,selected=chosen,labels=labels.detach().cpu().numpy(),
            forward_cuda_s=forward_s,selection_cuda_s=selection_s,backward_step_cuda_s=None,
            planned_ratio=ratio,plan_observed_through=self.plan.observed_through_round)
        return dict(activation=selected.detach().clone(),labels=selected_labels.detach().clone(),
            selected_indices=index.detach().clone(),sampling_compute_s=selection_s)
