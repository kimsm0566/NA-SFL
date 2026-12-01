def distill(student,teacher,labels,temperature=2.,enabled=True):
    import torch
    import torch.nn.functional as F
    assert student.shape==teacher.shape
    mask=(teacher.detach().argmax(1)==labels) if enabled else torch.zeros(len(labels),dtype=torch.bool,device=labels.device)
    count=int(mask.sum())
    if count==0:return student.sum()*0.,0
    value=temperature**2*F.kl_div(F.log_softmax(student[mask]/temperature,1),
        F.softmax(teacher[mask].detach()/temperature,1),reduction='batchmean')
    return value,count

class Cache:
    def __init__(self):self.previous={};self.current={};self.round=0
    def begin(self,rid):
        assert rid==self.round+1 and not self.current
        self.round=rid
        assert all(v['round_id']==rid-1 for v in self.previous.values())
    def put(self,ids,logits,rid):
        assert rid==self.round
        for sample,logit in zip(ids,logits.detach().cpu()):
            self.current[int(sample)]=dict(round_id=rid,server_logits=logit.clone())
    def targets(self,ids,device):
        import torch
        pairs=[(i,self.previous[int(sample)]) for i,sample in enumerate(ids)
               if int(sample) in self.previous and self.previous[int(sample)]['round_id']==self.round-1]
        if not pairs:return torch.empty(0,dtype=torch.long,device=device),None
        return torch.tensor([i for i,_ in pairs],device=device),torch.stack([x['server_logits'] for _,x in pairs]).to(device)
    def rotate(self):
        self.previous=self.current;self.current={}
