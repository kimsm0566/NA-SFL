"""Bounded A0 diagnostics. Immutable upstream, fixed packets, no controller changes."""
import os,json,time,copy,hashlib,traceback,csv
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from phase1_difficulty.train import dump,sha
from phase25_selective.admission import admit
from phase25_selective import runtime
from nasfl_v2_20261128.train import owner_for
from nasfl_v2_20261128.config import METHODS
from nasfl_v2_20261128.events import simulate
from nasfl_v2_20261128.learning import Executor
from nasfl_v2_20261128.kd import Cache
from nasfl_v2_20261128.evaluation import evaluate
from utils.sflv2 import sflv2_fp32,_optimizer
from utils.na_sfl_train import model_digest
from data.na_sfl_data import load_local_cifar10
from data.data import build_loader

ROOT=Path(__file__).resolve().parent.parent
UP=Path('/workspace/HSFL/src/results/20261128_nasfl_v2_gpu0')
RUN=UP/'main/seed42/V2-A0'
EPOCHS=20
def state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def append(path,row):
    exists=path.exists()
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row));
        if not exists:w.writeheader()
        w.writerow(row)
def status(phase,**kw):dump(ROOT/'status.json',dict(status='running',phase=phase,pid=os.getpid(),updated_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),**kw))
def check_source():
    for rel,h in json.loads((ROOT/'source_sha256.json').read_text()).items():assert sha(ROOT/'source'/rel)==h,rel
    assert sha(RUN/'final_inference_checkpoint.pt')==json.loads((ROOT/'protocol.json').read_text())['checkpoint_sha256']

def owned_eval(owner,data,partition,folder,tag,use_global):
    folder.mkdir(exist_ok=True);rows=[];allparts=[]
    before=[model_digest(n.model) for n in owner.clients]+[model_digest(owner.server.model)]
    flags=[n.model.training for n in owner.clients];sf=owner.server.model.training
    for n in owner.clients:n.model.eval()
    owner.server.model.eval()
    with torch.inference_mode(),sflv2_fp32():
        for cid,ids in enumerate(partition['ids']):
            ids=np.asarray(ids,dtype=np.int64);correct=0;local=0;total=0
            node=owner.clients[cid];node.observer.eval()
            loader=build_loader(np.asarray(data[2])[ids],np.asarray(data[3])[ids],ids,128,False,0,torch.Generator().manual_seed(4242+cid))
            for x,y,sample in loader:
                x=x.to(owner.device);y=y.to(owner.device)
                z=(owner.clients[0].model if use_global else node.model)(x);s=owner.server.model(z);a=node.observer(z)
                correct+=int((s.argmax(1)==y).sum());local+=int((a.argmax(1)==y).sum());total+=len(y)
                allparts.append(dict(sample_id=np.asarray(sample),client_id=np.full(len(y),cid),label=y.cpu().numpy(),server_logits=s.cpu().numpy(),auxiliary_logits=a.cpu().numpy()))
            rows.append(dict(client_id=cid,total=total,server_correct=correct,local_correct=local,server_accuracy=100*correct/total if total else None,local_accuracy=100*local/total if total else None))
    for n,f in zip(owner.clients,flags):n.model.train(f)
    owner.server.model.train(sf)
    assert before==[model_digest(n.model) for n in owner.clients]+[model_digest(owner.server.model)]
    n=sum(r['total'] for r in rows);assert n==10000
    result=dict(server_accuracy=100*sum(r['server_correct'] for r in rows)/n,local_accuracy=100*sum(r['local_correct'] for r in rows)/n,rows=rows)
    dump(folder/(tag+'.json'),result)
    np.savez_compressed(folder/(tag+'.npz'),**{k:np.concatenate([a[k] for a in allparts]) for k in allparts[0]})
    return result

def main():
    check_source();admit(ROOT/'admission.json');runtime.configure(42);os.environ['HSFL_AUX_ARCH']='MLP128'
    cp=torch.load(RUN/'final_inference_checkpoint.pt',map_location='cpu',weights_only=False)
    cfg=copy.deepcopy(cp['config']);cfg['result_path']=str(ROOT);cfg['max_batches_per_client']=None
    owner=owner_for(cfg,ROOT,False);device=owner.device
    assert str(device).startswith('cuda') and torch.cuda.get_device_name(device)=='NVIDIA RTX A5000'
    fresh_server=state(owner.server.model);parts=json.loads((RUN/'partition.json').read_text())['ids'];partition=cp['test_partition'];data=load_local_cifar10(cfg['data_path'])
    def restore():
        for n in owner.clients:
            n.model.load_state_dict(cp['global_client']);n.observer.load_state_dict(cp['auxiliary'][n.client_id]);n.optimizer=_optimizer(n.model,owner.client_optimizer_config);n.observer_optimizer=_optimizer(n.observer,owner.client_optimizer_config)
        owner.server.model.load_state_dict(cp['server']);owner.server.optimizer=_optimizer(owner.server.model,owner.server_optimizer_config)
    restore();status('checkpoint_reproduction')
    target=ROOT/'checkpoint_reproduction';target.mkdir()
    with sflv2_fp32():metrics,_,_=evaluate(owner,data,partition,False,target,100)
    with np.load(RUN/'test_predictions/round100.npz') as a,np.load(target/'test_predictions/round100.npz') as bb:
        errors={k:float(np.abs(a[k]-bb[k]).max()) for k in ['server_logits','auxiliary_logits','entropy']}
        assert all(v==0 for v in errors.values()),errors
    dump(ROOT/'checkpoint_review.json',dict(status='passed',keys=list(cp),local_backbones_available=False,optimizer_available=False,errors=errors,metrics=metrics))

    # One diagnostic continuation; explicitly not a reconstruction of original R100.
    status('pre_post_diagnostic_round')
    restore();batches={}
    for cid in range(10):
        for bid,batch in owner._client_batches(data[0],data[1],np.asarray(parts[cid]),101,cid):batches[cid,bid]=batch
    for n in owner.clients:n.model.train();n.observer.train()
    owner.server.model.train()
    system=json.loads((UP/'inputs/system.json').read_text())
    ex=Executor(owner,batches,101,METHODS['V2-A0'],[Cache() for _ in range(10)])
    with sflv2_fp32():events=simulate(system,system['round_links']['100'],[1.]*10,[128]*23+[56],False,101,False,executor=ex)
    assert len(ex.server_sequence)==240 and not ex.packets
    pre_dir=ROOT/'pre_post';pre_dir.mkdir();torch.save(dict(local=[state(n.model) for n in owner.clients],server=state(owner.server.model)),pre_dir/'pre_aggregation.pt')
    server_hash=model_digest(owner.server.model)
    pre=owned_eval(owner,data,partition,pre_dir,'pre_fedavg',False)
    owner._aggregate([3000]*10,101)
    post=owned_eval(owner,data,partition,pre_dir,'post_fedavg',True)
    assert model_digest(owner.server.model)==server_hash
    dump(pre_dir/'comparison.json',dict(pre_server=pre['server_accuracy'],post_server=post['server_accuracy'],post_minus_pre_pp=post['server_accuracy']-pre['server_accuracy'],pre_local=pre['local_accuracy'],post_local=post['local_accuracy'],limitations='R101 diagnostic continuation from R100 weights; all optimizers reset; R100 network trace reused; not original R100 pre-FedAvg measurement',same_server=True))

    # Fixed feature pool from R100 Global Backbone in eval mode; one augmentation per sample.
    restore();status('fixed_feature_generation');fixed_hash=model_digest(owner.clients[0].model)
    for n in owner.clients:n.model.eval()
    backbone=owner.clients[0].model;backbone.requires_grad_(False)
    packets={};cache=ROOT/'fixed_packets';cache.mkdir();input_rows=[]
    with torch.inference_mode(),sflv2_fp32():
        for cid in range(10):
            for bid,(x,y,ids) in owner._client_batches(data[0],data[1],np.asarray(parts[cid]),100,cid):
                z=backbone(x.to(device)).cpu().clone();packets[cid,bid]=(z,y.clone());torch.save(dict(sd=z,labels=y,sample_ids=ids),cache/f'c{cid}_b{bid:02d}.pt')
                input_rows.append(dict(client_id=cid,batch_id=bid,sample_ids=ids.tolist(),sd_sha256=hashlib.sha256(z.numpy().tobytes()).hexdigest()))
    assert len(packets)==240 and sum(len(y) for z,y in packets.values())==30000
    dump(ROOT/'fixed_packet_manifest.json',input_rows)
    oldevents=json.loads((RUN/'rounds/100/events.json').read_text());fcfs=[tuple(x) for x in oldevents['server_order']]
    assert set(fcfs)==set(packets) and len(fcfs)==240
    dump(ROOT/'fcfs_order.json',fcfs)
    tests=[]
    with torch.inference_mode(),sflv2_fp32():
        for cid,ids in enumerate(partition['ids']):
            ids=np.asarray(ids,dtype=np.int64)
            loader=build_loader(np.asarray(data[2])[ids],np.asarray(data[3])[ids],ids,128,False,0,torch.Generator().manual_seed(4242+cid))
            for x,y,ids in loader:tests.append((backbone(x.to(device)).cpu().clone(),y.clone()))
    server=owner.server.model
    def accuracy():
        server.eval();correct=0;count=0;loss=0.
        with torch.inference_mode(),sflv2_fp32():
            for z,y in tests:
                y=y.to(device);logits=server(z.to(device));correct+=int((logits.argmax(1)==y).sum());count+=len(y);loss+=float(F.cross_entropy(logits,y,reduction='sum'))
        assert count==10000
        return 100*correct/count,loss/count
    # Smoke validation: server-only update, no feature gradient; restore before comparisons.
    server.load_state_dict(cp['server']);opt=_optimizer(server,owner.server_optimizer_config);server.train()
    z,y=packets[fcfs[0]];z=z.to(device);y=y.to(device);before=model_digest(server)
    with sflv2_fp32():
        opt.zero_grad(set_to_none=True);loss=F.cross_entropy(server(z),y);loss.backward();assert not z.requires_grad and z.grad is None;opt.step()
    assert model_digest(server)!=before and model_digest(backbone)==fixed_hash
    dump(ROOT/'smoke_review.json',dict(status='passed',server_updated=True,backbone_unchanged=True,SD_gradient=False,packets=240,samples=30000,test_samples=10000,feature_pool='fixed eval backbone, one augmentation/sample, same packets all arms'))
    rows=[]
    for init in ['existing','fresh']:
        for ordering in ['shuffled','fcfs']:
            name=init+'_'+ordering;dest=ROOT/name;dest.mkdir();server.load_state_dict(cp['server'] if init=='existing' else fresh_server);opt=_optimizer(server,owner.server_optimizer_config)
            start_hash=model_digest(server);origin=time.perf_counter();acc,ce=accuracy()
            row=dict(condition=name,epoch=0,updates=0,train_samples=0,server_accuracy=acc,test_ce=ce,train_ce=None,wall_s=0.);rows.append(row);append(ROOT/'metrics.csv',row)
            if init=='existing':assert abs(acc-metrics['server_only_accuracy'])<1e-10
            for epoch in range(1,EPOCHS+1):
                check_source();status('frozen_server_training',condition=name,epoch=epoch,completed_epochs=epoch-1,total_epochs=EPOCHS)
                order=list(fcfs)
                if ordering=='shuffled':order=[fcfs[int(i)] for i in np.random.default_rng(420000+epoch).permutation(240)]
                dump(dest/f'order_epoch{epoch:02d}.json',order)
                server.train();train_loss=0.;seen=0
                with sflv2_fp32():
                    for key in order:
                        z,y=packets[key];z=z.to(device);y=y.to(device);opt.zero_grad(set_to_none=True);logits=server(z);loss=F.cross_entropy(logits,y);assert torch.isfinite(loss);loss.backward();opt.step();train_loss+=float(loss.detach())*len(y);seen+=len(y)
                assert seen==30000 and model_digest(backbone)==fixed_hash
                acc,ce=accuracy();row=dict(condition=name,epoch=epoch,updates=epoch*240,train_samples=epoch*30000,server_accuracy=acc,test_ce=ce,train_ce=train_loss/seen,wall_s=time.perf_counter()-origin);rows.append(row);append(ROOT/'metrics.csv',row)
                status('frozen_server_training',condition=name,epoch=epoch,completed_epochs=epoch,total_epochs=EPOCHS,latest_accuracy=acc)
            torch.save(dict(server=state(server),backbone=cp['global_client'],epochs=EPOCHS,optimizer='reset Adam; no resume'),dest/'final_checkpoint.pt')
            dump(dest/'review.json',dict(status='passed',initial_server_hash=start_hash,final_server_hash=model_digest(server),updates=4800,samples=600000,backbone_unchanged=True))
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frame=pd.DataFrame(rows);summary=[];fig,ax=plt.subplots(figsize=(10,5))
    for name,g in frame.groupby('condition'):
        ax.plot(g.updates,g.server_accuracy,label=name);summary.append(dict(condition=name,initial=float(g.server_accuracy.iloc[0]),final=float(g.server_accuracy.iloc[-1]),last5=float(g.server_accuracy.tail(5).mean()),best=float(g.server_accuracy.max())))
    ax.axhline(metrics['server_only_accuracy'],color='gray',ls='--',label='A0 R100');ax.set(xlabel='Server optimizer updates (fixed Backbone)',ylabel='Full-Server Test Accuracy (%)',title='A0 frozen representation diagnostics');ax.legend();ax.grid(alpha=.2);fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(ROOT/('frozen_accuracy_updates.'+ext),dpi=160)
    pd.DataFrame(summary).to_csv(ROOT/'summary.csv',index=False);check_source()
    dump(ROOT/'completion_review.json',dict(status='passed',conditions=4,epochs_each=20,updates_each=4800,backbone_unchanged=True,pre_post_same_server=True,no_test_feedback=True,automatic_followup=False,source_and_checkpoint_preserved=True))
    dump(ROOT/'status.json',dict(status='completed',finished_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),pre_post_rounds=1,frozen_conditions=4,epochs_each=20))
if __name__=='__main__':
    try:main()
    except BaseException as e:
        dump(ROOT/'status.json',dict(status='failed',error=repr(e),traceback=traceback.format_exc(),automatic_retry=False));raise
