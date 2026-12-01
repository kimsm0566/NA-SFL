"""Deterministic online FCFS callbacks. Independent compute/UL/DL resources."""
import heapq
from nasfl_v2_20261128.cost import costs,wire
from nasfl_v2_20261128.selection import budgets

def simulate(system,links,ratios,sizes,mkd,rid,coupled=False,executor=None,estimates=None):
    nclients=len(ratios);events=[];serial=0;queue=[];server_busy=False;rows={}
    ul=[0.]*nclients;dl=[0.]*nclients;compute=[0.]*nclients;last=[0.]*nclients
    allocations=[budgets(r,sizes) for r in ratios]
    def push(t,priority,cid,bid,kind):
        nonlocal serial
        serial+=1;heapq.heappush(events,(float(t),priority,cid,bid,serial,kind))
    def start_local(cid,bid,t):
        b=sizes[bid];m=allocations[cid][0][bid]
        mon=0 if coupled else allocations[cid][1][bid]
        kc=round(b*estimates[cid][0]) if estimates else (b if mkd and rid>=3 else 0)
        ks=round(m*estimates[cid][1]) if estimates else (m if mkd and rid>=3 else 0)
        f=costs(system,b,m,mkd and rid>=3,coupled,kc,ks)
        w=wire(m,mkd,coupled) if m else {k:0 for k in wire(0,mkd,coupled)}
        row=dict(round=rid,client_id=cid,batch_id=bid,samples=b,server_samples=m,monitoring_budget=mon,
            client_forward_start_s=t,client_forward_end_s=t+f['forward']/(system['client_tflops'][cid]*1e12),
            kd_s2a_cost_count=kc,kd_a2s_cost_count=ks,**w)
        rows[cid,bid]=row;push(row['client_forward_end_s'],2,cid,bid,'forward')
    def start_server(now):
        nonlocal server_busy
        if server_busy or not queue:return
        arrival,cid,bid=heapq.heappop(queue);r=rows[cid,bid];server_busy=True
        r['server_start_s']=now;r['server_queue_wait_s']=now-arrival
        meta=executor.server(r) if executor else {}
        if meta:r['kd_a2s_cost_count']=meta.get('kd_a2s_count',0)
        f=costs(system,r['samples'],r['server_samples'],mkd and rid>=3,coupled,
            r['kd_s2a_cost_count'],r['kd_a2s_cost_count'])
        r['server_compute_s']=f['server']/(system['server_tflops']*1e12)
        r['server_end_s']=now+r['server_compute_s'];push(r['server_end_s'],0,cid,bid,'server_done')
    for cid in range(nclients):start_local(cid,0,0.)
    order=[]
    while events:
        t,_,cid,bid,_,kind=heapq.heappop(events);r=rows[cid,bid]
        if kind=='forward':
            meta=executor.client(r) if executor else {}
            if meta:r['kd_s2a_cost_count']=meta.get('kd_s2a_count',0)
            f=costs(system,r['samples'],r['server_samples'],mkd and rid>=3,coupled,r['kd_s2a_cost_count'],r['kd_a2s_cost_count'])
            r['client_backward_s']=f['backward']/(system['client_tflops'][cid]*1e12)
            if not coupled:
                r['client_compute_done_s']=t+r['client_backward_s'];compute[cid]=r['client_compute_done_s']
                if bid+1<len(sizes):start_local(cid,bid+1,r['client_compute_done_s'])
            if r['server_samples']:
                r['upload_start_s']=max(t,ul[cid]);r['client_upload_queue_wait_s']=r['upload_start_s']-t
                ul[cid]=r['upload_start_s']+r['upload_bytes']*8/(links[cid]['ul_mbps']*1e6)
                r['upload_tx_end_s']=ul[cid];r['sd_receive_complete_s']=ul[cid]+system['propagation_s']
                push(r['sd_receive_complete_s'],1,cid,bid,'arrival')
            else:
                for k in ['upload_start_s','upload_tx_end_s','sd_receive_complete_s','server_start_s','server_end_s','download_start_s','download_end_s']:r[k]=t
                r.update(server_compute_s=0.,server_queue_wait_s=0.,client_upload_queue_wait_s=0.)
        elif kind=='arrival':
            heapq.heappush(queue,(t,cid,bid));start_server(t)
        elif kind=='server_done':
            order.append((cid,bid));server_busy=False
            r['download_start_s']=max(t,dl[cid])
            dl[cid]=r['download_start_s']+r['download_bytes']*8/(links[cid]['dl_mbps']*1e6)
            r['download_end_s']=dl[cid]+(system['propagation_s'] if r['download_bytes'] else 0.)
            if r['download_bytes']:push(r['download_end_s'],0,cid,bid,'response')
            else:last[cid]=max(last[cid],t)
            start_server(t)
        elif kind=='response':
            if executor:executor.response(r)
            last[cid]=max(last[cid],t)
            if coupled:
                r['client_compute_done_s']=t+r['client_backward_s'];compute[cid]=r['client_compute_done_s']
                if bid+1<len(sizes):start_local(cid,bid+1,compute[cid])
    assert not queue and not server_busy
    jobs=[rows[k] for k in sorted(rows)];completion=[max(compute[i],last[i]) for i in range(nclients)]
    horizon=max(completion);agg=aggregation(system,links,nclients)
    assert len(jobs)==nclients*len(sizes)
    return dict(jobs=jobs,server_order=[list(x) for x in order],client_completion=completion,
        training_time=horizon,aggregation=agg,round_time=horizon+agg['total_s'],
        server_busy_s=sum(r['server_compute_s'] for r in jobs),
        total_server_queue_wait_s=sum(r['server_queue_wait_s'] for r in jobs))

def aggregation(s,links,n):
    b=s['client_model_state_bytes'];floating=s['client_floating_state_elements']
    upload=max(b*8/(x['ul_mbps']*1e6) for x in links);broadcast=max(b*8/(x['dl_mbps']*1e6) for x in links)
    fedavg=floating*(2*n-1)/(s['server_tflops']*1e12)
    return dict(model_upload_s=upload,model_broadcast_s=broadcast,fedavg_s=fedavg,total_s=upload+broadcast+fedavg)

def slack(minimum,predict,step=.01,epsilon=1e-9):
    target=predict(minimum);final=list(minimum);time=target;accepted=0;calls=1
    while True:
        candidates=[]
        for cid,value in enumerate(final):
            if value>=1.-1e-12:continue
            proposal=list(final);proposal[cid]=min(1.,round(value+step,12))
            t=predict(proposal);calls+=1
            if t<=target+epsilon:candidates.append((t-time,cid,t,proposal))
        if not candidates:break
        _,_,time,final=min(candidates,key=lambda x:(x[0],x[1]));accepted+=1
    assert time<=target+epsilon and all(m<=f<=1 for m,f in zip(minimum,final))
    return final,dict(target_round_time=target,predicted_round_time=time,search_evaluations=calls,accepted_slack_steps=accepted)
