"""Deterministic discrete-event model of FedOptima (no global barrier).

Heap entries are (time, priority, serial, kind, payload). GPU work is executed by
`executor` callbacks in event order:
  * client_step(cid, epoch, idx)  at the start of a client iteration (forward, SD
    snapshot taken BEFORE the step, Aux F/B, Client+Aux Adam); returns the SD handle.
  * drop_sd(handle)               SD not uploaded (no credit at forward end).
  * snapshot_model(cid)           at aggregation upload (state AFTER the 24th step).
  * aggregate(cid, handle)        FedAsync at the Server, returns (global handle, info).
  * load_global(cid, handle)      when the global model download arrives.
  * server_step(parts)            one Server F/B/Adam on the 128 counter-scheduled samples.
  * round_end(rid, t, stats)      evaluation hook (does not advance virtual time).

Resources: each client has its own compute (one iteration at a time), an
independent UL FIFO and DL FIFO; the Server is a single worker.
"""
import heapq

# Priorities for equal-time events (lower first).
P_SERVER_DONE, P_TX_END, P_ARRIVE, P_FORWARD_END, P_ITER_END = 0, 1, 2, 3, 4


class NullExecutor:
    """GPU-free executor for tests: handles are integers / tuples."""
    def __init__(self):self.n=0;self.log=[]
    def client_step(self,cid,epoch,idx,size):
        self.n+=1;self.log.append(('client',cid,epoch,idx));return ('sd',cid,epoch,idx,size)
    def drop_sd(self,h):self.log.append(('drop',)+h[1:4])
    def snapshot_model(self,cid):self.log.append(('snap',cid));return ('model',cid)
    def aggregate(self,cid,h,info):self.log.append(('agg',cid,info['difference']));return ('global',cid)
    def load_global(self,cid,h):self.log.append(('load',cid))
    def server_step(self,parts):self.log.append(('server',tuple((c,o,n) for c,_,o,n in parts)));return {}
    def round_end(self,rid,t,stats):self.log.append(('round',rid,round(t,9)))


def fedasync_alpha(difference,alpha=.9,a=10,b=4):
    """node/async_server_model.py fedasync_aggregation."""
    staleness=1 if difference<=b else 1/(a*(difference-b)+1)
    return alpha*staleness,staleness


def counter_batch(buffers,counter,batch_size):
    """communication/task_scheduler.get_activation_counter.

    buffers[c]: list of [handle, offset, size] (FIFO, mutated in place).
    counter[c]: cumulative received samples (never decreased on consumption).
    Returns parts [(cid, handle, offset, count)] or None if fewer than batch_size buffered.
    """
    avail=[sum(x[2] for x in b) for b in buffers]
    if sum(avail)<batch_size:return None
    parts=[];got=0
    while got<batch_size:
        # proxy_counter.index(min(...)) over clients that have buffered data -> ties to lowest id
        cid=min((counter[c],c) for c in range(len(buffers)) if avail[c]>0)[1]
        need=batch_size-got
        while need and buffers[cid]:
            item=buffers[cid][0];take=min(need,item[2])
            parts.append((cid,item[0],item[1],take))
            item[1]+=take;item[2]-=take;need-=take;got+=take;avail[cid]-=take
            if item[2]==0:buffers[cid].pop(0)
    # merge consecutive pieces of the same handle are not needed; keep explicit parts
    return parts


class Simulator:
    def __init__(self,costs,executor,n_clients=10,sizes=(128,)*23+(56,),batch_size=128,aggregation_frequency=24,
                 act_buffer=1,rounds=100,round_visits=30000,propagation_s=0.,fedasync=None,max_round_link=None,stop_time=None):
        self.c=costs;self.x=executor;self.n=n_clients;self.sizes=list(sizes);self.B=batch_size
        self.F=aggregation_frequency;self.act_buffer=act_buffer;self.rounds=rounds;self.RV=round_visits
        self.prop=propagation_s;self.fa=fedasync or dict(alpha=.9,a=10,b=4)
        self.max_round_link=max_round_link or rounds;self.stop_time=stop_time
        self.events=[];self.serial=0;self.t=0.
        n=n_clients
        self.credit=[True]*n;self.sd_inflight=[0]*n
        self.buffers=[[] for _ in range(n)];self.counter=[0]*n
        self.agg_queue=[];self.server_busy=False
        self.ul=[[] for _ in range(n)];self.dl=[[] for _ in range(n)];self.ul_busy=[False]*n;self.dl_busy=[False]*n
        self.epoch=[1]*n;self.idx=[0]*n;self.wait_since=[None]*n
        self.global_version=0;self.client_versions=[0]*n
        self.visits=0;self.completed=0;self.round_start=0.;self.done=False
        self.history=[];self.trace=[]
        self._reset_stats()

    # ---- bookkeeping ------------------------------------------------------
    def current_round(self):return self.visits//self.RV+1
    def link_round(self):
        # trace rounds 1..L; beyond L (virtual-time extension) the trace is cycled
        return (self.current_round()-1)%self.max_round_link+1
    def _reset_stats(self):
        n=self.n
        self.st=dict(server_steps=0,server_samples=0,server_busy_s=0.,aggregation_busy_s=0.,aggregations=0,
            sd_consumed=[0]*n,sd_uploaded=[0]*n,sd_dropped=[0]*n,visits=[0]*n,iterations=[0]*n,epochs_done=[0]*n,
            aggregations_client=[0]*n,alpha_sum=[0.]*n,difference_sum=[0]*n,agg_wait_s=[0.]*n,
            ul_busy_s=[0.]*n,dl_busy_s=[0.]*n,sd_ul_bytes=[0]*n,model_ul_bytes=[0]*n,ul_queue_wait_s=[0.]*n,ul_bytes=[0]*n,dl_bytes=[0]*n,
            credits_sent=[0]*n,credits_ignored=[0]*n,credits_redundant=[0]*n,server_idle_s=0.,
            server_metrics=[])

    def push(self,t,priority,kind,payload):
        self.serial+=1;heapq.heappush(self.events,(float(t),priority,self.serial,kind,payload))

    # ---- links ------------------------------------------------------------
    def send(self,direction,cid,kind,nbytes,payload):
        q=self.ul if direction=='ul' else self.dl
        q[cid].append((self.t,kind,nbytes,payload));self._start_tx(direction,cid)

    def _start_tx(self,direction,cid):
        q=self.ul if direction=='ul' else self.dl;busy=self.ul_busy if direction=='ul' else self.dl_busy
        if busy[cid] or not q[cid]:return
        queued,kind,nbytes,payload=q[cid].pop(0);busy[cid]=True
        rate=self.c.link(self.link_round(),cid)[direction+'_mbps']
        dur=nbytes*8/(rate*1e6)
        self.st[direction+'_busy_s'][cid]+=dur;self.st[direction+'_bytes'][cid]+=nbytes
        if direction=='ul':
            self.st['ul_queue_wait_s'][cid]+=self.t-queued
            self.st['sd_ul_bytes' if kind=='sd' else 'model_ul_bytes'][cid]+=nbytes
        self.push(self.t+dur,P_TX_END,'tx_end',(direction,cid,kind,payload))

    # ---- client -----------------------------------------------------------
    def start_iteration(self,cid):
        size=self.sizes[self.idx[cid]]
        handle=self.x.client_step(cid,self.epoch[cid],self.idx[cid],size)
        self.push(self.t+self.c.client_forward_s(cid,size),P_FORWARD_END,'forward_end',(cid,size,handle))

    def on_forward_end(self,cid,size,handle):
        if self.credit[cid]:
            self.credit[cid]=False;self.sd_inflight[cid]+=1;self.st['sd_uploaded'][cid]+=size
            self.send('ul',cid,'sd',self.c.sd_bytes(size),(handle,size))
        else:
            self.st['sd_dropped'][cid]+=size;self.x.drop_sd(handle)
        self.push(self.t+self.c.client_rest_s(cid,size),P_ITER_END,'iter_end',(cid,size))

    def on_iter_end(self,cid,size):
        before=self.current_round();self.visits+=size
        self.st['visits'][cid]+=size;self.st['iterations'][cid]+=1
        idx=self.idx[cid];aggregate=(idx+1)%self.F==0
        self.idx[cid]+=1
        if self.idx[cid]==len(self.sizes):self.idx[cid]=0;self.epoch[cid]+=1;self.st['epochs_done'][cid]+=1
        if self.current_round()>before:self.end_round()
        if self.done:return
        if aggregate:
            self.wait_since[cid]=self.t
            self.send('ul',cid,'model',self.c.model_bytes(),self.x.snapshot_model(cid))
        else:
            self.start_iteration(cid)

    def end_round(self):
        self.completed+=1;rid=self.completed
        final=self.completed>=self.rounds or (self.stop_time is not None and self.t>=self.stop_time)
        stats=dict(self.st,round=rid,final=final,virtual_cumulative_time=self.t,virtual_round_time=self.t-self.round_start,
            cumulative_visits=self.visits,global_version=self.global_version)
        self.history.append({k:v for k,v in stats.items() if k!='server_metrics'})
        self.x.round_end(rid,self.t,stats)
        self.round_start=self.t;self._reset_stats()
        if final or getattr(self.x,'stop_requested',False):self.done=True

    # ---- server -----------------------------------------------------------
    def try_server(self):
        if self.server_busy:return
        if self.agg_queue:
            cid,handle=self.agg_queue.pop(0)
            difference=self.global_version-self.client_versions[cid]
            alpha,staleness=fedasync_alpha(difference,**self.fa)
            info=dict(difference=difference,alpha=alpha,staleness=staleness)
            g=self.x.aggregate(cid,handle,info)
            self.global_version+=1;self.client_versions[cid]=self.global_version
            self.st['aggregations']+=1;self.st['aggregations_client'][cid]+=1
            self.st['alpha_sum'][cid]+=alpha;self.st['difference_sum'][cid]+=difference
            dur=self.c.aggregation_s();self.st['aggregation_busy_s']+=dur
            self.server_busy=True;self.push(self.t+dur,P_SERVER_DONE,'server_done',('agg',cid,g));return
        parts=counter_batch(self.buffers,self.counter,self.B)
        if parts is None:return
        metrics=self.x.server_step(parts) or {}
        for cid,_,_,k in parts:self.st['sd_consumed'][cid]+=k
        self.st['server_steps']+=1;self.st['server_samples']+=self.B;self.st['server_metrics'].append(metrics)
        dur=self.c.server_step_s(self.B);self.st['server_busy_s']+=dur
        self.server_busy=True;self.push(self.t+dur,P_SERVER_DONE,'server_done',('step',None,None))
        # task_scheduler.check_activation_counter runs right after the batch is taken
        for cid in range(self.n):
            if sum(x[2] for x in self.buffers[cid])>=self.B*self.act_buffer:continue
            self.st['credits_sent'][cid]+=1
            self.push(self.t+self.prop,P_ARRIVE,'credit',(cid,))

    # ---- main loop --------------------------------------------------------
    def state(self):
        # costs/executor are rebuilt on resume; everything else (heap, in-flight handles, queues, stats) is saved
        return {k:v for k,v in self.__dict__.items() if k not in ('c','x','trace')}

    def run(self,resume=False):
        if not resume:
            for cid in range(self.n):self.start_iteration(cid)
            self.idle_from=0.
        saved=self.completed
        while self.events and not self.done:
            t,_,_,kind,payload=heapq.heappop(self.events)
            assert t>=self.t-1e-12;self.t=t
            was_busy=self.server_busy
            if kind=='forward_end':self.on_forward_end(*payload)
            elif kind=='iter_end':self.on_iter_end(*payload)
            elif kind=='tx_end':
                direction,cid,k,p=payload
                (self.ul_busy if direction=='ul' else self.dl_busy)[cid]=False
                self.push(t+self.prop,P_ARRIVE,direction+'_arrive',(cid,k,p))
                self._start_tx(direction,cid)
            elif kind=='ul_arrive':
                cid,k,p=payload
                if k=='sd':
                    handle,size=p;self.sd_inflight[cid]-=1
                    self.buffers[cid].append([handle,0,size]);self.counter[cid]+=size
                else:
                    self.agg_queue.append((cid,p))
                self.try_server()
            elif kind=='dl_arrive':
                cid,k,p=payload;self.x.load_global(cid,p)
                self.st['agg_wait_s'][cid]+=t-self.wait_since[cid];self.wait_since[cid]=None
                self.start_iteration(cid)
            elif kind=='credit':
                cid,=payload
                if self.sd_inflight[cid]>0:self.st['credits_ignored'][cid]+=1
                elif self.credit[cid]:self.st['credits_redundant'][cid]+=1
                else:self.credit[cid]=True
            elif kind=='server_done':
                what,cid,g=payload;self.server_busy=False
                if what=='agg':self.send('dl',cid,'model',self.c.model_bytes(),g)
                self.try_server()
            else:raise ValueError(kind)
            if was_busy and not self.server_busy:self.idle_from=t
            elif not was_busy and self.server_busy:self.st['server_idle_s']+=t-self.idle_from
            if self.trace is not None and len(self.trace)<200000:self.trace.append((t,kind))
            if self.completed>saved:   # event fully handled -> consistent point for a checkpoint
                saved=self.completed
                if not self.done:getattr(self.x,'after_round',lambda sim:None)(self)
        if not self.done:raise RuntimeError(f'event queue drained before {self.rounds} rounds (deadlock) at t={self.t}')
        return self.history
