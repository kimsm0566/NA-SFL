"""Per-group timing breakdown of the FedOptima event model (GPU-free; timing does not depend on learning)."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from fedoptima_vt_20261202.config import V2_INPUTS,SETTINGS
from fedoptima_vt_20261202.cost import Costs,profile_auxiliary
from fedoptima_vt_20261202.events import Simulator,NullExecutor
s=json.loads((V2_INPUTS/'system.json').read_text());aux=profile_auxiliary();c=Costs(s,aux)
print('aux',{k:aux[k] for k in ['forward_flops_per_sample','params','state_bytes']},'client_tflops',s['client_tflops'],'server_tflops',s['server_tflops'])
it=c.client_forward_s(0,128)+c.client_rest_s(0,128);ep=23*it+c.client_forward_s(0,56)+c.client_rest_s(0,56)
print(f'client compute: fwd128 {c.client_forward_s(0,128):.4f}s rest128 {c.client_rest_s(0,128):.4f}s iter128 {it:.4f}s per3000 {ep:.3f}s; server step {c.server_step_s(128)*1e3:.2f}ms')
sim=Simulator(c,NullExecutor(),sizes=SETTINGS['sizes'],rounds=100,max_round_link=100);sim.trace=None;h=sim.run()
G={'slow':range(0,3),'medium':range(3,7),'fast':range(7,10)}
def show(rows,label):
    rt=np.mean([r['virtual_round_time'] for r in rows]);print(f'\n== {label}: mean round time {rt:.2f}s; server steps {np.mean([r["server_steps"] for r in rows]):.1f}, server busy {np.mean([r["server_busy_s"] for r in rows]):.3f}s, util {np.mean([r["server_busy_s"]/r["virtual_round_time"] for r in rows])*100:.2f}%, aggregations {np.mean([r["aggregations"] for r in rows]):.1f}')
    for g,ix in G.items():
        f=lambda k:np.mean([np.mean([r[k][i] for i in ix]) for r in rows])
        print(f'{g:6s} per client/round: visits {f("visits"):.0f} iters {f("iterations"):.1f} compute {f("iterations")*it:.2f}s | SD uploads {f("sd_uploaded")/128:.2f} batches ({f("sd_uploaded"):.0f} smp) dropped {f("sd_dropped"):.0f} consumed {f("sd_consumed"):.0f} | UL busy {f("ul_busy_s"):.2f}s DL busy {f("dl_busy_s"):.2f}s | agg trips {f("aggregations_client"):.2f} wait {f("agg_wait_s"):.2f}s (UL queue wait {f("ul_queue_wait_s"):.2f}s) | mean alpha {np.mean([r["alpha_sum"][i]/r["aggregations_client"][i] for r in rows for i in ix if r["aggregations_client"][i]]):.4f}')
show([h[49]],'round 50');show(h[10:],'rounds 11-100 mean')
