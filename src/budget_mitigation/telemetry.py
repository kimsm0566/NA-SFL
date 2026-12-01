"""Add requested budget attribution and round idle metrics without clock changes."""
from pathlib import Path
import json
import numpy as np
from phase_d.telemetry import measure as upstream

def measure(out,jobs,plan,settings,clock,controller):
    observations,rows,system=upstream(out,jobs,plan,settings,clock,controller)
    link=json.loads((Path(out)/'rounds'/f'{plan.round:02d}'/'resolved_system.json').read_text())['links']
    for row in rows:
        i=row['client_id'];cap={'CAP15':.15,'CAP10':.1}.get(controller.method) if i<3 and plan.round>=3 else None
        row.update(experiment=controller.method,network_tier='slow' if i<3 else 'medium' if i<7 else 'fast',
            actual_ul_mbps=link[i]['ul_mbps'],actual_dl_mbps=link[i]['dl_mbps'],c_proposed_budget=plan.a[i],d1_proposed_budget=controller.applied_budgets[i],
            max_proposed_budget=max(plan.a[i],controller.applied_budgets[i]),final_applied_budget=plan.rates[i],applied_cap=cap,applied_extra_budget=0.)
        row['d1_raw_budget_from_current_entropy']=row['high_entropy_ratio']+.2
    times=[x['client_completion_time'] for x in rows];h=max(times)
    system.update(mean_client_completion_s=float(np.mean(times)),median_client_completion_s=float(np.median(times)),
        mean_synchronization_idle_s=float(np.mean([h-x for x in times])),synchronization_idle_ratio=float(np.mean([h-x for x in times])/h),
        max_over_median_completion_ratio=float(h/np.median(times)),total_server_queue_wait_s=sum(x['queue_waiting_time'] for x in rows),
        slowest_client_id=int(np.argmax(times)),total_sd_upload_bytes=sum(x['sd_upload_bytes'] for x in rows),
        total_gradient_download_bytes=sum(x['gradient_download_bytes'] for x in rows))
    return observations,rows,system
