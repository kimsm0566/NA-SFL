"""Freeze five independent A/B experiments plus an explicitly reused MAX."""
from pathlib import Path
import hashlib
import json
import shutil
import ast

SRC=Path('/workspace/HSFL/src');OLD=SRC/'results/20261120_max_sd_r100'
NAME='20261121_budget_straggler_mitigation'
SPEC=Path('/home/sunmin/.codex/attachments/5cfd2333-9341-45ac-a19d-d8965486e051/붙여넣은 텍스트.txt')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def change(path,a,b):
    s=path.read_text();assert s.count(a)==1,(path,a,s.count(a));path.write_text(s.replace(a,b))

def main():
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL_results')/NAME
    assert not root.exists() and not physical.exists()
    assert json.loads((OLD/'status.json').read_text())['status']=='completed'
    physical.mkdir();root.symlink_to(physical,target_is_directory=True);source=root/'source';source.mkdir()
    for rel,h in json.loads((OLD/'source_sha256.json').read_text()).items():
        p=OLD/'source'/rel;assert sha(p)==h
        q=source/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    shutil.copytree(SRC/'budget_mitigation',source/'budget_mitigation',ignore=shutil.ignore_patterns('__pycache__'))
    train=source/'adaptive_sd/train.py'
    change(train,'from max_sd.controller import Controller','from budget_mitigation.controller import Controller')
    change(train,'from phase_d.telemetry import measure','from budget_mitigation.telemetry import measure')
    change(train,"method_label='MAX(C, '+args.variant+')'","method_label='Budget mitigation '+args.variant")
    needle='            started=time.perf_counter();test=owner._evaluate(data[2],data[3]);test_s=time.perf_counter()-started'
    addition=needle+"\n            class_rows=[dict(round=rid,class_id=i,correct=int(x),total=int(n),accuracy=100.*x/n) for i,(x,n) in enumerate(zip(owner.last_test_class_correct,owner.last_test_class_total))]\n            append(out/'test_class_accuracy.csv',class_rows)"
    change(train,needle,addition)
    change(train,"                actual_sd_ratio=expected_selected/expected_original,model_upload_bytes=model_upload", "                cumulative_sd_upload_bytes=sum(x['server_samples'] for x in accuracy)*131072+measured['sd_upload_bytes'],cumulative_gradient_download_bytes=sum(x['server_samples'] for x in accuracy)*131072+measured['gradient_download_bytes'],\n                actual_sd_ratio=expected_selected/expected_original,model_upload_bytes=model_upload")
    evaluation=source/'utils/sflv2.py'
    change(evaluation,'        total, correct, loss_sum = 0, 0, 0.','        total, correct, loss_sum = 0, 0, 0.\n        class_correct = torch.zeros(10, dtype=torch.long, device=self.device)\n        class_total = torch.zeros(10, dtype=torch.long, device=self.device)')
    change(evaluation,'                    correct += int((logits.argmax(1) == batch_labels).sum().item())','                    prediction = logits.argmax(1)\n                    correct += int((prediction == batch_labels).sum().item())\n                    class_correct += torch.bincount(batch_labels[prediction == batch_labels], minlength=10)\n                    class_total += torch.bincount(batch_labels, minlength=10)')
    change(evaluation,'        return 100. * correct / total, loss_sum / total, total','        self.last_test_class_correct = class_correct.cpu().tolist()\n        self.last_test_class_total = class_total.cpu().tolist()\n        assert sum(self.last_test_class_correct) == correct and sum(self.last_test_class_total) == total\n        return 100. * correct / total, loss_sum / total, total')
    old_ast=ast.parse((OLD/'source/utils/sflv2.py').read_text());new_ast=ast.parse(evaluation.read_text())
    def methods(tree):return {n.name:ast.dump(n,include_attributes=False) for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name!='_evaluate'}
    assert methods(old_ast)==methods(new_ast)
    audit=(source/'phase_d/audit.py').read_text().replace('from max_sd.controller import Controller','from budget_mitigation.controller import Controller')
    needle="        figures=0"
    addition="""        if name != 'MAX':
            cl=pd.read_csv(root/'test_class_accuracy.csv',float_precision='round_trip')
            assert len(cl)==rounds*10
            for rid,g in cl.groupby('round'):
                assert len(g)==10 and int(g.total.sum())==10000 and (g.total==1000).all()
                close(100*g.correct.sum()/g.total.sum(),acc[acc['round']==rid].iloc[0].server_test_accuracy)
            for _,row in control.iterrows():
                expected_cap={'CAP15':.15,'CAP10':.1}.get(name) if row.client_id<3 and row['round']>=3 else None
                if expected_cap is None:assert pd.isna(row.applied_cap)
                else:close(row.applied_cap,expected_cap);assert row.r_i<=expected_cap+1e-12
                close(row.c_proposed_budget,row.a_i);close(row.d1_proposed_budget,row.applied_budget)
                close(row.max_proposed_budget,max(row.a_i,row.applied_budget));close(row.final_applied_budget,row.r_i)
                close(row.round_end_sync_wait,system_rows[system_rows['round']==row['round']].iloc[0].round_completion_time-row.client_completion_time)
        figures=0"""
    assert audit.count(needle)==1;audit=audit.replace(needle,addition)
    (source/'budget_mitigation/audit.py').write_text(audit)
    inputs=root/'inputs';inputs.mkdir()
    for name in ('settings.json','system.json'):shutil.copyfile(OLD/'inputs'/name,inputs/name)
    # Attachment is copied from its host-visible path by the caller before freeze.
    attachment=Path('/workspace/HSFL/src/budget_mitigation/user_spec.md');shutil.copyfile(attachment,inputs/'user_spec.md')
    dump(inputs/'policy.json',dict(seed=42,rounds=100,fresh=['B0','B1','B2','CAP15','CAP10'],reused={'MAX':str(OLD/'main/seed42/D1')},
        aliases={'B3':'MAX','E1-0':'MAX','E1-1':'CAP15','E1-2':'CAP10'},slow_clients=[0,1,2],caps=[.15,.1],
        clarified_scope='User confirmed table caps15%/10% only; E1-3/E1-4 undefined and excluded',
        excluded='E2 execution and E3 implementation deferred pending E1 analysis; validation seeds43/44 not in initial scope',
        warmup='R1/R2 full for ALL methods, C updates from R1 even when warmup masks output',C_unchanged=True,D1_unchanged=True,
        stable_tta='earliest starting round of3 consecutive rounds >=target; report confirmation round separately',targets=[50,60,65,70],
        rng='exact original seed42 data/augmentation/selection keyed RNG; common original100R trace; no run-order dependence',
        test='unchanged full Client->Server officialTest10000 everyround, no cascade inference; class counters added without modifying logits/loss',
        missing_reused_test_classes='MAX has no checkpoint or saved class Test counters; report unmeasured; do not substitute training Aux records',
        gpu=0,checkpoint=False,automatic_retry=False,automatic_followup=False))
    dump(inputs/'upstream.json',dict(root=str(OLD),source_manifest_sha256=sha(OLD/'source_sha256.json'),model_optimizer_learning_helpers_ast_unchanged=True,
        model_learning_files_identical={p:sha(source/p)==sha(OLD/'source'/p) for p in ['adaptive_sd/client.py','adaptive_sd/virtual.py','adaptive_sd/selection.py','phase25_selective/client.py','utils/na_sfl_train.py']},
        historical_deleted_dependency_checks_replaced='New manager protects extant reused experiment directly; never import deleted old legacy managers'))
    for group in ('smoke','main'):
        folder=root/group/'seed42';folder.mkdir(parents=True);(folder/'MAX').symlink_to(OLD/group/'seed42/D1',target_is_directory=True)
    protected={}
    for base in (OLD/'source',OLD/'inputs',OLD/'main/seed42/D1',OLD/'smoke/seed42/D1'):
        for p in sorted(base.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:protected[str(p)]=sha(p)
    for name in ('source_sha256.json','input_sha256.json','status.json','completion_review.json'):protected[str(OLD/name)]=sha(OLD/name)
    dump(root/'protected_sha256.json',protected)
    dump(root/'source_sha256.json',{str(p.relative_to(source)):sha(p) for p in sorted(source.rglob('*')) if p.is_file()})
    names=['inputs/settings.json','inputs/system.json','inputs/user_spec.md','inputs/policy.json','inputs/upstream.json','protected_sha256.json','source_sha256.json']
    dump(root/'input_sha256.json',{n:sha(root/n) for n in names})
    dump(root/'preparation.json',dict(status='prepared',source_files=len(json.loads((root/'source_sha256.json').read_text())),protected_files=len(protected),fresh_runs=5,reused_runs=1))
    print(root)
if __name__=='__main__':main()
