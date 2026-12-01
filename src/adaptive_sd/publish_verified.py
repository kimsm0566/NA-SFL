"""Attach verified implementation evidence to the dated project report."""
from pathlib import Path
import hashlib
import json
import re
import pandas as pd

SRC=Path('/workspace/HSFL/src');BUNDLE=SRC/'results/20261118_adaptive_sd_v1';ROOT=BUNDLE/'recovery_02'
DOC=SRC.parent/'docs/11-18/01-adaptive-sd-v1/README.md'
BASE='../../../src/results/20261118_adaptive_sd_v1'
def read(p):return json.loads(Path(p).read_text())
def link(label,path):return f'[{label}]({BASE}/{path})'

def main():
    assert read(ROOT/'status.json')['status']=='implementation_and_smoke_verified'
    proof=read(ROOT/'completion_review.json');assert proof['status']=='passed'
    report=read(ROOT/'smoke/comparison/comparison.json')
    doc=DOC.read_text()
    doc=doc.replace('[현재 상태](../../../src/results/20261118_adaptive_sd_v1/status.json)',
        '[현재 권위 상태](../../../src/results/20261118_adaptive_sd_v1/recovery_02/status.json)')
    insertion='''
**구현 및 짧은 기능검증 완료 — 2026-11-18 22:33:37KST.** 최종 권위는 `recovery_02/status.implementation_and_smoke_verified`다. Controller/선택 CPU32, CUDA14건의고정·동적비율수치대조(Client/Server/Adam차이0), Aux분리/FedAvg상태지속, 실제CUDA가상callback20Jobs 기계적검사, A~G각3R·Client당2배치와별도τ1경계fixture가통과했다. 총8개짧은실행·24R·480Jobs·61,440원본visits이며장기본학습은없다.

**관측한 동작:** Proposed E는R1전원100%,R2의b1에서Client별90~100%,R3의b1에서80~98.198%로전송률이달라졌다. 기본τ.5에서는짧은학습의고불확실비율이커b가1에머무른다. 이는수식의clip결과이며버그나강제단조감소가아니다. τ1의경계fixture에서는고불확실count0→raw b.2→변화폭가드후R3 b.9를실제로확인했다. a와b각각의변화폭.1은최종곱r의변화폭이.1이라는뜻은아니다.

**원본 보존 및 감사 보정:** 원root.failed는학습실패가아니라CSV기본파서의약1e-16반올림차이로인한정확비교실패다. recovery_01에서round_trip CSV파서로모든감사를통과했고,뒤이어보고JSON의NumPy bool 변환에서실패했다. recovery_02는감사읽기와보고bool변환두파일만수정하고완료된모든GPU학습·수치대조·통과감사를재사용했다. 원래소스/원시/그림/실패상태·처음3913파일과원실행/복구01의787파일을보존했다. 학습·Controller·Loss·Optimizer·FCFS코드는원125파일중123파일과바이트동일하며GPU재학습·재평가·추가본학습은없다.

최종산출은진단13종+각실행표준4종의90PNG/PDF와계획JSON·Controller/시스템/전송량CSV다. 전체방문Entropy분모·이전라운드인과성·실제indices/labels/inputshape/payload·초기모델/분할/증강공통SHA가감사PASS다. 이번기본Clock은wall이고Network/Compute simulationOFF이므로가상시간/TTA개선·이질성하시간균형·장기수렴은미입증이다. 선택적virtual프로파일은실제ResNet18/AuxB meta/FX구조검사도통과했으나시스템시나리오본학습검증과구분한다.

'''
    marker='작성일: 2026-11-18\n'
    doc=doc.replace(marker,marker+insertion,1)
    doc+='\n## 검증·Controller·시스템 산출물\n\n'
    for label,path in [('최종상태','recovery_02/status.json'),('완료감사','recovery_02/completion_review.json'),
        ('CUDA수치검증','verification/verification.json'),('모델없는CPU검사','controls.log'),('통과Smoke감사','recovery_02/smoke/audit.json'),
        ('가상profile메타구조검사','virtual_profile_validation.json'),('CSV정밀도원인확인','audit_precision_diagnosis.json'),
        ('비교JSON','recovery_02/smoke/comparison/comparison.json'),('Smoke요약CSV','recovery_02/smoke/comparison/experiment_summary.csv'),
        ('TTA미측정CSV','recovery_02/smoke/comparison/tta.csv'),('최종동결CLI','recovery_02/source/adaptive_sd/run_exp_main.py')]:
        doc+='- '+link(label,path)+'\n'
    doc+='''
| 실행 | 원본visits | Server SD | R3 b | Controller 적용값 | 다음round Raw/EMA/Clipped/Applied | 시스템 |
|---|---:|---:|---:|---|---|---|
'''
    for name,info in proof['audit']['runs'].items():
        folder=f'smoke/{name}';plan=read(BUNDLE/folder/'plan_round03.json')
        label=name+' (τ1 경계fixture)' if name=='E_budget_stress' else name
        doc+=f'| {label} | {info["original_visits"]} | {info["server_samples"]} | {plan["b"]:.3f} | '+link('CSV',folder+'/controller_rounds.csv')+' | '+link('CSV',folder+'/controller_decisions.csv')+' | '+link('CSV',folder+'/system_rounds.csv')+' |\n'
    doc+='\n## 진단 그래프13종\n\n'
    for name in report['artifacts']:
        prefix='recovery_02/smoke/comparison/plots/'+name
        doc+='- '+name+': '+link('PNG',prefix+'.png')+' / '+link('PDF',prefix+'.pdf')+'\n'
    doc+='\n## 각 실행 표준4종\n\n진단Smoke정확도는성능결과가아니며각실행정확도합본을위진단에서제공한다. Timeline과최대Queue는실제해당방법의벽시계계측이고처리중/전송중을대기큐에포함하지않는다.\n\n| 실행 | Round/Accuracy | 학습+FedAvg/Accuracy | 대표 Timeline | 최대대기Queue |\n|---|---|---|---|---|\n'
    for name in proof['audit']['runs']:
        folder=f'smoke/{name}/standard_plots';cells=[]
        for key in ('accuracy_vs_round','accuracy_vs_time','representative_round_timeline','maximum_queue_snapshot'):
            cells.append(link('PNG',folder+'/'+key+'.png')+' / '+link('PDF',folder+'/'+key+'.pdf'))
        doc+='| '+name+' | '+' | '.join(cells)+' |\n'
    DOC.write_text(doc)
    links=re.findall(r'\]\(([^)]+)\)',doc);missing=[t for t in links if '://' not in t and not (DOC.parent/t).exists()]
    assert not missing,missing
    result=dict(status='passed',report_links=len(links),document_sha256=hashlib.sha256(DOC.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),new_gpu_training_or_evaluation=False)
    (ROOT/'final_report_check.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
