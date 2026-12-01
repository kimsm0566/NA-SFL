"""Publish five-policy n=3 results after both new Mix50 jobs and audits pass."""
from pathlib import Path
import json
import re
import pandas as pd

ROOT=Path(__file__).resolve().parents[2];SRC=Path('/workspace/HSFL/src')
DOC=SRC.parent/'docs/11-16/01-phase25-mix50-seeds/README.md'
BASE='../../../src/results/20261116_phase25_mix50_seeds'
NAMES={'full':'Full SD','random':'Random20%','entropy':'Entropy20%','mix80':'Entropy80+Random20','mix50':'Entropy50+Random50'}
def read(p):return json.loads(Path(p).read_text())
def link(label,path):return f'[{label}]({BASE}/{path})'

def main():
    proof=read(ROOT/'completion_review.json');assert proof['status']=='passed'
    c=read(ROOT/'comparison/comparison.json');a=pd.read_csv(ROOT/'comparison/seed_accuracy_summary.csv')
    p=pd.read_csv(ROOT/'comparison/policy_accuracy_summary.csv')
    assert len(a)==15 and all(p.n_seeds==3)
    picked=c['phase3_default_policy'];new=a[(a.seed.isin([43,44]))&(a['mode']=='mix50')]
    text='''# Phase 2.5 후속 — Mix50의 seed43·44 추가 검증

작성일: 2026-11-16

**두 추가조건 모두20R 완료·전체15조건 비교/감사PASS.** 원래Phase2.5는 명세의Step2가 seed42에서 고른 혼합정책 하나만 추가seed에 학습하도록 되어 있어 Mix80을 수행했다. 사용자 후속지시로 Mix50도seed43/44 각20R 추가했다. 기존13조건과기존보고서는 보존하고 이새묶음에서 전체5정책×3seed를 비교한다.

학습·선택 구현은 기존동결99파일과바이트동일하다. 새학습은Mix50두조건만이며 각각seed별Full/Random/Entropy/Mix80과초기모델·Aux·분할·배치·증강SHA가같은지감사했다. Mix50예산은 B128:Entropy13+Random13/B56:6+6, Random은미선택후보에서중복없이추출한다. R1 Full warmup 및FCFS·Adam·FedAvg·독립full-batch detachAuxB·무배율ServermeanCEgradient를유지한다. Network/Compute simulation·LocalLoss·비율최적화는OFF다. 기존GPU0 A5000/hsfl-keepalive를사용하고GPU1은사용하지않았다. checkpoint재개는없다.

## 추가한 두 실행

| seed | 최종 | 최고(round) | last5 | last10 | TV |
|---|---:|---:|---:|---:|---:|
'''
    for _,r in new.iterrows():
        text+=f'| {int(r.seed)} | {r.final_accuracy:.2f}% | {r.best_accuracy:.2f}% (R{int(r.best_round)}) | {r.last5_accuracy:.3f}% | {r.last10_accuracy:.3f}% | {r.tv_distance:.4f} |\n'
    text+='\n## 5정책×3seed 비교\n\nseed42·43·44 동일가중평균±표본표준편차(ddof1), TV는R2–20 ClientRound평균이다.\n\n| 정책 | 최종 | 최고 | last5 | last10 | TV |\n|---|---:|---:|---:|---:|---:|\n'
    for _,r in p.iterrows():
        cells=[]
        for col in ('final_accuracy','best_accuracy','last5_accuracy','last10_accuracy','tv_distance'):
            d=4 if col=='tv_distance' else 3
            cells.append(f'{r[col+"_mean"]:.{d}f} ± {r[col+"_std"]:.{d}f}')
        text+='| '+NAMES[r['mode']]+' | '+' | '.join(cells)+' |\n'
    text+='\n## Mix50이 미친 영향\n\n'
    for rhs in ('random','entropy','mix80'):
        effect=c['paired_effects']['mix50_minus_'+rhs]
        text+=f'Mix50−{NAMES[rhs]}: last10 평균 **{effect["last10_mean_delta_pp"]:+.3f}%p**, 최종 평균 **{effect["final_mean_delta_pp"]:+.3f}%p**, last10에서더높은seed **{effect["last10_positive_seeds"]}/3**.\n\n'
    own=p.set_index('mode');tv_delta=own.loc['mix50','tv_distance_mean']-own.loc['entropy','tv_distance_mean']
    text+=f'Mix50−순수Entropy TV평균차이는 **{tv_delta:+.5f}**다. TV/선택률과성능의관계를관측했지만편향의인과를입증한것은아니다.\n\n'
    text+=f'동일예산정책들의3seed last10평균→최종평균→낮은TV 기준 **잠정Phase3후보는 {NAMES[picked]}**다. 이전Step1선정Mix80은당시의결과로보존하며후속추가결과로판단을갱신한다. 이추가실험은기존결과를본뒤요청됐고3seed/20R뿐이므로유의성·필수성·일반적우월성을주장하지않는다.\n\n'
    text+='''모든Partial은각600000원본visits/145900Server샘플/4800ServerJobs·ClientSteps다. SD업로드·Gradient다운로드는각19123404800bytes, Full대비warmup포함75.683%감소다. Client모델교환은그대로포함하고labels/indices/header는별도다. 실제학습+FedAvg시간은평가/보고제외의공유GPU참고값이며NetworkOFF라TTA성과로해석하지않는다.

동일seed내초기모델과입력은같지만liveFCFS순서는다를수있고R1이모두Full이어도학습후Test가달라질수있다. 표준편차는seed변동과FCFS순서변동이함께반영된값이다. Aux gradient는Client backbone에전달하지않고미선택cut위치직접gradient는0이나fullClientBN결합은남는다.

## 검증·원시·CSV

기존통과CUDA수치대조10건(Mix50 B128/B56포함)을같은99파일에서재사용했고추가두조건각2R Smoke/전체5정책대조와본학습각20R감사를수행했다. 전체15조건선택indices·labels·실Serverinputshape·무배율gradient·payloadbytes·모델/분할/원본입력증강을확인했다. 138PNG/PDF와모든원시SHA·기존Phase1/2/2.5소스·모델·결과보존을검증했다. 종료후추가학습자동시작은없다.

'''
    for label,path in [('현재상태','status.json'),('완료감사','completion_review.json'),('실행정책','inputs/policy.json'),
        ('정책별정확도','comparison/policy_accuracy_summary.csv'),('seed별정확도','comparison/seed_accuracy_summary.csv'),
        ('선택편향','comparison/selection_bias_summary.csv'),('전송량','comparison/sd_transmission_summary.csv'),
        ('ClientClass선택률','comparison/client_class_selection_rates.csv'),('전체Class분포','comparison/global_class_distribution.csv'),
        ('대응seed차이','comparison/paired_seed_differences.csv'),('FCFS순서','comparison/fcfs_service_orders.csv'),('비교JSON','comparison/comparison.json')]:
        text+='- '+link(label,path)+'\n'
    text+='\n## 비교그래프\n\n'
    for name in c['artifacts']:
        text+='- '+name+': '+link('PNG',f'comparison/plots/{name}.png')+' / '+link('PDF',f'comparison/plots/{name}.pdf')+'\n'
    text+='\n## 조건별 표준4종\n\nRound/시간정확도는위합본을주비교로사용한다. Timeline/Queue는실제해당실행의계측이며네트워크시뮬레이션결과가아니다.\n\n| seed·정책 | Round/Accuracy | 학습+FedAvg/Accuracy | 대표Timeline | 최대대기Queue |\n|---|---|---|---|---|\n'
    for _,r in a.iterrows():
        folder=f'main/seed{int(r.seed)}/{r["mode"]}/standard_plots';cells=[]
        for name in ('accuracy_vs_round','accuracy_vs_time','representative_round_timeline','maximum_queue_snapshot'):
            cells.append(link('PNG',f'{folder}/{name}.png')+' / '+link('PDF',f'{folder}/{name}.pdf'))
        text+=f'| {int(r.seed)}·{NAMES[r["mode"]]} | '+' | '.join(cells)+' |\n'
    DOC.parent.mkdir(parents=True,exist_ok=True);DOC.write_text(text)
    missing=[]
    for target in re.findall(r'\]\(([^)]+)\)',text):
        if '://' not in target and not (DOC.parent/target).exists():missing.append(target)
    assert not missing,missing
    state_line='**2026-11-16 Mix50 추가seed 완료:** seed43/44각20R완료·원13조건재사용/총15조건5정책×3seed·학습99파일동일/138그림SHA·보존검증PASS. 잠정Phase3후보 '+NAMES[picked]+'. [전체결과](../docs/11-16/01-phase25-mix50-seeds/README.md).'
    # Replace only this extension's progress entry, preserving older reports.
    for path in (SRC/'README.md',SRC.parent/'docs/README.md'):
        content=path.read_text();prefix='**2026-11-16 Mix50 추가seed'
        lines=content.splitlines();replacement=state_line if path==SRC/'README.md' else state_line.replace('../docs/11-16/','11-16/')
        found=False
        for index,line in enumerate(lines):
            if line.startswith(prefix):lines[index]=replacement;found=True;break
        if not found:lines.insert(2,replacement+'\n')
        path.write_text('\n'.join(lines)+'\n')
    (ROOT/'report_links_verified.json').write_text(json.dumps(dict(status='passed',links=len(re.findall(r'\]\(([^)]+)\)',text))),indent=2)+'\n')
    print(json.dumps(dict(status='published',document=str(DOC),phase3_candidate=picked)))

if __name__=='__main__':main()
