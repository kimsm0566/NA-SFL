"""Publish the completed Phase2.5 report and all figure links from real CSVs."""
from pathlib import Path
import json
import pandas as pd

SRC=Path('/workspace/HSFL/src');ROOT=SRC/'results/20261115_phase25_entropy_mixing'
DOC=SRC.parent/'docs/11-15/04-phase25-entropy-mixing/README.md'
BASE='../../../src/results/20261115_phase25_entropy_mixing'

def link(label,path):return f'[{label}]({BASE}/{path})'
def main():
    verification=json.loads((ROOT/'review_20261116/verification.json').read_text());assert verification['status']=='passed'
    table=pd.read_csv(ROOT/'comparison/seed_accuracy_summary.csv')
    policy=pd.read_csv(ROOT/'comparison/policy_accuracy_summary.csv')
    names={'full':'Full SD','random':'Random 20%','entropy':'Entropy 20%','mix80':'Entropy80 + Random20','mix50':'Entropy50 + Random50'}
    text='''# NA-SFL Phase 2.5 — Entropy·Random Mixing과 Selection Bias

작성일: 2026-11-15 / 결과 확인·수정일: 2026-11-16

**전체 완료:** 2026-11-16 **00:01:32KST**, 총13조건(새10·Phase2재사용3)을 각각20R 마쳤다. Seed42는 Full/Random/Entropy 재사용+Mix80/Mix50 신규, seed43/44는 Full/Random/Entropy/Mix80 신규다. 총260R·62,400Jobs·7,800,000원본visits·3,259,000Server학습샘플이다. 아래 결과에는 LocalCE 추가학습을 포함하지 않는다.

**주 결론:** Entropy는 Random보다 세 seed 모두 좋았다. Mix80은 순수 Entropy보다 last10 평균이0.294%p 높고 TV가 약18.5% 낮았지만 최종 정확도 평균은1.010%p 낮았다. 정확도 우세·Random Mixing의 필요성을 확정할 수 없다. 사전 정의한 last10 기준의 **Phase3 잠정 기본 정책은 Mix80**이며 순수Entropy도 계속 주요 비교 기준으로 유지한다. TV와 정확도의 상관을 인과로 해석하지 않는다.

## 정확도와 편향

seed42·43·44의 동일가중 평균±표본표준편차(ddof1). 정확도는 %, TV는 R1 full warmup을 제외한 R2–20의 ClientRound 평균이다.

| 정책 | seed 수 | 최종 정확도 | 최고 정확도 | last5 | last10 | TV |
|---|---:|---:|---:|---:|---:|---:|
'''
    for _,r in policy.iterrows():
        cells=[]
        for col in ('final_accuracy','best_accuracy','last5_accuracy','last10_accuracy','tv_distance'):
            digits=4 if col=='tv_distance' else 3
            value=f'{r[col+"_mean"]:.{digits}f}'
            if int(r.n_seeds)>1:value+=f' ± {r[col+"_std"]:.{digits}f}'
            else:value+=' (단독)'
            cells.append(value)
        text+='| '+names[r['mode']]+' | '+str(int(r.n_seeds))+' | '+' | '.join(cells)+' |\n'
    text+='''
Mix50은 seed42에서만 실행한 탐색 조건이다. n1을 세 seed 평균과 같은 근거 수준으로 비교하지 않는다. 최고 정확도는 각 실행의 best 값을 seed 평균한 것이며 하나의 동일 round 정확도가 아니다.

| seed | 정책 | 최종 | 최고(round) | last5 | last10 | TV |
|---|---|---:|---:|---:|---:|---:|
'''
    for _,r in table.iterrows():
        text+=f'| {int(r.seed)} | {names[r["mode"]]} | {r.final_accuracy:.2f} | {r.best_accuracy:.2f} (R{int(r.best_round)}) | {r.last5_accuracy:.3f} | {r.last10_accuracy:.3f} | {r.tv_distance:.4f} |\n'
    text+='''
Entropy−Random의 last10 차이는 seed42 **+4.507**, seed43 **+4.180**, seed44 **+2.977%p**이며 평균 **+3.888%p**다. 최종 정확도 역시 세 seed 모두 높고 평균+4.913%p다. 동일20% SD예산에서 Entropy의 Random 대비 개선 방향은 이번3seed에서 재현됐다.

Mix80−Entropy의 last10 차이는 **−0.406/+0.570/+0.718%p**, 평균 **+0.294±0.611%p**다. seed43/44만 보면 평균+0.644%p지만 두 seed뿐이다. 최종 차이는−4.85/−4.64/+6.46%p이며 순위가 seed와 지표에 따라 달라진다. Mix80의 필요성·뚜렷한 우월성은 미확정이다.

Step1의 후보 선정은 실행 전 정한 **last10 → 최종 → 낮은TV → mix80** 순서였다. seed42 Mix80 last10=40.021, Mix50=39.360이므로 Mix80을 추가seed에 선택했다. seed42 순수Entropy last10=40.427보다 둘 다 낮았다. Mix50의 최종43.94가 Mix80의39.45보다 높은 점도 그대로 보고한다. seed42로 후보를 고른 낙관성이 있으므로 독립seed43/44 효과를 따로 표시했다.

## Selection Bias 해석

seed42의 Random/Entropy/Mix80/Mix50 TV는 **0.0221/0.1734/0.1373/0.0864**다. Random 혼합 비율을 늘릴수록 TV가 낮아졌다. Mix80은 세 seed 각각에서도 순수Entropy보다 TV가 낮다. 3seed 평균은0.19375→0.15783으로 약18.5% 감소했다.

Client내 희소 클래스(0<빈도<5%)의 방문 수 기준 선택률은 Random **20.08%**, Entropy **45.69%**, Mix80 **42.72%**다. 다수 클래스(빈도≥20%)는 **20.33/16.60/17.26%**다. Entropy가 로컬 희소 클래스를 더 많이 선택하는 편중을 Mixing이 일부 완화했다. 이 편중이 정확도 저하의 직접 원인이라는 증거는 아니다. Random은 TV가 가장 작지만 정확도도 가장 낮으므로 분포 유사도만으로 학습 성능을 설명할 수 없다.

R2–20 내 한 번도 선택되지 않은 실제 Client–Class 쌍은 Entropy에서 seed42·44 각1개, Mix80에서는 세 seed 모두0개다. 반면 매ClientRound coverage 평균은 Entropy91.09%, Mix80 90.66%로 Mixing이 모든 coverage 정의에서 우세하지는 않다. Client에 원래 없는 클래스는 coverage 분모에서 제외했다. 선택/미선택 CE·Entropy, Client–Class별 선택률 및 전체클래스 분포도 CSV로 보존했다.

## 전송량·실제시간·조건

모든Partial은 실행당600,000원본visits 중 **145,900SD**, Full은600,000SD를 Server가 학습했다. Partial끼리 모두같은4,800ServerJobs/4,800ClientSteps이며 예산차이로 정확도가 달라진 것이 아니다. R1은 Full warmup, R2–20은 ceil(.2B), B128→26/B56→12다.

실행당 SD 업로드와 Gradient 다운로드는 각각 Partial **19,123,404,800bytes**, Full **78,643,200,000bytes**다. warmup 포함각 **75.683% 감소**, R2이후만 **79.667% 감소**다. Client 모델 업로드·브로드캐스트는각541,865,600bytes로 같고 Aux 교환은 없다. labels/indices/header는 이 tensorpayload bytes에 포함하지 않는다. Client별/round별 전송 개수와bytes는 각실행 CSV, 합계는 SD Transmission Summary에 있다.

ResNet18 CIFAR3×3 stem/cut2/[B,128,16,16]·CIFAR10·10×3000·α.1 capacity-balanced·기존Adam.001/wd.0005·localepoch1·ClientFedAvg/Adam reset·ServerAdam지속·full detach Aux B/persistent개별Adam/no AuxFedAvg를 유지했다. Client는 선택SD의 실제Server meanCE gradient만 무배율로 받는다. 누락cut위치의 직접gradient는0이지만 전체Client forward의 BN 결합은 남는다. Network/Compute simulation·LocalLoss·gradient복원·W2·Prototype·비율최적화는 OFF다.

물리GPU0 A5000 공유학습의 실제시간은 학습+FedAvg 참고값이고 평가·보고를 제외한다. Network OFF이므로 최종TTA 개선으로 해석하지 않는다. seed별로 모델/Aux초기화·분할·배치·증강·선택 RNG를 바꿨으며 동일seed 안에서는 초기모델·초기평가·분할·원본batch와증강 SHA가 모두 같았다. 그러나 live FCFS 서비스순서는13실행 모두 달랐다. 모두Full인 R1의 Test도 seed42에서15.80~24.24%로 달랐으며 이후성능에 영향을 줄 수 있다. 3seed/20R·BN 배치크기·관측시점·FCFS 순서 한계를 유지하고 유의성·인과를 주장하지 않는다.

## 검증·CSV·동결 입력

제어17개·CUDA수치대조10건·각새정책/seed의2R Smoke·3개seed 본학습감사PASS다. 전체원본입력/증강SHA·선택indices/label/실제inputshape/gradient/bytes·persistentAux 및원래FedAvg/reset를 검증했다. logits 재계산 최대오차는1.045e-6 이하이다.

2026-11-16 추가CPU완료감사에서13조건 정확도·last5/10·평균/표준편차·클래스counts로TV를 독립재계산하고 원시1,222파일/122PNG·PDF SHA 및 기존1,486파일·source99/입력4·legacy소스/원시/모델registry19 보존PASS를 확인했다. 새GPU학습·평가·재개는 없고 종료후추가실험도 시작하지 않았다. checkpoint 저장·재개는 미지원이다.

'''
    for label,path in [('공식완료상태','status.json'),('원래완료감사','completion_review.json'),('추가독립완료감사','review_20261116/verification.json'),
        ('사용자명세','inputs/user_spec.md'),('사전확정프로토콜','source/phase25_selective/protocol.md'),('실행정책','inputs/policy.json'),
        ('Step1후보선정','step1_selection.json'),('정책별Accuracy Summary','comparison/policy_accuracy_summary.csv'),
        ('seed별Accuracy Summary','comparison/seed_accuracy_summary.csv'),('Selection Bias Summary','comparison/selection_bias_summary.csv'),
        ('SD Transmission Summary','comparison/sd_transmission_summary.csv'),('Client–Class별선택률','comparison/client_class_selection_rates.csv'),
        ('전체Class분포','comparison/global_class_distribution.csv'),('대응seed성능차이','comparison/paired_seed_differences.csv'),
        ('FCFS순서SHA/R1 Test','comparison/fcfs_service_orders.csv'),('전체비교JSON','comparison/comparison.json'),('원시SHA목록','comparison/raw_results_sha256.json')]:
        text+='- '+link(label,path)+'\n'
    text+='\n## 비교그래프 — 요청7종+참고2종\n\n'
    for label,name in [('Round–Global Test Accuracy','accuracy_vs_round'),('정책별Final/Best/Last10','policy_accuracy_summary'),
        ('Round–Auxiliary Accuracy','auxiliary_accuracy_vs_round'),('정책별TV','policy_tv_distance'),
        ('Minority/Majority 선택률','minority_majority_selection_rate'),('Entropy구성비–Last10 Test','entropy_mixing_ratio_vs_accuracy'),
        ('Entropy구성비–TV','entropy_mixing_ratio_vs_tv'),('Round–Test Loss','test_loss_vs_round'),('실제학습+FedAvg시간–정확도(참고/TTA아님)','accuracy_vs_actual_time_reference')]:
        text+='- '+label+': '+link('PNG',f'comparison/plots/{name}.png')+' / '+link('PDF',f'comparison/plots/{name}.pdf')+'\n'
    text+='''
## 각실행 표준4종 — 원본보존

아래는 모두 실제 해당실행의 계측이다. Round/Time 정확도는 위동일seed정책합본을주비교로사용한다. 네트워크OFF의 Queue는 실제수신완료→서비스대기이며 물리GPU사용률·가상네트워크큐/TTA를 뜻하지 않는다. 각PNG와동일이름PDF를함께연결한다. 대표round는실제학습구간중앙값과가까운round이며최대큐는대기만세고처리중을제외한다.

| Seed·정책 | Round/Accuracy | 실제학습+FedAvg/Accuracy | 대표round Timeline | 최대대기Queue | Manifest |
|---|---|---|---|---|---|
'''
    for _,r in table.iterrows():
        folder=f'main/seed{int(r.seed)}/{r["mode"]}/standard_plots'
        text+=f'| {int(r.seed)}·{names[r["mode"]]} | '
        cells=[]
        for name in ('accuracy_vs_round','accuracy_vs_time','representative_round_timeline','maximum_queue_snapshot'):
            cells.append(link('PNG',f'{folder}/{name}.png')+' / '+link('PDF',f'{folder}/{name}.pdf'))
        text+=' | '.join(cells)+' | '+link('JSON',f'{folder}/four_plot_manifest.json')+' |\n'
    text+='''
## 실행 이력

2026-11-15 22:07:48KST 관리PID1827521/첫자식1827681(물리GPU0 CUDA850471)로 seed42 Mix80을fresh시작했다. 뒤이어Mix50·Step1선정·seed43/44각4조건·감사/비교를완료했다. GPU1은사용하지않았다. 원래Phase2 Full/Random/Entropy는 재학습없이 원본경로 symlink로재사용했다. 과거시작기록은현재진행중이라는뜻이아니며 권위는completed상태와원시CSV다.
'''
    DOC.write_text(text)
    print(json.dumps(dict(document=str(DOC),bytes=DOC.stat().st_size)))

if __name__=='__main__':main()
