# C·D1 Budget 결합과 저속 Client Cap 탐색

2026-11-21

첨부 명세와 후속 답변을 따른다. 사용자가 마지막 줄의 E1-4 표기를 정정하여 **표에 명시된15%·10%만 우선 진행**하도록 확정했다.

현재 권위는 [새 status](../../../src/results/20261121_budget_straggler_mitigation/status.json)다. 준비/검증 시작은 본학습 시작·완료와 구분한다.

## 실행 범위

| ID | 실행 | R3 이후 최종 비율 |
|---|---|---|
| B0 | 새100R | 전원1 |
| B1 | 새100R | C 계수 |
| B2 | 새100R | Client별D1 예산 |
| B3 / E1-0 / MAX | 기존GPU0 seed42 100R 재사용 | max(C,D1) |
| E1-1 / CAP15 | 새100R | C0–2 min(max(C,D1),.15), 나머지max |
| E1-2 / CAP10 | 새100R | C0–2 min(max(C,D1),.1), 나머지max |

새5조건×100R=500R/120000Jobs/1500만원본visits, 기존MAX100R재사용으로 총6개 고유방법이다. 모든 방법 R1/R2 Full. C 상태는 기존처럼 R1부터 갱신하지만 B1에서도 R2 실제전송은Full로 유지한다. 각 방법의 C/D1은 자신이 실행한 완료시간·전체원본entropy로 갱신하며 새 실행마다 독립 초기화한다. Cap은 진단용 고정저속ID이며 최종 알고리즘이라고 주장하지 않는다.

**E2는 E1 분석 이후 별도 단계이며 이번 관리자는 실행하지 않는다. E3 수식/구현도 확정하지 않는다.** seed43/44는 검증 후보로만 명세에 있고 우선 실행 단계는seed42이므로 자동 추가하지 않는다.

## 유지하는 조건

기존MAX100R의 ResNet18 CIFAR stem/cut2·CIFAR10·10명×3000·capacity-balanced Dirichlet .1·B128/last56·1localepoch·seed42. Client1.5/Server20TFLOPS, 단일공유Server/FCFS, 기존Adam·ClientFedAvg/optimizerreset·ServerAdam지속·Auxdetach/독립학습·Aux/Adam지속·AuxFedAvg없음·Mix80/Server meanCE gradient·원래버전/step수를 유지한다.

UL/DL/Client/round별 독립 trace도 기존100R JSON을 그대로 복사한다. C0–2 9–11/C3–6 45–55/C7–9 90–110Mbps, round내고정이다. 모든 조건은 동일분할/초기모델/증강입력/trace를 사용하며 job/seed기반 난수로 실행순서 영향을 막는다.

C 업데이트 sqrt(Tmin/Ti)·timeEMA1·[.1,1]·변화폭.1·복원OFF, D1 threshold.5·raw=p+.2·EMA.3·[.2,1]·변화폭.1·복원ON은 수정하지 않는다. 최종Cap만[.1,1]에서 적용하며 D1 내부 하한.2는 유지한다. 매 배치 ceil(B*r), Mix80 entropy80%/독립random complement20%, 중복없는 선택이다. 추가Server업데이트·재전송·gradient가중치·새학습손실은 없다.

## 평가·시간·상세 기록

공식Test10000장에 기존 Client→Server 전체모델 평가를 유지한다. 로컬우선cascade 추론 평가를 새로 추가하지 않는다. class counters만 동일 Test forward 결과에서 추가하며 loss/logits/모델/optimizer를 바꾸지 않는다. sflv2.py의 _evaluate 외 모든함수 AST 동일 및 Client/Server/가상엔진/선택 학습파일SHA 동일을 확인한다.

기존MAX는 class별 Test counters와 checkpoint를 저장하지 않았으므로 해당 항목은 **미측정**이다. 학습 Aux 정확도/분포로 대체하지 않으며 MAX 재학습도 하지 않는다. 새5조건은 매round class별 correct/total/accuracy를 저장한다. 기존selected_class_distribution.csv와 함께 클래스별선택기여를 분석할 수 있다.

주시간은 기존 가상training+FedAvg+모델UL/DL, Test/보고 제외. Client완료/idle 구성에서만 집계·모델교환을 제외하며 두시간을 혼동하지 않는다. 실제CUDA wall은 별도다.

Round/Client에 적용C/D1/MAX/최종비율, Cap/extra(0), 고정tier/실제ULDL, entropy/threshold/rawD, 선택수/원본수/bytes/누적bytes, 계산·통신·queue/service·완료·syncidle·idle비율·최대/중앙값비율을 기록한다. 원시job indices/shape/labels/logits/bytes/모델버전·step도 보존한다.

TTA50/60/65/70%의 첫도달과Stable3을 모두 보고한다. **Stable3은 연속3R 조건을 만족하는 구간의 첫round 누적시간**이고, 확인가능한 세번째round도 별도로 표시한다. 미도달은NR. Final/Best/last10/last20을 함께 보고한다.

## 검증·관리

GPU0 A5000 UUID7d535c37…51f5, 기존 strict admission(타프로세스없음/사용률0/80%여유) 적용. 관리1031/source162·기존MAX source/input/100Rraw/smokeraw 등1252파일을 보호한다. 과거 사용자삭제로 사라진 legacy관리자를 import하지 않는다.

제어71(신규9포함)→CUDA14 gradient/model/Adam 및virtualcallback20Jobs→기존MAX100R/3R를새wrapper로원시replay검증→새5방법각3R×2batch smoke·원시/공통입력/class/Cap검증·합본→각fresh100R·각감사·최종6방법합본 순서다. 관리자 watchdog는 transientstatus 대신 durable rounds.json 완료행수highwater를 사용한다. 오류 후속차단·자동재시도/재개없음이다.

## 산출물

- [결과 묶음](../../../src/results/20261121_budget_straggler_mitigation/): 실제 `/mnt/data/sunmin/HSFL_results/20261121_budget_straggler_mitigation`, logical src/results symlink.
- `main/seed42/{B0,B1,B2,MAX,CAP15,CAP10}`; MAX는 이전완료D1의readonly재사용 경로다.
- 각방법 `standard_plots/`: accuracy_vs_round/time, representative_round_timeline, maximum_queue_snapshot 각PNG/PDF+SHA.
- `main/seed42/comparison/`: 여섯방법 round/time 정확도합본, roundtime, tier완료시간, syncidle비율, SD/누적SD, 최종budget heatmap, 첫/Stable3TTA, 새실행class별후반정확도. summary/tta/tier/straggler/client/class CSV·report JSON.
- 완료후 보고관찰1381은 새학습 없이 `final_review/`에 **집계·모델교환 포함 전체round시간**과 완료시간max/median 비율 그래프, Client별전체/후반20R idle·전송기여, Client×class별 실제선택샘플 기여 CSV를 추가한다. 600개비교round의 전체비용 누적합을 주시간축과 재대조한다. `comparison/round_time_vs_round`의 학습horizon 그래프와 구분한다. smoke 합본 heatmap은색상범례가패널과겹쳐, 대기중보고관찰1255만중지하고1381로교체하여 최종 `applied_budget_heatmap_readable`에 별도범례배치를사용한다. 동결학습소스/원시/manager1031은수정·중단하지않았다. 학습 실패시 관찰기도 후속분석 없이 정지한다.
- [Controller](../../../src/budget_mitigation/controller.py), [검증](../../../src/budget_mitigation/test_controls.py), [준비](../../../src/budget_mitigation/prepare.py), [실행관리](../../../src/budget_mitigation/launch.py), [보고](../../../src/budget_mitigation/report.py).

활성source/input변경·중복실행·자동튜닝·추가seed/학습·checkpoint재개 금지. 마지막에Q1–Q7을 우선범위 내 근거로 평가하고 E2를 위해 Cap별 TTA/정확도/idle의 trade-off를 보고한다. E2/E3의 효과는 아직 미측정으로 구분한다.


## 본학습 시작 확인

2026-11-21T20:20:07.888789+09:00 GPU0 관리1031/첫mainchild1339로B0 fresh100R시작. 제어71/CUDA14·기존MAX100Rreplay·새5조건각3Rsmoke/원시/클래스·Cap·공통입력감사·합본 PASS. smoke는새15R/300Jobs/38400원본visits이며 성능수렴결론이 아니다. 전체완료 아님, 다음 B1→B2→CAP15→CAP10 각100R순차. 현재권위status와launch_confirmation을따른다.

## 2026-11-22 전체 완료 결과

2026-11-22 02:53:22KST 완료. 새5조건×100R=500R·120000Jobs·1500만원본visits와 기존MAX100R재사용, 총6방법/600비교R다. completion_review 및후속전체시계600R재적분PASS. 원시지표재계산·TTA48개·그림74개SHA 독립검토PASS. 새학습/평가/추가seed/E2/E3실행없음.

| 방법 | 최종% | 최고% | last10% | last20% | SD GB | 가상초 |
|---|---:|---:|---:|---:|---:|---:|
| Full SD | 69.42 | 73.96 | 70.001 | 69.074 | 393.22 | 66320.29 |
| C Only | 58.78 | 68.68 | 59.912 | 59.564 | 97.23 | 10598.99 |
| D1 Only | 64.37 | 74.84 | 66.064 | 66.376 | 122.94 | 17747.69 |
| MAX(C,D1) | 66.02 | 74.67 | 69.772 | 69.611 | 137.07 | 17701.28 |
| Cap15% | 59.83 | 74.32 | 64.447 | 64.431 | 127.67 | 12397.53 |
| Cap10% | 67.61 | 73.75 | 66.085 | 65.573 | 121.91 | 9543.21 |

TTA는 각칸 최초/Stable3 가상초. NR=미도달. Stable3시각은연속3R창첫round이며확인시각은세번째round다. 이정의가장기유지를보장하지않는다.

| 방법 | 50% | 60% | 65% | 70% |
|---|---:|---:|---:|---:|
| Full SD | 13,946 / 20,611 | 25,966 / 33,154 | 33,154 / 33,154 | 48,368 / 62,933 |
| C Only | 5,322 / 5,931 | 6,006 / 6,974 | 7,123 / NR | NR / NR |
| D1 Only | 6,573 / 6,573 | 7,653 / 10,148 | 9,135 / 11,605 | 14,394 / NR |
| MAX(C,D1) | 6,087 / 6,852 | 7,321 / 8,804 | 9,101 / 10,846 | 10,262 / 13,760 |
| Cap15% | 3,275 / 3,840 | 4,842 / 7,166 | 7,385 / 9,387 | 8,389 / NR |
| Cap10% | 3,675 / 3,849 | 5,102 / 5,102 | 5,769 / 7,501 | 7,501 / 7,501 |

후반20R Client학습horizon: 모델교환/집계제외이며 주TTA시간과 구분한다.

| 방법 | 학습round초 | max-min gap초 | Client평균syncidle초 | syncidle% |
|---|---:|---:|---:|---:|
| Full SD | 662.58 | 597.09 | 398.38 | 60.13 |
| C Only | 71.30 | 58.51 | 39.78 | 55.80 |
| D1 Only | 141.64 | 124.24 | 80.36 | 56.74 |
| MAX(C,D1) | 141.64 | 122.98 | 80.23 | 56.64 |
| Cap15% | 107.28 | 88.64 | 55.69 | 51.91 |
| Cap10% | 71.30 | 52.64 | 30.02 | 42.10 |

### Q1–Q7 해석

- Q1: C Only는60%목표에빠르지만70%미도달/Stable65미도달이다. D1 Only는최고74.84%·70%최초도달하지만Stable70미도달. 시간절감과고정밀목표의trade-off다.
- Q2: MAX는D1 Only보다last10+3.708%p·Stable70도달, SD+11.49%·시간비슷하다. 단일seed/학습궤적차이로C만의인과효과를단정하지않는다.
- Q3: MAX→Cap10 후반round141.64→71.30초(-49.7%), gap122.98→52.64초(-57.2%), idle80.23→30.02초(-62.6%). 다만후반20R에서도여섯방법모두저속0/1/2중하나가최후완료여서straggler소멸은아니다.
- Q4: MAX대비Cap10 last10 -3.687%p/last20 -4.038%p, Cap15 last10 -5.325%p. Cap이낮을수록정확도가단조하락하지는않았다. 클래스별손실도불균등하며Cap10 vsFull의last20 cat-15.595/dog-12.385/truck-10.435%p가관찰됐다. MAX는classTest미측정이다.
- Q5/Q6: E2추가SD+10/+20%p/Full은실행하지않았으므로학습손실회복과추가통신포함TTA개선은미측정이다. C Only와Cap10차이를E2의통제된효과라고쓰지않는다.
- Q7: 학습예산보존(MAX)과straggler감축(Cap)의충돌이남으며, Cap10은다음단계의유망후보지만ID기반진단/단일seed·목표별결과차이때문에최종적응형Controller를확정하지않는다.
- Cap10은70%Stable TTA7500.90초로MAX13759.89초보다45.5%단축. 60%최초TTA만보면Cap15가4842.23초로가장빠르고, Stable50도Cap15가근소우세라모든목표에서Cap10우세라고하지않는다.
- 평균대기Q약.000024–.000145Jobs/서버serviceidle99.17–99.63%로이번역시지속서버queue혼잡조건은아니다.

### 그래프·CSV

| 방법 | round/accuracy | time/accuracy | 대표timeline | 최대queue |
|---|---|---|---|---|
| Full SD | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/B0/standard_plots/accuracy_vs_round.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/B0/standard_plots/accuracy_vs_time.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/B0/standard_plots/representative_round_timeline.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/B0/standard_plots/maximum_queue_snapshot.png) |
| C Only | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/B1/standard_plots/accuracy_vs_round.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/B1/standard_plots/accuracy_vs_time.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/B1/standard_plots/representative_round_timeline.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/B1/standard_plots/maximum_queue_snapshot.png) |
| D1 Only | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/B2/standard_plots/accuracy_vs_round.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/B2/standard_plots/accuracy_vs_time.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/B2/standard_plots/representative_round_timeline.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/B2/standard_plots/maximum_queue_snapshot.png) |
| MAX(C,D1) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/MAX/standard_plots/accuracy_vs_round.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/MAX/standard_plots/accuracy_vs_time.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/MAX/standard_plots/representative_round_timeline.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/MAX/standard_plots/maximum_queue_snapshot.png) |
| Cap15% | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/CAP15/standard_plots/accuracy_vs_round.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/CAP15/standard_plots/accuracy_vs_time.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/CAP15/standard_plots/representative_round_timeline.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/CAP15/standard_plots/maximum_queue_snapshot.png) |
| Cap10% | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/CAP10/standard_plots/accuracy_vs_round.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/CAP10/standard_plots/accuracy_vs_time.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/CAP10/standard_plots/representative_round_timeline.png) | [PNG](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/CAP10/standard_plots/maximum_queue_snapshot.png) |

[시간정확도합본](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/comparison/plots/accuracy_vs_time.png) · [round정확도합본](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/comparison/plots/accuracy_vs_round.png) · [전체RoundTime·straggler](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/final_review/total_round_time_and_straggler_ratio.png) · [읽기좋은BudgetHeatmap](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/final_review/applied_budget_heatmap_readable.png) · [SD곡선](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/comparison/plots/sd_upload_vs_round.png) · [Tier완료시간](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/comparison/plots/completion_by_network_tier.png) · [Idle비율](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/comparison/plots/sync_idle_vs_round.png) · [클래스정확도](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/comparison/plots/last20_class_accuracy.png) · [지표CSV](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/comparison/summary.csv) · [TTA CSV](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/main/seed42/comparison/tta.csv) · [Client기여](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/final_review/client_summary.csv) · [Client클래스기여](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/final_review/client_class_contributions.csv) · [독립감사](/home/sunmin/HSFL/src/results/20261121_budget_straggler_mitigation/result_review_20261122.json)
