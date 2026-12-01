# New D · Mix80/Top100 · Early-Exit 평가

## 2026-11-25 완료 결과 검토

11/24 **22:43:03KST** 세 방법 각100R/총300R·72000Jobs·900만visits 완료. 새 status.completed와 completion_review/audit 모두PASS. `result_review_20261125/review.json`은300R 정수 EE counters/모든Test10000·가상학습+집계재적분·SD합산·source172/input/보호1496 SHA·합본20PNG/PDF SHA를 독립 대조했다. A0는 기존MAX100R FullServer 정확도·가상시각 exact다. 새 학습/평가/재개는 하지 않았다.

|방법|최종 EE|최고 EE|last10 EE|최종 FullServer|last10 FullServer|가상초|SD GB|
|---|---:|---:|---:|---:|---:|---:|---:|
|A0 기존D1+Mix80|83.32|84.92|82.914|66.02|69.772|17701.28|137.074|
|A1 NewD+Mix80|82.34|84.57|82.030|54.05|61.908|11190.01|100.418|
|A2 NewD+Top100|85.14|85.14|83.182|59.02|62.990|11187.07|100.222|

A2는 A0 대비 가상시간−36.80%·SD−26.88%·last10 EE+.268%p이며 A1 대비 last10 EE+1.152%p다. 단일seed이므로 통계적우세미확정. A1은시간−36.78%/last10 EE−.884%p다. A1 vs A0는+.2·D하한·EMA상태기준의변경을함께포함한다. FullServer last10은 A1−7.864/A2−6.782%p로 하락했다.

### EE 기준 TTA (가상초, 괄호는 첫도달Round)

|방법|70% first|75% first|80% first|80% Stable3|
|---|---:|---:|---:|---:|
|A0|5153.10(R15)|7767.52(R32)|10559.55(R51)|11135.13(R55)|
|A1|4774.34(R15)|6063.83(R32)|7039.54(R45)|9297.94(R75)|
|A2|4997.82(R18)|5453.25(R24)|7189.19(R47)|7637.99(R53)|

Stable3는연속3회목표이상인구간의첫round시각이다. A2의80% first는A0대비−31.92%, Stable3는−31.41%. A1은80% first가A2보다빠르지만Stable3는늦다. A2만85%최초도달R92/10579.03초·Stable3미도달. 확장50–85%표는 `result_review_20261125/early_exit_tta_extended.csv`다.

### Straggler·추론경로

|지표|A0|A1|A2|
|---|---:|---:|---:|
|last20 저속Client 실제전송비율|20.844%|10.167%|10.167%|
|last20 평균Client 동기화대기(가상초)|80.228|39.592|39.586|
|last20 최장−최단Client 완료시각(가상초)|122.984|58.514|58.514|
|last10 Test offload 비율|3.512%|3.566%|2.812%|
|last10 LocalOnly 정확도|82.781%|82.047%|83.090%|
|last10 AcceptedLocal 정확도(조건부수합산)|84.309%|83.648%|84.385%|
|last10 RoutedServer 정확도(조건부수합산)|44.590%|38.278%|41.607%|

A1/A2 저속전송은C.1과ceil(B128→13/B56→6)로10.167%하한에머문다. A2 동기화대기−50.66%·완료격차−52.42%이나 last20모든round최종완료Client는여전히저속그룹이다. 서버idle99.59–99.61%,평균대기Q약.000021–.000045Jobs로지속서버큐병목은아니다.

EE는last10약96–97%를로컬종료하여Aux성능의영향이크다. A2 last10 EE83.182%는LocalOnly83.090%보다+.092%p이며서버분기의전체정확도순기여는작다. FullServer전체와RoutedServer조건부는평가표본이다르므로그차이를직접서버열화량으로해석하지않는다. 라우팅된어려운표본성능및서버학습약화는별도로봐야한다.

### 완료 그림/표

2026-11-25 후속 엔트로피분포: [A0/A1/A2 100R histogram heatmap](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/entropy_distributions/entropy_by_round_heatmaps.png), [A2 R1/5/10/25/50/100 분포](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/entropy_distributions/A2_selected_round_distributions.png), [A2 분위수·threshold별초과율](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/entropy_distributions/A2_quantiles_and_threshold_tails.png). 각PDF/round_entropy_summary.csv/client_round_entropy_summary.csv/histogramNPZ/review.json 같은폴더. 기존300R×30000=900만 원본학습visits entropy/log10를재집계했고histogram합계검증·선택라운드그림시각확인. 선택된SD만이아닌모든원본방문표본의Aux업데이트전logits이며라운드내LocalBackbone표현이다. **Test전체분포는저장되지않았고checkpoint도없어복원불가**; postFedAvg GlobalBackbone/LocalAux Test에는H>.5의기존counter만있다. 다른threshold의Test offload/정확도를학습분포에서추정해확정하지않는다. A2 R1→100 중앙값.5694→.0715/P90 .9051→.3634/학습H>.5 59.63→2.967%/Test H>.5 58.54→2.07%다. 후반distribution저엔트로피이동은분명하지만threshold변경효과/서버정확도향상은추가평가없이는확정할수없다. 생성기src/early_exit_d/plot_entropy_evolution.py·새학습/평가없음.

2026-11-25 후속 초반/중반/마지막 Client 완료시각: [세 방법×R3/R50/R100 합본](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/client_completion_phases/all_methods_early_middle_final.png), 단독 [A0](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/client_completion_phases/A0_early_middle_final.png)/[A1](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/client_completion_phases/A1_early_middle_final.png)/[A2](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/client_completion_phases/A2_early_middle_final.png). 같은폴더PDF/client_completion.csv/phase_summary.csv/review.json 제공. 초반은2Rfull warmup후첫적응R3, 중반R50, 마지막R100이다. 완료시각은round원점부터각Client최종job 업데이트끝까지가상초이며연산/통신/서버대기/gradient반환을포함·FedAvg/모델전송/Test제외다. 색막대는실제GPU가계속바빴다는뜻이아닌완료까지경과시간이며회색빗금은마지막Client를기다리는sync대기다. 각열내방법간축동일/초반열과나머지열축다름. 9round×10Client90개완료시각을rawjobs의client_complete_s최댓값과대조PASS·합본시각확인. R3최종업데이트는모두603.97초, R50 A0/A1/A2=142.78/68.73/68.73초, R100=148.81/73.97/73.97초다. R100평균sync대기87.01/42.38/42.29초이며느린그룹이아직최종완료다. 생성기src/early_exit_d/plot_completion_phases.py·모델없는분석만실행.

2026-11-25 후속 C/D 라운드별 요청: [세 방법 전체평균 C/D/최종/실제비율](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/cd_budget_diagnostics/cd_budget_mean_all_methods.png), 네트워크그룹별 [A0](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/cd_budget_diagnostics/A0_cd_budget_by_network_tier.png) / [A1](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/cd_budget_diagnostics/A1_cd_budget_by_network_tier.png) / [A2](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/cd_budget_diagnostics/A2_cd_budget_by_network_tier.png), [Client별 C/D/최종 heatmaps](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/cd_budget_diagnostics/client_budget_heatmaps.png). 각PDF·Client-round CSV·last20그룹표·review.json을같은폴더에보존했다. 3000Client-round의C/최종값을plan·D값을applies_to_round가일치하는이전결정·실제비율을ceil128/56와대조PASS. 해당R에적용된예산이며R관측으로정하는R+1예산과구분한다. 평균최종비율은Client별max한뒤평균이며max(평균C,평균D)가아니다. C의수식은동일하지만관측완료시간이달라방법별C곡선은달라진다. R1/R2는Full SD이고R2 C는이미감소할수있지만D1에가려진다.

last20저속그룹평균C/D/최종/실제: A0 10.00/20.387/20.387/20.844%, A1 10.00/.408/10.00/10.167%, A2 10.00/.374/10.00/10.167%다. NewD에서D가.1미만이어도C/MAX때문에최종은.1이상이다. 중간그룹도평균C10%지만일부Client D가.1보다커서최종평균이약10.32%다. 평균그래프만으로개별Client지배관계를단정하지않는다. 생성기 `src/early_exit_d/plot_cd_budgets.py`; 모델없는분석만실행·기존동결소스/원시수정없음. 전체평균과A2그룹그림을시각확인했다.

- [EE–round](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/early_exit_accuracy_vs_round.png), [EE–virtualtime](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/early_exit_accuracy_vs_cumulative_training_fedavg_s.png)
- [FullServer–round](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/server_test_accuracy_vs_round.png), [FullServer–time](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/server_test_accuracy_vs_cumulative_training_fedavg_s.png)
- [SD량](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/sd_upload_bytes.png), [실제비율](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/actual_sd_ratio.png), [Test offload](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/server_offloading_ratio_vs_round.png)
- 각방법네표준그림: [A0](../../../src/results/20261124_early_exit_new_d_attempt02/main/seed42/A0/standard_plots/), [A1](../../../src/results/20261124_early_exit_new_d_attempt02/main/seed42/A1/standard_plots/), [A2](../../../src/results/20261124_early_exit_new_d_attempt02/main/seed42/A2/standard_plots/). 각 PNG/PDF 및 manifest 보존.
- [합본표](../../../src/results/20261124_early_exit_new_d_attempt02/main/comparison/summary.csv), [독립검토](../../../src/results/20261124_early_exit_new_d_attempt02/result_review_20261125/review.json). 원라운드/시간그림을시각확인했다.

이하 시작/설계는 과거 기록이다.

**18:34:24KST 본학습 시작 확인:** attempt02 manager1875/child2057·GPU0 `main_A0` 시작. 제어14/CUDA평가1/CUDA학습수치14·세3R smoke(9R/180Jobs/23040visits)·원시감사/24표준PNG·PDF PASS. 원래 학습helper7개 SHA 동일, A0 smoke는 기존 MAX 정확도·가상시각 exact다. `startup_review.json` 기록. A0→A1→A2 각100R 순차이며 전체완료를 뜻하지 않는다.

사용자 2026-11-24 지시: A1/A2 seed42 각100R. 기존 MAX는 checkpoint가 없어 EE 소급 측정 불가능함을 알린 뒤 사용자가 **A0도 fresh100R** 실행을 승인했다. 새 `src/results/20261124_early_exit_new_d_attempt02/status.json`이 권위다. 이 문서는 설계/실행 기록이며 전체 완료를 뜻하지 않는다.

## 조건과 변경 범위

- A0: 기존 MAX(C,D1), +.2/최소.2/기존 hidden EMA, Mix80를 그대로 재현한다.
- A1: MAX(C,NewD), Mix80. NewD raw=Client별 모든 원본 방문 샘플의 normalized entropy>.5 비율. R2 통계로 R3부터 갱신. `ema=.7*previous_applied_d+.3*raw`, 적용값은 previous±.1 및[0,1]로 제한한다. 초기 d=1, R1/R2 full이다.
- A2: A1과 동일하되 SD 선택을 stable entropy top ceil(rB)로 바꾼다. threshold>.5는 예산 통계에만 사용하며 top-k 필터가 아니다. 동점은 원래 batch 위치 순, 전송은 선택된 원래 위치 순이다.
- C는 기존 TimeBalancer 그대로: 하한.1/eta.5/최대변화.1/시간EMA1/복원OFF. MAX 결합으로 실제 비율은 .1 이상이며 ceil 때문에 실제 sample 비율은 더 클 수 있다. Cap10 정책은 적용하지 않는다.
- A1은 +.2와 D 하한을 함께 제거하고, 명세대로 이전 applied d에 EMA를 적용한다. 따라서 기존 hidden EMA와도 다르며 +.2 하나만의 효과로 해석하지 않는다.
- ResNet18/CIFAR10/cut2/10×3000/α.1/B128-last56/seed42/Adam/FCFS/FedAvg·독립Local Aux/기존 학습·증강·선택 RNG 유지. Client1.5/Server20TFLOPS. 3/4/3명 independent UL/DL9–11/45–55/90–110Mbps를 매 라운드 재추출하는 기존100R trace를 복사한다.
- KD/Proxy gradient/Server replay/추가 로컬 backbone loss OFF. Aux는 detached 전체batch CE로 학습·optimizer지속/FedAvg없음. 기존 실험/모델/원시는 보존한다.

## 평가 프로토콜: 이후 실험의 기본

Test class k를 각 Client의 실제 학습 n_ik/sum_j n_jk 비율로 배분한다. quota 내림 뒤 소수부 큰 순(동률ClientID)으로 잔여 배정한다. 별도 seed namespace로 class별 Test 인덱스를 섞는다. 전체10000장을 정확히 한 번씩 배정하고 Client별 Test 수는 강제 균등화하지 않는다. `inputs/test_partition.json`에 공통인덱스/클래스수/해시를 저장하고 각 실행의 분할과 대조한다. 학습에 없는 class는 실패시킨다.

매 라운드 FedAvg 후 broadcast된 Global Client Backbone + 해당 Client의 최신 Local Auxiliary + 현재 Server로 평가한다. entropy는 `-sum(p log p)/log(10)`이다. <=.5면Aux, >.5면Server 예측이다. Test는 예산/threshold/학습 갱신에 사용하지 않는다. eval/inference_mode 적용·모듈 mode 복원·모델state SHA 및 CPU/CUDA RNG 불변을 검사한다.

Primary=전체 정답 수/10000의 Early-Exit Accuracy. Secondary=기존 Full-Server Accuracy, Local-Only, Offloading ratio, Accepted Local Accuracy, Routed Server Accuracy. 빈 조건부 경로는 null. Client별 정수 counters 및 전체 counters를 기록한다. EE를 `(accepted_correct+routed_correct)/N`으로 검증한다. inference upload bytes=실제 routed 수×SD sample bytes이며 label은 추론에 불필요해 제외한다. Full-Server 진단용 전체 forward는 배포 inference 통신량으로 계산하지 않는다.

기존 원래 순서 Full-Server `_evaluate`를 유지하고 새 Client분할 진단 Full-Server도 기록한다. 평가 batch구성 변경에 따른 수치경계 차이는 관찰하며 감사 허용폭은 .05%p다. 제시된 정확도 분해식은 조건부 경로가 비지 않을 때 동일하다. post-FedAvg와 Local Aux의 표현 불일치는 EE 결과에 그대로 반영하며 평가 전에 재학습/보정하지 않는다. 별도의 pre-FedAvg Test 평가는 추가하지 않았다.

주 시간은 가상 학습+집계/모델교환이며 두 Test 평가/보고를 모두 제외한다. actual training/FedAvg/원래Test/새EE평가wall은 분리 저장한다. TTA50/60/65/70은 EE와 Full-Server 각각 계산하며 Stable3은 연속구간 첫 시각/확인round 별도다.

## 실행/검증/산출

새 physical `/mnt/data/sunmin/HSFL_results/20261124_early_exit_new_d_attempt02` + logical src/results symlink. 기존 hsfl-keepalive 안에서만 실행한다. GPU0 A5000 UUID7d535… 선정(사용자 GPU 미지정·이전동일GPU). 시작 전 두GPU idle/프로세스없음, data디스크1.5TiB 여유 확인.

첫 `20261124_early_exit_new_d`는 제어14/CUDA평가fixture1/학습수치14 PASS 뒤 smoke A0 R1 학습 후 새 평가 loader가 `sample_ids must match labels`로 중단했다. 기존 build_loader는 이미 subset된 image/label을 요구하는데 전체배열과 subsetID를 넘긴 연결 오류다. 본학습0R/후속없음이며 원본소스/실패원시/상태를 보존했다. attempt02에서는 loader에 image/label/ID를 함께 subset하고 빈Client를 건너뛰도록 수정·CUDA fixture도 길이와ID정렬을 검사하도록 강화했다. 첫실패폴더 전체를 추가SHA보호한다. 중단된 모델을 재개하지 않고 별도 동결사본으로 모든 gate부터 진행한다.

관리자는 모델없는 제어검사 → CUDA 평가 oracle fixture → 기존 CUDA 학습 수치검사 → A0/A1/A2 각3R×2batch smoke 및 원시감사 → 세 fresh100R 및 감사/합본 보고 순이다. A0는 기존 MAX와 accuracy/virtual time을 smoke3R·main100R replay대조한다. 오류 시 후속 차단, 자동재시도/재개/추가seed/완료후 후속학습 없음. 기존 checkpoint가 없으므로 A0 새 학습이 필요했고 사용자 승인받았다. 이번에도 checkpoint 저장/재개는 하지 않으며 라운드별 지표·정수counter를 보존한다.

`source_sha256.json`172파일/input SHA/기존1259파일보호. 각run training_accuracy.csv에6지표·정수counter·EE평가wall을 추가한다. early_exit_client_round.csv, rounds/RR/early_exit.json에client별counter와모델hash를 저장한다. 나머지 원시entropy/selection/jobs/system/controller/tx는 보존한다. 각run 네 표준그림에서 정확도는 EE primary로 표시하며 별도합본에 EE/FullServer/Local/Offload round·time, tx 및 TTA 표를 만든다.

개발코드 `src/early_exit_d/`, 실행코드는 새 bundle source의 동결사본이다. 현재 진행/완료는 새status 및 audit/completion_review를 확인한다.
