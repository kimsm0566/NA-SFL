# NA-SFL Adaptive SD Transmission v1 — 구현·기능 검증

작성일: 2026-11-18

**구현 및 짧은 기능검증 완료 — 2026-11-18 22:33:37KST.** 최종 권위는 `recovery_02/status.implementation_and_smoke_verified`다. Controller/선택 CPU32, CUDA14건의고정·동적비율수치대조(Client/Server/Adam차이0), Aux분리/FedAvg상태지속, 실제CUDA가상callback20Jobs 기계적검사, A~G각3R·Client당2배치와별도τ1경계fixture가통과했다. 총8개짧은실행·24R·480Jobs·61,440원본visits이며장기본학습은없다.

**관측한 동작:** Proposed E는R1전원100%,R2의b1에서Client별90~100%,R3의b1에서80~98.198%로전송률이달라졌다. 기본τ.5에서는짧은학습의고불확실비율이커b가1에머무른다. 이는수식의clip결과이며버그나강제단조감소가아니다. τ1의경계fixture에서는고불확실count0→raw b.2→변화폭가드후R3 b.9를실제로확인했다. a와b각각의변화폭.1은최종곱r의변화폭이.1이라는뜻은아니다.

**원본 보존 및 감사 보정:** 원root.failed는학습실패가아니라CSV기본파서의약1e-16반올림차이로인한정확비교실패다. recovery_01에서round_trip CSV파서로모든감사를통과했고,뒤이어보고JSON의NumPy bool 변환에서실패했다. recovery_02는감사읽기와보고bool변환두파일만수정하고완료된모든GPU학습·수치대조·통과감사를재사용했다. 원래소스/원시/그림/실패상태·처음3913파일과원실행/복구01의787파일을보존했다. 학습·Controller·Loss·Optimizer·FCFS코드는원125파일중123파일과바이트동일하며GPU재학습·재평가·추가본학습은없다.

최종산출은진단13종+각실행표준4종의90PNG/PDF와계획JSON·Controller/시스템/전송량CSV다. 전체방문Entropy분모·이전라운드인과성·실제indices/labels/inputshape/payload·초기모델/분할/증강공통SHA가감사PASS다. 이번기본Clock은wall이고Network/Compute simulationOFF이므로가상시간/TTA개선·이질성하시간균형·장기수렴은미입증이다. 선택적virtual프로파일은실제ResNet18/AuxB meta/FX구조검사도통과했으나시스템시나리오본학습검증과구분한다.


사용자 [명세](../../../src/results/20261118_adaptive_sd_v1/inputs/user_spec.md)에 따라 기존 Phase2.5 학습 경로에 두 제어기를 추가했다. [현재 권위 상태](../../../src/results/20261118_adaptive_sd_v1/recovery_02/status.json)가 권위이며 준비/Smoke를 본학습이나TTA개선 입증으로 표현하지 않는다. 이번 자동 실행은 수치대조와 짧은 Smoke뿐이고 본학습 기본20R는 변경하지 않았다.

## 명세의 이해

`a_i`는 Client 사이의 완료시간 차이를 줄이려는 상대 계수이고, `b`는 학습의 불확실성에 따라 전체 예산을 조절하는 공통 계수다. 전송률은 `clip(b*a_i,r_min,1)`이며 실제 선택 개수는 `ceil(r_i*B)`다. R1은전체전송, R2는R1시간으로만계산한a와b1, R3은R2의시간·전체방문Entropy로계산한a/b를쓴다. 결정된 계획은불변이고모든Client의라운드통계를받기전에는다음계획을확정할수없다.

전송량을 줄여도 전체Client forward와전체detachAux학습은계속하므로 완료시간이전송률에비례한다는가정은성립하지않을수있다. 기본a업데이트는감소만가능하고FCFS Queue의영향도받는다. 따라서raw식과안전장치의적용값을분리하고queue-free시간을추가로보존한다. 계수복원은별도옵션이다. b는기본적으로재증가를허용한다. 어떤제어기도시간균형·정확도·TTA개선을보장하지않는다.

## 기존 코드 재사용과 추가 모듈

| 역할 | 재사용/추가 |
|---|---|
| Client/Server forward·backward·Adam | 기존 SFLV2Client/SFLV2Server 그대로 |
| Residual Aux B·독립Adam·detach 전체배치CE | 기존 Phase2.5 SelectiveClient 상속 |
| FCFS·Client thread/stream·작업/배치 순서 | 기존 `utils/deit_async.run_async_round` 그대로 |
| 데이터분할·배치·증강·평가·FedAvg/reset | 기존 build_owner/phase25 config/데이터함수 그대로 |
| 선택 개수·Mix80/Entropy/Random | 새 `adaptive_sd/selection.py`, 기존 RNG namespace/동률/정렬규칙 유지 |
| 시간·전역 제어기와 불변 계획 | 새 `adaptive_sd/controller.py` |
| 동적 전송률 전달·라운드 상태 | 새 train.py/AdaptiveClient |
| Client completion/queue-free/Entropy·예산 로그 | 새 telemetry.py/CSV/plan JSON |
| 선택적 online 가상시간 | 기존 virtual FCFS 엔진 바이트동일 + 새 virtual.py callback |
| 비교그래프·TTA 미측정 구분 | 새 report.py + 기존 표준4종 |

기존 동결104파일은 바이트 보존하고 새125파일/입력7개를동결했다. 기존Phase1/2/2.5와이전확장3,913파일·legacy소스/원시/모델registry를보호한다. 새 [코드 사용법](../../../src/adaptive_sd/README.md), [원본 보존·준비](../../../src/results/20261118_adaptive_sd_v1/preparation.json), [기본 설정](../../../src/results/20261118_adaptive_sd_v1/inputs/settings_default.json), [실행 범위](../../../src/results/20261118_adaptive_sd_v1/inputs/policy.json)를따른다. 활성source/관리/입력은수정하거나중복실행하지않는다.

## 설정과 시간 정의

ResNet18 CIFAR3×3 stem/cut2/[B,128,16,16]·CIFAR10·10×3000·α.1 balanced·B128/last56·Adam/FedAvg/reset/ServerAdam지속/AuxB지속·선택SD meanCE 무배율gradient 경로를유지한다. Aux gradient는backbone에전달하지않는다. 미선택cut위치직접gradient는0이지만fullClient BN 결합은남는다.

η는명세10절초기권장값 **.5**를기본으로사용한다(5절의1은기본수식검증에서Config override로지원). a_min/r_min=.1,b_min=.2,τ=.5,ρ=.2,예산EMA=.3,예산변화폭=.1,계수변화폭=.1,시간EMA=1(옵션),b복원ON/a복원OFF다. 예산EMA는첫활성업데이트부터초기화한다. Raw/EMA/clipped/safety/applied와연속하한횟수·복원여부를저장한다.

기존Phase2.5의Network/Compute simulation은OFF이므로이번기본Smoke도OFF다. 완료시간은원래round-origin→해당Client 마지막Job완료이며FedAvg/평가/보고를피드백에넣지않는다. 실제wall과가상시간을혼합하지않고, 기본조건의Simulated Time/TTA는null/미측정으로그린다. 모델전송량은논리payload로별도기록하고NetworkOFF의전송시간은미측정이다. Client라운드끝동기화대기와전체idle, Server서비스idle과물리GPUidle을구분한다.

가상시간옵션은일치하는ResolvedResNet18 FLOPs·TFLOPS·UL/DL·propagation을명시적으로제공할때만사용한다. VGG5/100명값이나8192·sleep·A5000실측정규화를자동대입하지않는다. 실제CUDA학습을가상FCFS사건순서에연결하며사후wall로그에가상시간을붙이지않는다. FullAux연산을upload전직렬계상하는보수적모델링가정과기존FLOPs제외항목이있고, 원래wall에서의Aux/Server겹침까지정밀재현하지는않는다. 이번가상callback의unit비용GPU검사는기계적fixture이며실제시스템환경/TTA결과가아니다. 실제가상환경본학습의TTA는별도조건검증이필요하다.

## 검증 범위

모델 없는 CPU 제어32개가통과했다. Controller 수식·완료통계의원본방문분모·인과성·하한·EMA·재증가·반올림·중복방지·기존20%선택 인덱스동등성·FCFS엔진 callback을검사한다. 모든코드는기존hsfl-keepalive 안의 /workspace/HSFL/src에서실행한다. 모델수치대조·학습·평가는GPU0만사용하고CPU fallback은없다.

이번GPU범위는고정/동적선택수치대조14건(B128/B56),Aux/Server/ClientAdam·FedAvg지속검증,가상callback실제CUDA20Jobs의기계적검사, A~G 각각3R×2batch/client Smoke다. 별도 `E_budget_stress`는 **τ1**로strict H/log10>τ count가0이되게하여R3의b감소를검증하는경계조건fixture다. 하이퍼파라미터튜닝이나추가성능정책으로해석하지않는다. 본학습20R·200R는자동시작하지않는다.

| 조건 | 시간 보정 | 전역 예산 | 선택 |
|---|---|---|---|
| A | OFF | Full100% | Full |
| B | OFF | 고정20%(R1 Full) | Mix80 |
| C | ON | 100% | Mix80 |
| D | OFF | Adaptive | Mix80 |
| E | ON | Adaptive | Mix80 |
| F | ON | Adaptive | Entropy only |
| G | ON | Adaptive | Random only |

모든정책의SD총량이다를수있으므로정확도뿐아니라누적SD/gradient/모델payload와같은정의의시간을함께보고한다. 30/40/45% TTA목표는기존Full SD의세seed가20R내도달한값에서사전에정했으나가상시간OFF조건에서는계산하지않는다. 짧은Smoke정확도를장기수렴·TTA개선으로해석하지않는다.

완료시기본표준4종(Round/Accuracy,학습+FedAvg/Accuracy,대표Timeline,최대대기Queue)과SD비율/budget/Client완료시간/gap/불확실성/정확도/시간/TTA/payload등진단그래프를연결한다.

## 검증·Controller·시스템 산출물

- [최종상태](../../../src/results/20261118_adaptive_sd_v1/recovery_02/status.json)
- [완료감사](../../../src/results/20261118_adaptive_sd_v1/recovery_02/completion_review.json)
- [CUDA수치검증](../../../src/results/20261118_adaptive_sd_v1/verification/verification.json)
- [모델없는CPU검사](../../../src/results/20261118_adaptive_sd_v1/controls.log)
- [통과Smoke감사](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/audit.json)
- [가상profile메타구조검사](../../../src/results/20261118_adaptive_sd_v1/virtual_profile_validation.json)
- [CSV정밀도원인확인](../../../src/results/20261118_adaptive_sd_v1/audit_precision_diagnosis.json)
- [비교JSON](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/comparison.json)
- [Smoke요약CSV](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/experiment_summary.csv)
- [TTA미측정CSV](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/tta.csv)
- [최종동결CLI](../../../src/results/20261118_adaptive_sd_v1/recovery_02/source/adaptive_sd/run_exp_main.py)

| 실행 | 원본visits | Server SD | R3 b | Controller 적용값 | 다음round Raw/EMA/Clipped/Applied | 시스템 |
|---|---:|---:|---:|---|---|---|
| A | 7680 | 7680 | 1.000 | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/A/controller_rounds.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/A/controller_decisions.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/A/system_rounds.csv) |
| B | 7680 | 3600 | 0.200 | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/B/controller_rounds.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/B/controller_decisions.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/B/system_rounds.csv) |
| C | 7680 | 7134 | 1.000 | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/C/controller_rounds.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/C/controller_decisions.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/C/system_rounds.csv) |
| D | 7680 | 7680 | 1.000 | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/D/controller_rounds.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/D/controller_decisions.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/D/system_rounds.csv) |
| E | 7680 | 7172 | 1.000 | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/E/controller_rounds.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/E/controller_decisions.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/E/system_rounds.csv) |
| E_budget_stress (τ1 경계fixture) | 7680 | 6944 | 0.900 | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/E_budget_stress/controller_rounds.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/E_budget_stress/controller_decisions.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/E_budget_stress/system_rounds.csv) |
| F | 7680 | 7178 | 1.000 | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/F/controller_rounds.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/F/controller_decisions.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/F/system_rounds.csv) |
| G | 7680 | 7160 | 1.000 | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/G/controller_rounds.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/G/controller_decisions.csv) | [CSV](../../../src/results/20261118_adaptive_sd_v1/smoke/G/system_rounds.csv) |

## 진단 그래프13종

- accuracy_vs_round: [PNG](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/accuracy_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/accuracy_vs_round.pdf)
- accuracy_vs_time: [PNG](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/accuracy_vs_time.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/accuracy_vs_time.pdf)
- auxiliary_accuracy_vs_round: [PNG](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/auxiliary_accuracy_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/auxiliary_accuracy_vs_round.pdf)
- client_completion_vs_round: [PNG](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/client_completion_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/client_completion_vs_round.pdf)
- client_sd_ratio_vs_round: [PNG](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/client_sd_ratio_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/client_sd_ratio_vs_round.pdf)
- completion_gap_vs_round: [PNG](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/completion_gap_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/completion_gap_vs_round.pdf)
- global_budget_vs_round: [PNG](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/global_budget_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/global_budget_vs_round.pdf)
- high_entropy_ratio_vs_round: [PNG](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/high_entropy_ratio_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/high_entropy_ratio_vs_round.pdf)
- payload_vs_round: [PNG](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/payload_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/payload_vs_round.pdf)
- queue_free_completion_vs_round: [PNG](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/queue_free_completion_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/queue_free_completion_vs_round.pdf)
- server_idle_queue_vs_round: [PNG](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/server_idle_queue_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/server_idle_queue_vs_round.pdf)
- test_loss_vs_round: [PNG](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/test_loss_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/test_loss_vs_round.pdf)
- tta_comparison: [PNG](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/tta_comparison.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/recovery_02/smoke/comparison/plots/tta_comparison.pdf)

## 각 실행 표준4종

진단Smoke정확도는성능결과가아니며각실행정확도합본을위진단에서제공한다. Timeline과최대Queue는실제해당방법의벽시계계측이고처리중/전송중을대기큐에포함하지않는다.

| 실행 | Round/Accuracy | 학습+FedAvg/Accuracy | 대표 Timeline | 최대대기Queue |
|---|---|---|---|---|
| A | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/A/standard_plots/accuracy_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/A/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/A/standard_plots/accuracy_vs_time.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/A/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/A/standard_plots/representative_round_timeline.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/A/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/A/standard_plots/maximum_queue_snapshot.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/A/standard_plots/maximum_queue_snapshot.pdf) |
| B | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/B/standard_plots/accuracy_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/B/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/B/standard_plots/accuracy_vs_time.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/B/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/B/standard_plots/representative_round_timeline.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/B/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/B/standard_plots/maximum_queue_snapshot.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/B/standard_plots/maximum_queue_snapshot.pdf) |
| C | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/C/standard_plots/accuracy_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/C/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/C/standard_plots/accuracy_vs_time.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/C/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/C/standard_plots/representative_round_timeline.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/C/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/C/standard_plots/maximum_queue_snapshot.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/C/standard_plots/maximum_queue_snapshot.pdf) |
| D | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/D/standard_plots/accuracy_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/D/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/D/standard_plots/accuracy_vs_time.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/D/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/D/standard_plots/representative_round_timeline.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/D/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/D/standard_plots/maximum_queue_snapshot.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/D/standard_plots/maximum_queue_snapshot.pdf) |
| E | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/E/standard_plots/accuracy_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/E/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/E/standard_plots/accuracy_vs_time.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/E/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/E/standard_plots/representative_round_timeline.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/E/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/E/standard_plots/maximum_queue_snapshot.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/E/standard_plots/maximum_queue_snapshot.pdf) |
| E_budget_stress | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/E_budget_stress/standard_plots/accuracy_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/E_budget_stress/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/E_budget_stress/standard_plots/accuracy_vs_time.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/E_budget_stress/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/E_budget_stress/standard_plots/representative_round_timeline.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/E_budget_stress/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/E_budget_stress/standard_plots/maximum_queue_snapshot.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/E_budget_stress/standard_plots/maximum_queue_snapshot.pdf) |
| F | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/F/standard_plots/accuracy_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/F/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/F/standard_plots/accuracy_vs_time.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/F/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/F/standard_plots/representative_round_timeline.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/F/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/F/standard_plots/maximum_queue_snapshot.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/F/standard_plots/maximum_queue_snapshot.pdf) |
| G | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/G/standard_plots/accuracy_vs_round.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/G/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/G/standard_plots/accuracy_vs_time.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/G/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/G/standard_plots/representative_round_timeline.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/G/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_v1/smoke/G/standard_plots/maximum_queue_snapshot.png) / [PDF](../../../src/results/20261118_adaptive_sd_v1/smoke/G/standard_plots/maximum_queue_snapshot.pdf) |
