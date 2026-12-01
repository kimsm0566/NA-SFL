# MergeSFL·HSFL 논문 적응 전략 — GPU1 공통 환경

2026-11-21 시작. 사용자의 “논문의 적응 전략 그대로” 지시와 미공개 세부값을 명시적으로 정해 진행하라는 승인을 따른다. 이전 두 방법의 각200R는 공개 코드의 고정 제어를 실행한 참고 결과이며 논문 전체 적응 전략 비교가 아니다.

## 완료 결과 — 2026-11-22 원시 재검토

**두 방법 각200R, 총400R가 2026-11-21 22:16:03 KST에 완료됐다.** completion_review 및 각 방법의 completion_audit가 PASS다. 11월22일 원시400R의 실제 visits·SD/gradient/model bytes·시간·정확도를 다시 합산하고 그림 hash와 source/input/기존1320파일 보존을 확인했다. 추가 학습·평가는 수행하지 않았다. [원시 재검토 JSON](../../../src/results/20261121_paper_adaptive_baselines_gpu1/result_review_20261122/review.json).

| 지표 | MergeSFL 적응형 | HSFL 적응형 |
|---|---:|---:|
| 완료 round | 200 | 200 |
| 최종 Test 정확도 | 66.09% | 74.31% |
| 최고 정확도 | 66.93% (R177) | 75.16% (R152) |
| 마지막10R 평균 | 66.015% | 74.300% |
| 가상 학습+모델 교환+집계 | 15105.08초 (4.196h) | 16176.50초 (4.494h) |
| 실제 CUDA 학습+집계 | 2037.71초 (33.96분) | 3888.30초 (64.80분) |
| 별도 실제 제어+모델 재분할 wall | 168.69초 | 0.42초 |
| 실제 표본 방문 | 2,638,104 | 6,000,000 |
| SD+labels | 345.803GB | 0 |
| cut gradient | 345.782GB | 0 |
| 모델 교환 (양방향 합) | 9.754GB | 178.938GB |
| 총 논리 전송량 | 701.338GB | 178.938GB |

GB는10^9bytes다. 물리 네트워크에서 실측한 트래픽이나4시간 동안의 실제 실행을 뜻하지 않는다. 주 시간은 가상 학습·모델 교환·집계이며 평가/보고/제어기 계산 비용은 제외한다. 실제 CUDA 시간과 제어 wall은 별도다.

| 정확도 목표 | MergeSFL 최초 도달 | HSFL 최초 도달 |
|---|---|---|
| 60% | R71 / 5347.15초 | R54 / 4374.58초 |
| 65% | R126 / 9527.74초 | R60 / 4856.63초 |
| 70% | 미도달 | R73 / 5914.98초 |
| 75% | 미도달 | R139 / 11259.75초 |

MergeSFL은 매 round 제어를 다시 계산했으며 batch12–128, KL0.03831–0.04350으로 ε=.05를 만족했다. 그러나 **실제 참여자는200R 내내 ID0–8의9명이며 ID9는 한 번도 선택되지 않았다.** GA의 KL 목적과 참여 이력 우선도가 이번 설정에서 모든 Client의 참여를 보장하지 않았다. 이전 고정 제어보다 표본 방문은43.97%로 감소했고 최종 정확도는5.97%p 낮았다. 가상 총시간88.61% 감소를 동일 학습량·동일 정확도에서의 speedup으로 해석하지 않는다. 정확도 차이를 특정 원인 하나로 확정하지 않는다.

HSFL은200R 모두 전원B128/full-local/cut6·server share0을 선택했다. 따라서 이 환경의 실제 동작은 전체 로컬 학습 후 전체 모델을 평균하는 방식이다. SD/gradient가0이어도 모델 교환178.938GB는 발생한다. 이전 fixed-cut HSFL과200개 Test 정확도가 모두 동일했고 가상 총시간은87.79% 감소했다. 이는 현재 공통 모델·연산·링크 조건에서 full-local 선택이 통신 비용을 줄인 결과이며 hetero-cut 사용 자체의 우월성을 입증하지 않는다.

미공개 solver 세부값을 명시적으로 보완한 단일seed·공통 환경 실험이다. 논문의 원래 모델·하드웨어·저자 미공개 설정까지 일치하는 재현 결과로 주장하지 않는다.

### 완료된 본학습 네 그래프

정확도는 두 방법을 같은 축에 겹친 합본이다. 각 PNG 옆에 같은 이름의 PDF가 있다.

| 종류 | 그래프 |
|---|---|
| round–정확도 | [두 방법 합본](../../../src/results/20261121_paper_adaptive_baselines_gpu1/comparison_plots/accuracy_vs_round.png) |
| 가상시간–정확도 | [두 방법 합본](../../../src/results/20261121_paper_adaptive_baselines_gpu1/comparison_plots/accuracy_vs_time.png) |
| 대표 round timeline | [MergeSFL R120](../../../src/results/20261121_paper_adaptive_baselines_gpu1/main/MergeSFL/standard_plots/representative_round_timeline.png), [HSFL R21](../../../src/results/20261121_paper_adaptive_baselines_gpu1/main/HSFL/standard_plots/representative_round_timeline.png) |
| 최대 SD 대기 queue | [MergeSFL](../../../src/results/20261121_paper_adaptive_baselines_gpu1/main/MergeSFL/standard_plots/maximum_queue_snapshot.png), [HSFL](../../../src/results/20261121_paper_adaptive_baselines_gpu1/main/HSFL/standard_plots/maximum_queue_snapshot.png) |

Merge 최대 대기8은 feature merge barrier에서 준비된 feature가 다른 Client를 기다리는 값이다. HSFL은 full-local이므로 SD 서버 서비스·대기queue가0이다. 물리 GPU utilization이나 지속적인 공유 서버 혼잡과 구분한다.

아래는 실행 당시의 준비·시작 기록이다.

**20:15:47 KST 시작 검토 PASS:** 관리1069, GPU1 Merge 본학습3/200R 완료를 확인했다. 이후 HSFL fresh200R가 이어진다. CUDA 모든 cut/full-local 전환의 state·momentum 최대차이0, 불균등 배치 gradient/LR/가중집계 최대차이1.49e−8이다. 두 방법200R 제어 사전검사와 각2R×2batch smoke(총4R/7212visits), 16개 PNG/PDF, source223/input9/기존1320파일 보존을 통과했다. [시작 감사](../../../src/results/20261121_paper_adaptive_baselines_gpu1/launch_review.json). 전체400R 완료를 뜻하지 않는다.

Merge 첫 라운드는9명/B12–128·12528visits다. 사전200R에서195개 서로 다른 계획이 나왔다. HSFL은 공통 환경200R 모두 전원 full-local/B128을 선택했으며 서버 share0이다. 별도 빠른 링크 검사에서는 split을 선택했다. 현재 환경에서 같은 선택이 반복되는 것과 제어기 비활성화는 구분한다.

현재 상태는 [status.json](../../../src/results/20261121_paper_adaptive_baselines_gpu1/status.json)이 권위다. 이 문서의 준비 설명은 학습 완료를 뜻하지 않는다. 실행 순서는 CUDA 수치 대조·200R 제어기 사전 검사 → 각2R×2batch smoke와 감사 → MergeSFL fresh200R → HSFL fresh200R → 감사·합본 그림이다. 실패 시 후속 학습을 차단하며 자동 재시도·checkpoint 재개·추가 seed는 없다.

## 공개 저장소를 다시 확인한 결과

2026-11-21 GitHub의 브랜치 목록과 전체 파일 트리를 다시 조회했다. 두 저장소 모두 main만 있으며 고정 사본의 commit과 일치한다.

- MergeSFL: commit 89802ed4928ec8cf7aeb09164da40a069011c4a2. [training_utils.py control()](https://github.com/ymliao98/MergeSFL/blob/89802ed4928ec8cf7aeb09164da40a069011c4a2/training_utils.py#L54-L60)은 무작위 참여자·고정 배치를 반환한다. GA/KL 기반 참여자·배치 최적화는 구현되어 있지 않다.
- HSFL: commit 35b431cee13e502959762a561d82fd0a3defda91. [서버 초기화](https://github.com/rumeng0225/HSFL/blob/35b431cee13e502959762a561d82fd0a3defda91/Code/modules/servers/SFLServerFedAvg.py#L31-L32)는 동일 배치와 cut2를 지정한다. [README](https://github.com/rumeng0225/HSFL/blob/35b431cee13e502959762a561d82fd0a3defda91/README.md)는 batch_sizes와 train_layer를 직접 수정하도록 안내한다. 논문의 공동 최적화기는 공개 코드에서 찾지 못했다.

학습 함수는 고정 공개 소스의 AST를 그대로 호출한다. 적응 제어와 그에 필요한 배치 비례 LR/집계 및 cut 변경 상태 이동은 별도 사본에서 구현했다. 정확히 저자와 같은 미공개 구현을 복원했다고 주장하지 않는다.

## 환경·알고리즘

공통 환경은 CIFAR10/ResNet18(스템 maxpool 없음), disjoint10×3000, Dirichlet α=.1, seed42, Client 각1.5TFLOPS/Server 총20TFLOPS다. 이전 GPU1 실행의 partition·초기 모델·200R 링크 trace를 그대로 복사했다. ID0–2/3–6/7–9의 UL/DL은 각각9–11/45–55/90–110Mbps, 방향·Client·round별 독립이다. GPU1 Quadro RTX5000(UUID029a…dd50)만 사용한다.

적응 배치와 참여자 선택에 따라 실제 표본 방문 수가 달라진다. 동일 데이터 풀·초기 모델·네트워크 조건을 비교하며, 실제 방문 ID/labels/입력 hash/학습량을 기록한다. 동일 표본 방문량을 보장하는 비교로 해석하지 않는다.

| 항목 | MergeSFL | HSFL |
|---|---|---|
| 제어 | EMA μ/β, 참여 이력 우선도, GA, KL 제약, 정수 배치 | 배치 후보표, cut 탐색, 서버 자원 이분 탐색, 교대 최적화 |
| 학습 | 공유 top feature merge, 공개 N/b cut gradient | Client별 private top 또는 전체 로컬 학습 |
| 배치/횟수 | 최대128, τ24 full minibatches, 필요 시 로컬 데이터 재순회 | 후보32/64/96/128, 1 local epoch, tail 유지 |
| 집계 | 논문 Eq17에 따라 bottom 배치 비례 가중평균 | 전체 모델 표본 비례 가중평균 |
| optimizer | SGD base.1×.993^(R−1), 하한.005, Client LR=base×b/128, round마다 reset | Nesterov.01→.0001 cosine200, momentum.9/wd.0001, 상태 지속 |
| cut | layer2 뒤, 기존 GPU0의 canonical cut2 | stem/layer1/layer2/layer3/avgpool 뒤 및 full-local |

새 HSFL cut ID1–6은 위 공통 모델의 경계 이름이다. 기존 모델/논문 숫자와 혼동하지 않는다. cut이 바뀌면 canonical parameter name을 통해 momentum을 옮긴다. full-local을 선택한 Client는 SD/gradient 전송과 서버 자원을 사용하지 않으며 전체 모델을 교환한다. 동일 Client 연산 성능·표본 수에서는 배치가 같게 선택될 수 있다.

Merge plan의 server_shares_flops_s에는 각 참여자가 사용하는 동일한 공유 top 용량20TFLOPS가 반복 기록된다. 이를 합산해 총 용량으로 해석하지 않는다. 실제 시계는 shared_service_group마다 합친 batch를 단 하나의20TFLOPS top에서 처리한다. HSFL의 같은 필드는 분리된 private share이므로 합이20TFLOPS 이하인지 검사한다.

## 명시한 미공개 값과 수식 처리

기계 판독 명세는 [adaptive_policy.json](../../../src/results/20261121_paper_adaptive_baselines_gpu1/inputs/adaptive_policy.json)이다.

- Merge GA: population64/generations50/초기5명/mutation.1, KL ε=.05, solver/정수 repair 각512회. τ24는 공통 모델의 비교용 설정이며 논문 AlexNet의 τ 값을 재현한다고 쓰지 않는다.
- Merge B/c=1280 sample-equivalents: 기존 공통 환경에는 공유 PS ingress 병목이 없으므로 최대10×128의 비구속 상한으로 둔다. 물리 Mbps와의 변환을 임의로 만들지 않는다. 이 설정에서 ingress 제약이 활성화되는 성능은 검증하지 않는다.
- Merge Eq9 인쇄식은 느린 Client의 batch0을 만들므로 floor(D×t_fast/t_i), 하한1로 해석한다. Eq14의 Δ는 비음수 증가로 명시하고 공개되지 않은 dual solver 대신 SLSQP primal + 정수 repair를 사용한다. KL 제약을 만족하지 못하면 학습 계획을 내보내지 않는다.
- HSFL 배치 후보표와 극단 그룹 수2, iteration ratio1.99, 최대64회, tolerance1e−8을 명시한다. 동일 부하에서는 최대 공통 batch를 선택한다.
- HSFL Alg1의 누락된 최소시간 갱신을 적용한다. Alg2는 Eq23의 단조 감소 Psi에 맞는 bracket/update 방향을 사용한다.
- 프로파일은 실제 CUDA 모델의 Conv/Linear MAC2·BN7·ReLU/residual add·pool 연산을 센다. backward는 forward2배다. 제어기의 Eq20은 표본당 모델 FLOPs·feature 전송 근사이고, 실행 시계는 optimizer·실제 labels·모델 buffer bytes까지 별도로 반영한다.

주 시간은 가상 학습+모델 교환+집계다. 평가·보고·checkpoint는 제외한다. 실제 CUDA 학습+집계 wall과 제어/모델 재분할 wall을 별도 기록한다. 실제 제어기 CPU wall을 가상 Client FLOPs로 임의 변환하지 않으므로, 이 가상시간은 제어기 계산 비용까지 포함한 원 논문 절대 시간 재현이 아니다.

## 검증·산출 경로

- [CUDA 수치 검사](../../../src/results/20261121_paper_adaptive_baselines_gpu1/verification/numerical_checks.json): 모든 cut 및 full-local 전환의 state/momentum, 불균등 batch gradient·LR·집계, integer buffer 평균.
- [제어 검사](../../../src/results/20261121_paper_adaptive_baselines_gpu1/verification/control_checks.json): 두 방법200R feasibility, 네트워크 변경 반응, HSFL split/resource 분기. 완료 전에는 파일이 없을 수 있다.
- [smoke gate](../../../src/results/20261121_paper_adaptive_baselines_gpu1/smoke_gate.json), [최종 감사](../../../src/results/20261121_paper_adaptive_baselines_gpu1/completion_review.json): 실행 단계 도달 후 생성된다.
- [MergeSFL 결과](../../../src/results/20261121_paper_adaptive_baselines_gpu1/main/MergeSFL/), [HSFL 결과](../../../src/results/20261121_paper_adaptive_baselines_gpu1/main/HSFL/): rounds.json 및 rounds/NNN의 plan/jobs/system/metrics 원시.
- 각 방법 standard_plots/: accuracy_vs_round, accuracy_vs_time, representative_round_timeline, maximum_queue_snapshot의 PNG/PDF와 manifest. 전체 로컬 학습에서는 실제 로컬 계산 구간과 SD queue0을 표시한다.
- comparison_plots/: 두 방법의 round/time 정확도 합본 PNG/PDF.

개발 소스는 src/paper_adaptive_baselines/, 실제 실행은 새 결과 묶음의 source/runner/paper_launch.py다. 이전 고정 baseline 및 이전 논문 재구현 묶음의1320파일을 hash로 보호한다. 활성 source/input 수정과 중복 실행을 금지한다.

완료된 smoke의 네 그림은 아래와 같다. 정확도·수렴 본실험 결과로 해석하지 않는다. 각 PNG 옆 같은 이름의 PDF가 있다.

| 방법 | round–정확도 | 가상시간–정확도 | 대표 timeline | 최대 queue |
|---|---|---|---|---|
| MergeSFL smoke | [PNG](../../../src/results/20261121_paper_adaptive_baselines_gpu1/smoke/MergeSFL/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261121_paper_adaptive_baselines_gpu1/smoke/MergeSFL/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261121_paper_adaptive_baselines_gpu1/smoke/MergeSFL/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261121_paper_adaptive_baselines_gpu1/smoke/MergeSFL/standard_plots/maximum_queue_snapshot.png) |
| HSFL smoke | [PNG](../../../src/results/20261121_paper_adaptive_baselines_gpu1/smoke/HSFL/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261121_paper_adaptive_baselines_gpu1/smoke/HSFL/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261121_paper_adaptive_baselines_gpu1/smoke/HSFL/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261121_paper_adaptive_baselines_gpu1/smoke/HSFL/standard_plots/maximum_queue_snapshot.png) |
