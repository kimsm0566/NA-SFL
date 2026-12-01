# MergeSFL·HSFL — GPU0 공통 환경의 α=.1·각200R

**후속 해석 정정:** 이 결과는 공개 코드의 고정 제어를 사용한 참고 실험이다. 논문의 네트워크 적응 전략 전체를 실행한 결과로 사용하지 않는다. 사용자가 요청한 적응 전략을 연결한 새 실험은 [별도 기록](../03-paper-adaptive-baselines/README.md)을 따른다. 아래 원시 수치·그림은 당시 실행 그대로 보존한다.

2026-11-21 작성. 사용자 “gpu1에서 디리클렛0.1일때 각각200라운드, 지금gpu0에서 쓰는 시뮬환경이랑 동일하게 네트워크랑 클라이언트 세팅 둘다” 지시를 따른다.

## 200R 최종 결과 — 2026-11-21 확인

**2026-11-21 03:27:16 KST 두 방법 모두200R 완료·completion_review PASS.** 동일 ResNet18/cut2·10명×3000·B128/56·α=.1·seed42·200R 공통 네트워크 trace에서 총400R/1200만visits다. 본학습 후 추가 학습을 예약하지 않았다.

| 방법 | 최종 Test | 최고 Test | 최고 round | last10 평균 | 가상 학습+집계 | 실제 CUDA 학습+집계 |
|---|---:|---:|---:|---:|---:|---:|
| MergeSFL | 72.06% | 73.52% | 194 | 72.442% | 132584.13초 (36.83시간) | 4409.83초 (73.50분) |
| HSFL | 74.31% | 75.16% | 152 | 74.300% | 132512.54초 (36.81시간) | 5287.60초 (88.13분) |

가상 시계와 실제 wall은 서로 다른 측정이다. 둘 다 평가·보고·checkpoint를 제외한 학습+집계이며, 물리 실험이36.8시간 동안 실행됐다는 뜻이 아니다.

이번 한 seed에서 HSFL은 MergeSFL보다 최종+2.25%p, last10+1.858%p 높았다. 전체 가상 시간 차이는HSFL−0.054%로 거의 같았다. 70% 최초 도달은 HSFL R73/48461.10초(13.46h), MergeSFL R100/66485.67초(18.47h)로 HSFL의 가상 TTA70이27.11% 짧았다. 다만60% 도달은 Merge R38, HSFL R54로 학습 초기부터 HSFL이 항상 앞선 것은 아니다. 75%는 HSFL R139에서 처음 도달했고 Merge는200R 내 미도달이다.

| Test 목표 | MergeSFL 최초 round / 가상초 | HSFL 최초 round / 가상초 |
|---|---|---|
| 60% | 38 / 25370.66 | 54 / 35840.04 |
| 65% | 61 / 40502.33 | 60 / 39786.96 |
| 70% | 100 / 66485.67 | 73 / 48461.10 |
| 75% | 미도달 | 139 / 92247.92 |

학습·집계·optimizer 차이까지 합친 단일 seed 비교다. GA/KL 배치 조절과 HSFL 공동 자원 최적화기를 사용하지 않았고 HSFL private server는각2TFLOPS 고정 공유다. 따라서 원 논문 전체 최적화 알고리즘의 우월성·시스템 speedup 재현으로 일반화하지 않는다.

[독립 결과 검토 JSON](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/result_review_20261121/review.json) · [요약 CSV](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/result_review_20261121/summary.csv) · [완료 감사](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/completion_review.json)

### 본학습 비교와 네 그래프

두 방법의 동일 조건 정확도 곡선은 [라운드 비교 PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/comparison_plots/accuracy_vs_round.png), [가상시간 비교 PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/comparison_plots/accuracy_vs_time.png)이며 같은 폴더에 PDF가 있다.

| 본학습 | round/accuracy | time/accuracy | 대표 timeline | 최대 queue |
|---|---|---|---|---|
| MergeSFL | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/main/MergeSFL/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/main/MergeSFL/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/main/MergeSFL/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/main/MergeSFL/standard_plots/maximum_queue_snapshot.png) |
| HSFL | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/main/HSFL/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/main/HSFL/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/main/HSFL/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/main/HSFL/standard_plots/maximum_queue_snapshot.png) |

대표 round는 Merge R73, HSFL R21이다. Merge의 최대 대기는 barrier를 기다리는9개 완전수신 feature packet이고 HSFL은private server 즉시 서비스 구조여서 정의상 대기queue0이다. 이를 물리 네트워크 FIFO 또는 지속적인 shared-server 혼잡 비교로 해석하지 않는다.

양쪽 각200R·600만visits 및 200R 전체 공통 sampleID/labels/증강inputSHA 감사가 완료됐다. 이번 조회에서도 원시정확도·누적시간을 재계산하고16개 표준 PNG/PDF 및4개 비교그림의 SHA·source215/protected226 보존을 확인했다. 새 GPU 학습·평가·재개는 없었다. 아래 시작 확인은 과거 기록이다.

**00:26:17 KST 본학습 시작:** 두 방법의 CUDA 수치 대조·각2R×2batch 짧은 실행·GPU0 입력 동일성 감사를 통과한 뒤 GPU1에서 MergeSFL을 fresh200R로 시작했다. 관리 PID512/첫 본학습 child559다. MergeSFL200R → HSFL200R, 총400R이며 이 문장은 시작 기록이다. 완료 판정은 [recovery_01/status.json](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/status.json), [관리 child](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/current_process.json)을 따른다.

## 전송량 — 각 방법의10개Client·200R 합계

단위는GB=10^9bytes다. 실제 학습의 tensor 크기로 산정한 **논리 payload**이며 TCP/IP 헤더·제어 메시지·실제NIC 트래픽은 계측하지 않았다. SD는FP32 [B,128,16,16], label은int64/8bytes다.

| 항목 | MergeSFL | HSFL |
|---|---:|---:|
| SD feature + label 업로드 | 786.480GB | 786.480GB |
| cut gradient 다운로드 | 786.432GB | 786.432GB |
| Client bottom 모델 업로드 | 5.418656GB | 5.418656GB |
| Client bottom 모델 broadcast | 5.418656GB | 5.418656GB |
| **전체 양방향 합계** | **1583.749312GB (1.583749TB)** | **1583.749312GB (1.583749TB)** |

SD 업로드 중feature는786.432GB, label은0.048GB다. 각 방법의 UL 합계791.898656GB, DL 합계791.850656GB다. 각 round10명 합계7.91874656GB, 각 Client의200R 합계158.3749312GB다.

이번에는 두 방법 모두 동일 cut·배치·방문 수에서100% SD를 전송하므로 round당 및200R 전체 전송량이 exact 동일하다. Merge의 feature 병합은 수신 후 서버에서 실행하므로 업로드량을 줄이지 않는다. HSFL의 private top 평균은 서버 내부 계산이며 wire 전송에 추가하지 않는다. 모델 교환은 두 방법 모두 Client bottom state(방향별 round당27093280bytes, Client당2709328bytes)만 포함한다. 별도 bootstrap broadcast는 기존 동결 시뮬레이터의 비용 정책대로 추가하지 않았다.

70% 정확도에 처음 도달할 때까지로 비교하면 Merge R100의791.874656GB, HSFL R73의578.06849888GB로 HSFL이27% 적었다. 이는 더 적은 round에서 목표에 도달한 결과이며 round당 SD 압축·선택 효과는 아니다.

[정확한 bytes JSON](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/result_review_20261121/communication_review.json) · [전송량 CSV](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/result_review_20261121/communication_summary.csv)

## 공통 환경

GPU0에서 실제 진행 중인 20261120_max_sd_r100의 입력·모델·데이터 코드를 별도 사본으로 보존했다. GPU0 source/input과 실행은 수정하거나 중단하지 않았다.

| 항목 | 두 방법 공통 |
|---|---|
| 실제 GPU | GPU1 Quadro RTX5000, UUID GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50, 단일 프로세스·한 방법씩 순차 |
| 모델 | GPU0의 CIFAR ResNet18/cut2, 경계 [B,128,16,16] |
| 데이터 | CIFAR10, 동일 seed42 balanced Dirichlet α=.1 partition, 10명×3000장, 서로 겹치지 않는30000장, 공식 Test10000장 |
| 배치·방문 | B128·마지막56 포함, local epoch1/24steps, 방법별30000visits/R·200R·600만visits |
| 초기화·증강 | GPU0와 같은 초기 모델 state 및 shuffle/augmentation seed; 동일 RandomCrop/HorizontalFlip/Normalize |
| 가상 Client | 10명 모두1.5TFLOPS |
| 가상 Server | 총20TFLOPS; 방법별 실제 구조에 따라 shared top 또는 private top에 배분 |
| 링크 | ID0–2 UL/DL9–11, ID3–6 45–55, ID7–9 90–110Mbps |
| 변동 | Client·방향·round별 독립 추출, round 내 고정; 원GPU0의1–100R 값을 exact 보존하고 같은 seed42/hash 생성기로101–200R 확장 |
| 시간 | 온라인 FLOPs/FLOPS + 실제 tensor bytes/Mbps, RTT0; sleep/8192/물리GPU wall 정규화 없음 |

[정책](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/inputs/policy.json) · [200R 시스템·trace](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/inputs/system.json) · [GPU0 입력 사본](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/inputs/gpu0_config.json)

GPU0의 현재 C/D/max·Mix80·Aux 알고리즘은 이 두 baseline에 추가하지 않는다. 두 baseline은 전체 SD를 보내며, 각 방법의 공개 고정/random 제어와 원래 학습·집계를 유지한다.

## 공개 코드 유지와 환경 변경

원본 commit은 MergeSFL89802ed4928ec8cf7aeb09164da40a069011c4a2, HSFL35b431cee13e502959762a561d82fd0a3defda91이다. 고정한 소스58파일과 GPU0 환경 소스152파일을 새 source/upstream 및 source/environment에 보존했다.

학습 수식을 재작성하지 않고 원본 함수 AST를 그대로 컴파일해 호출한다. 사용 함수는 MergeSFL control/merge_and_dispatch/aggregate_model_dict, HSFL server_train/aggregate 및 원본 accuracy다. MPI·CLI 초기화만 분리하고 virtual callback을 단일 GPU 프로세스에서 실행한다. 실제 모델·입력·gradient·optimizer는 모두 CUDA다.

| 방법 | 유지한 공개 동작 |
|---|---|
| MergeSFL | 선택 순서 native random·전원 참여·고정 공통B128, 한 local step의10개 feature 병합과 server mean CE, Client gradient N/b 배율10, bottom 균등 평균과 integer-buffer dtype cast, SGD LR.1/decay.993/floor.005·momentum0/wd0, Client/Server optimizer 매 round 재생성 |
| HSFL | Client마다 독립 private server, native mean CE와 Client gradient, sample-weight 전체 모델 집계·float32 accumulator로 integer BN buffer까지 평균 후 cast, NesterovSGD LR.01/momentum.9/wd.0001, cosine T_max200/end_lr.0001, optimizer/momentum/scheduler가 broadcast를 지나 지속 |

이번 사용자 환경 지시에 따라 이전 native AlexNet/MaxPool ResNet18·20명·B32/64·42steps·native augmentation/drop_last·seed1과 달라진다. 두 방법 모두 **GPU0의 ResNet18·10명×3000·B128/56·24steps·증강·seed42**로 맞췄다. 이전 논문 조건 실행을 이어 학습하거나 같은 조건의 반복 실행으로 해석하지 않는다.

공개 코드에 없는 Merge GA/KL 배치 조절·HSFL cut/batch/resource solver는 추가하지 않았다. 이전 논문 기반 재구현 제어기도 사용하지 않는다.

## 시뮬레이션·집계 시간

MergeSFL은 실제 다음 step의 Client forward를 수행하고 논리 도착 시각들을 계산한 뒤 모든 feature가 준비되는 barrier에서 실제 merged top을 업데이트한다. 앞서 도착한 완전한 feature의 대기만 queue로 기록한다. 서버 서비스는 실제 merged group당 한 번이며10개 packet이 같은 shared_service_group을 가진다.

HSFL은 public private server 구조를 보존한다. 공개 자원 할당 solver가 없어 총20TFLOPS를10개 private top에 **각2TFLOPS 고정 균등 배분**한다. Client별 stop/wait와 upload/server/download/backward 의존성을 온라인으로 계산한다. Private top 간 공유 가중치가 없어 실제 CUDA callback의 Client 교차 실행 순서는 학습 결과에 영향을 주지 않는다. 이는 GPU0의 공통 FCFS를 그대로 베껴 private server를 shared top으로 바꾼 구현이 아니다. HSFL queue는 공유 FCFS 큐가 아니며 wire 실측도 아니다.

동일한 common model FLOPs와 backward multiplier2를 사용한다. 실제 optimizer가 달라 Merge plainSGD는 parameter당2FLOPs, HSFL weight-decay/NesterovSGD는 steady-state 근사8FLOPs를 명시 적용하며 GPU0 Adam의14FLOPs나 Aux 비용을 이 방법들에 임의로 부과하지 않는다. 첫 momentum 생성의 차이는 이8FLOPs 근사에 포함하며 별도 실측값이라고 주장하지 않는다.

모델 wire 전송은 Client bottom state upload+broadcast를 각 round 한 번 병렬 독립링크로 계산한다. Server top은 서버 내부에 있으므로 wire에 중복 전송하지 않는다. 집계 계산은 Merge bottom, HSFL full state의 weighted add/div 비용을 같은20TFLOPS 서버에 부과한다. 주 시간은 **가상 학습+집계/모델 교환**이며 Test·보고·checkpoint를 제외한다. 실제 training/aggregation/Test wall은 별도 필드로 보존한다. GPU0 A5000과 GPU1 Quadro의 물리 wall을 알고리즘 속도 차이로 해석하지 않는다.

## 검증·관리기 수정·원본 보존

새 bounded CUDA 수치 검증: Merge returned cut gradient와 독립 local mean-CE 기준의 최대오차1.49e-8, shared top parameter 차이0, HSFL split/unsplit Nesterov의3step parameter/momentum 차이0, native integer-counter average3(입력2/4) 확인이다. 실제 B128×10 merged peak allocation은 약6.96GB였다. 기존 legacy GPU regression suite는 실행하지 않았다.

두 방법 각각2R×2batch, 총4R/10240visits·공식 Test10000장·각 네 PNG/PDF를 확인했다. 두 smoke의 partition/초기 모델/샘플ID·labels·증강inputSHA가 exact였고 GPU0 R1 원시 입력과도 exact 대조했다. [수치검증](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/verification/numerical_checks.json), [smoke gate](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/smoke_gate.json).

이전 HSFL129R 오종료를 일으킨 transient status 의존성을 제거했다. 관리기는 **원자적으로 저장되는 rounds.json의 완료 행 수**를 누적 high-water mark로 읽는다. 다음 round 시작 시 status.completed_rounds가 없어지는 이전 패턴을 fixture로 재생해 durable 진행도2를 확인했다. 30분 동안 새 완료 행이 없을 때만 watchdog이 중단하고 자동 재시도하지 않는다.

처음 Merge smoke의 실제2R 학습·Test는 성공했지만 그래프 입력의 legacy horizon 필드 누락으로 관리가 실패했다. 당시 소스/로그/원시/상태는 root bundle에 보존했다. recovery_01은215source 중213파일 동일이며, run.py의 변경은 plot 함수만이고 나머지 모든 학습 함수 AST가 동일함을 검증했다. launch.py는 성공한 수치검증·Merge smoke 재사용과 누락 그래프 생성만 추가했다. 학습/데이터/gradient/optimizer 수식은 바꾸지 않았고 같은 Merge smoke를 GPU 재학습하지 않았다. [수정 diff](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/report_only_diff.json), [재사용 검증](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/reuse_preparation.json), [원 실패 상태](../../../src/results/20261121_native_baselines_alpha01_gpu1/failed_initial_status.json).

새 묶음은 /mnt/data/sunmin/HSFL_results/20261121_native_baselines_alpha01_gpu1에 저장하고 src/results의 logical symlink를 유지한다. 동결source215/input8·보호226파일을 시작/완료 때 확인한다. 현재 GPU0 source/input·이전 native baseline source/input/원시 결과를 변경하지 않는다. 다른 task가 정리 중인 과거 결과·registry를 새 실행의 보존 대상으로 붙잡지 않는다.

활성 source/input 수정·중복 실행·자동 LR/배치 튜닝·추가 seed·checkpoint 재개·오류 후 자동 재시도·예정400R 뒤 추가 학습은 없다. 기존 source/run 출력에 새 학습을 덮어쓰지 않는다.

## 출력과 네 그래프

본학습은 recovery_01/main/MergeSFL, recovery_01/main/HSFL이다. 각 rounds.json·rounds/NNN/jobs.json/system.json·status·summary·completion_audit 및 standard_plots를 저장한다. 마지막에는 동일200R의 실제 샘플ID/증강 입력을 모두 대조하고 completion_review.json과 두 baseline의 round/time 합본 PNG/PDF를 생성한다.

본학습 그래프는 해당 실행 종료 또는 원시가 있는 부분 실패 시 생성된다. 아래는 검증용 smoke이며 장기 성능이 아니다. 시간 그림은 가상 학습+집계 시계이며 timeline/queue는 위 방법별 정의를 따른다.

| Smoke | round/accuracy | time/accuracy | 대표 timeline | 최대 queue |
|---|---|---|---|---|
| MergeSFL | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/smoke/MergeSFL/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/smoke/MergeSFL/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/smoke/MergeSFL/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/smoke/MergeSFL/standard_plots/maximum_queue_snapshot.png) |
| HSFL | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/smoke/HSFL/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/smoke/HSFL/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/smoke/HSFL/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261121_native_baselines_alpha01_gpu1/recovery_01/smoke/HSFL/standard_plots/maximum_queue_snapshot.png) |
