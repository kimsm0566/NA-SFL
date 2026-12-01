# 공개 코드 우선 논문 조건 실행

2026-11-20 작성. 사용자 후속 지시 **“논문이랑 코드랑 다르면 코드를 믿고”** 및 실제 논문 결과 확인 요청을 따른다. 앞서 만든 논문 기반 재구현 제어기를 사용하지 않고, 고정한 저자 공개 코드의 실제 학습 클래스를 실행한다.

## 2026-11-20 23:00 KST 재실행 결과 — 129/300R 부분 종료

**HSFL Dirichlet α=.5는 목표81%에 도달했지만 300R를 완료하지 못했다.** R124에서81.25%로 최초 도달했고 R129에서81.99%를 기록했다. R130을 시작한 뒤 22:47:10 KST에 관리자 watchdog이 종료 신호를 보냈다. 현재 이 시도의 관리/학습 PID는 모두 존재하지 않는다. 루트 status.json과 retry/result.json의 failed가 권위이며, 자식 원시 status.json의 running/R130은 종료 신호 때문에 마지막 기록으로 남은 값이다.

| 방법 | 분포 | 완료/계획 | 상태 | 최종 또는 마지막 완료 R 정확도 | 관측 최고 | 마지막 완료10R 평균 |
|---|---|---:|---|---:|---:|---:|
| MergeSFL | IID | 250/250 | 완료 | 83.73% | 84.07% | 83.865% |
| MergeSFL | Dirichlet α=.5 | 250/250 | 완료 | 79.27% | 79.49% | 79.048% |
| HSFL | IID | 300/300 | 완료 | 87.55% | 87.61% | 87.571% |
| HSFL | Dirichlet α=.5 | 129/300 | 관리자 오판으로 중단 | **81.99% (R129)** | 81.99% | 81.025% |

목표81% 최초 도달까지 실제 학습+집계4096.69초(68.28분), 완료129R의 실제 학습+집계4262.92초(71.05분)다. 평가·보고·checkpoint는 제외한다. 완료된 visits6,414,912·server steps200,466이다. 원시 native logger는0부터 round를 쓰지만 rounds.json과 이 보고의 round는1부터다. **300R 최종 정확도는 미측정**이며 부분 결과로 종단 수렴이나 전체 실험 완료를 주장하지 않는다. 공개 코드·단일 seed·다른 하드웨어 조건이라 논문의 공동 최적화기 및 시스템 speedup 재현 판정과도 구분한다.

### 중단 원인과 검증

관리기는5초마다 자식 status의 completed_rounds/rounds만 읽는다. 관찰기는 R 완료 시 completed_rounds를 기록한 뒤 다음 R 시작 때 해당 필드가 없는 round-only 상태로 바꾼다. 관리기가 짧은 완료 상태를 놓치면 진행도를0으로 읽어 실제 학습이 계속돼도30분 무진행으로 판단한다. 이번에는 종료 **0.87초 전** R129의 rounds/events가 정상 기록됐고 마지막5R 학습시간은각33.03~33.48초였다. 따라서 실제 학습 정체가 아니라 실행 관리기의 진행 감지 오류다. 향후 관리기는 누적 보존되는 rounds.json의 길이를 단조 증가 진행도로 읽어야 한다. 이번 조회에서는 동결 소스 수정·재학습·평가·자동 재시도를 수행하지 않았다.

[부분 요약](../../../src/results/20261120_code_first_paper_runs/retry_hsfl_dirichlet_attempt02/result_review_20261120/partial_summary.json) · [watchdog 진단](../../../src/results/20261120_code_first_paper_runs/retry_hsfl_dirichlet_attempt02/result_review_20261120/watchdog_diagnosis.json) · [원래 관리자 실패 기록](../../../src/results/20261120_code_first_paper_runs/retry_hsfl_dirichlet_attempt02/result.json) · [결과 검증](../../../src/results/20261120_code_first_paper_runs/retry_hsfl_dirichlet_attempt02/result_review_20261120/verification.json)

129개 원시 관찰을 process.log와 정확 대조하고200,466개 완료 이벤트의 samples/steps/시간을 재계산했다. 동결 source58·보호330·기존 완료 산출42파일과 이번 원시 rounds/events/status/log는 SHA 동일하다. 기존 데이터만으로 공통 render_standard_four를 호출해 PARTIAL/FAILED 표시의 네 PNG/PDF를 추가했다. 부분 R130의 미완료 학습은 정확도/표본/시간 합계에 포함하지 않는다.

| 부분 실행 | round/accuracy | time/accuracy | 대표 timeline | 최대 queue |
|---|---|---|---|---|
| HSFL Dirichlet α=.5 · 129/300R | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_hsfl_dirichlet_attempt02/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_hsfl_dirichlet_attempt02/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_hsfl_dirichlet_attempt02/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_hsfl_dirichlet_attempt02/standard_plots/maximum_queue_snapshot.png) |

HSFL timeline/queue는 프로세스 내부 private server 호출의 계측이며 물리 네트워크·FCFS queue가 아니다. 아래 시작/이전 결과는 과거 기록이다.

## 2026-11-20 21:31 KST HSFL Dirichlet α=.5 재실행

사용자의 후속 지시 **“HSFL Dirichlet α=.5 이제 다시 해봐”**에 따라 미실행 조건 하나만 새 main_hsfl_dirichlet_attempt02로 시작했다. 관리 PID1926872/학습 PID1926877, GPU0 RTX A5000이다. 기존 CUDA 학습·관찰·관리 소스58파일과 smoke gate는 바이트 동일하며 GPU 사용률0%·실행 중 GPU 프로세스 없음·여유 메모리 조건을 그대로 통과했다. 시작 검사의 기준을 완화하지 않았다.

원래 CIFAR10/Dirichlet α=.5·seed1·20명·B32·cut2·native Nesterov SGD/cosine·300R를 새 초기값으로 실행한다. 같은 seed smoke와 partition 및 초기 모델 SHA가 일치한다. train50k/Test10k, native drop_last 이후 R당49728 visits이며 총 계획14918400 visits다. 종료 시 목표81% 최초 도달·최종/최고/last10·실제 학습+집계 시간과 네 그래프를 생성한다. 아직 전체 완료를 뜻하지 않는다.

이전 완료 세 조건은 재사용하고 학습하지 않는다. 첫 차단 기록과 main_attempt01.json은 유지하며, 당시 루트 상태/논문 대조 파일은 [original_reports](../../../src/results/20261120_code_first_paper_runs/retry_hsfl_dirichlet_attempt02/original_reports/)에 보존했다. [재실행 관리 기록](../../../src/results/20261120_code_first_paper_runs/retry_hsfl_dirichlet_attempt02/started.json), [시작 검증](../../../src/results/20261120_code_first_paper_runs/retry_hsfl_dirichlet_attempt02/startup_verification.json), [현재 실행 상태](../../../src/results/20261120_code_first_paper_runs/runs/main_hsfl_dirichlet_attempt02/status.json), [전체 현재 상태](../../../src/results/20261120_code_first_paper_runs/status.json)를 따른다.

동결된 기존 launch.one을 호출하는 별도 단일 조건 관리기만 추가했다. source/·inputs/와 기존 결과는 변경하지 않는다. checkpoint 재개·추가 seed·다른 조건 재학습·오류 후 자동 재시도·후속 실험은 없다. 완료 후 관리기가 기존 세 조건과 새 결과를 합쳐 status.json/paper_comparison.json을 갱신한다.

아래 결과 확인은 재실행 이전 세 조건 완료 시점의 기록이다.

## 2026-11-20 본학습 결과 확인

**계획 4조건 중 3조건 완료, HSFL Dirichlet α=.5는 시작 전 차단됐다.** 전체 관리 상태는 `failed`이며 완료된 세 조건의 결과와 감사는 각각 `completed`/`passed`다. 현재 이 묶음의 실행 프로세스는 없다. 총 완료량은 800R·28,416,000 sample visits다.

| 방법 | 분포 | 완료 round | 최종 Test 정확도 | 최고 Test 정확도 | last10 평균 | 실제 학습+집계 시간 |
|---|---|---:|---:|---:|---:|---:|
| MergeSFL | IID | 250 | 83.73% | 84.07% | 83.865% | 1133.07초 |
| MergeSFL | Dirichlet α=.5 | 250 | 79.27% | 79.49% | 79.048% | 1152.29초 |
| HSFL | IID | 300 | 87.55% | 87.61% | 87.571% | 10938.82초 |
| HSFL | Dirichlet α=.5 | 0/300 | 미측정 | 미측정 | 미측정 | 미측정 |

HSFL IID는 논문 Table II의 **목표 정확도84%를 R137에서 처음 달성**했다. 그때 실제 누적 학습+집계 시간은 5709.36초(95.16분)다. 최종87.55%로 목표보다3.55%p 높지만, 논문84%는 최종 수치가 아니라 TTA 기준 목표다. HSFL α=.5의 목표81%는 학습이 시작되지 않아 평가할 수 없다.

MergeSFL IID는 운영 참고값80%를 R148/670.34초에 달성했고 최종83.73%로 Fig6(c)의 대략80% 초반 수준과 정성적으로 부합한다. α=.5는 최종79.27%·최고79.49%다. Fig7(c)의 대표 농도가 명확하지 않으므로 해당 곡선의 정확 재현 여부는 판정하지 않는다.

**HSFL α=.5 미실행 원인:** IID 완료 후 다음 조건을 시작하는 admission에서 GPU0 사용률1%, 전체24564MiB/여유24166MiB가 기록됐다. 관리자는 사용률이 정확히0이어야 통과하도록 작성되어 이 조건을 차단했다. 해당 조건은 자식 학습 프로세스·round 로그가 생성되지 않았고 학습 오류나 수렴 실패로 해석할 수 없다. 원인은 [HSFL 파이프라인 기록](../../../src/results/20261120_code_first_paper_runs/main_hsfl_attempt01.json)에 보존돼 있다. 오류 후 자동 재개 금지 정책에 따라 재실행하지 않았다.

완료된 세 조건은 source snapshot58파일, CUDA rank11/1, 전체 round 수, 보호 파일 보존 감사가 모두 통과했다. 단일 seed 결과이며 공개 고정/random 제어기를 사용했다. MergeSFL의 GA/KL 조절과 HSFL의 논문 공동 최적화기는 공개 코드에 없으므로 이번 정확도 결과가 그 제어기나 논문의 시스템 speedup까지 재현한 것은 아니다. 서로 다른 모델·Client 수·GPU에서 얻은 실제 시간이므로 알고리즘 간 속도 순위나 논문 절대초 재현으로 해석하지 않는다.

### 완료 본학습의 네 그래프

각 링크는 실제 본학습의 PNG이며 같은 폴더에 PDF와 hash manifest가 있다. HSFL α=.5는 원시 학습 계측이 없어 그래프가 없다.

| 본학습 | round/accuracy | time/accuracy | 대표 timeline | 최대 queue |
|---|---|---|---|---|
| MergeSFL IID | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_merge_iid_attempt01/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_merge_iid_attempt01/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_merge_iid_attempt01/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_merge_iid_attempt01/standard_plots/maximum_queue_snapshot.png) |
| MergeSFL Dirichlet α=.5 | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_merge_dirichlet_attempt01/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_merge_dirichlet_attempt01/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_merge_dirichlet_attempt01/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_merge_dirichlet_attempt01/standard_plots/maximum_queue_snapshot.png) |
| HSFL IID | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_hsfl_iid_attempt01/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_hsfl_iid_attempt01/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_hsfl_iid_attempt01/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/main_hsfl_iid_attempt01/standard_plots/maximum_queue_snapshot.png) |

[전체 상태](../../../src/results/20261120_code_first_paper_runs/status.json) · [논문 대조 요약](../../../src/results/20261120_code_first_paper_runs/paper_comparison.json)

아래 본학습 시작 확인은 과거 기록이다.

**2026-11-20 15:57 KST 본학습 시작 확인:** 관리 PID `1833225`, HSFL 자식 `1833236`/GPU0, MergeSFL MPI 관리자 `1833232`/GPU1이다. 네 조건의 짧은 실행을 통과한 뒤 새 초기값으로 시작했다. 이 문장은 시작 기록이며 완료 판정은 [현재 status.json](../../../src/results/20261120_code_first_paper_runs/status.json)과 각 실행의 `status.json`을 따른다. 최종 논문 대조는 네 조건 종료 후 생성되는 `paper_comparison.json`이다.

## 실행 범위

두 논문에 공통인 **CIFAR10 train50k/Test10k**, IID 및 class-wise Dirichlet alpha=.5를 먼저 실행한다. seed는 HSFL 공개 기본값 1, MergeSFL은 미명시 seed를 재현 가능하게 `1+MPI rank`로 고정했다. 추가 seed나 다른 데이터셋 실행은 예약하지 않았다.

| 방법 | 실제 공개 모델·학습 | Client/배치 | 본학습 |
|---|---|---|---|
| MergeSFL | 공개 `AlexNet_DF1/DF2`, 공통 top feature 병합, 무작위 선택·고정 배치, SGD .1/decay .993/floor .005, momentum 없음/wd0, Client·Server optimizer round마다 재생성, bottom state 균등 평균 | 10명·B64·고정42steps/R, 총 MPI11 ranks가 GPU1 한 장 공유 | IID250R → alpha=.5 250R |
| HSFL | 공개 MaxPool/zero-residual-init ResNet18, Client별 독립 server model, 고정 `train_layer=2`, local epoch1, Nesterov .9/wd .0001/LR .01→.0001 cosine, optimizer·scheduler 지속, native float32 sample-weight 전체 state 집계 | 20명·B32·native `drop_last=True`, GPU0 한 장에서 Client 순차 실행 | IID300R → alpha=.5 300R |

총 계획은 **4조건·1100R**다. 각 GPU의 두 조건은 순차 실행하고, 두 방법은 서로 다른 GPU에서 독립 실행한다. 정확도 결과를 서로 다른 모델/Client 규모의 공정한 알고리즘 비교로 합치지 않는다. 조건별 sample visits·server steps를 함께 기록한다. 예를 들어 MergeSFL은 본학습 R당 `10×64×42=26880` visits이고, HSFL IID는 `20×floor(2500/32)×32=49920` visits다.

공개 코드와 논문이 다른 부분은 그대로 기록한다.

- MergeSFL 논문의 80 Jetson/로컬 tau30 및 11×11·7×7 kernel 설명과 공개 예제 10 Client/하드코딩42steps/공개 3×3 모델이 다르다. 이번 첫 실행은 **공개 코드·기본 예제 구성**을 따른다. 논문 고유 GA/KL 배치 조절은 공개 `control()`에 없어 추가하지 않았다.
- HSFL 논문의 개인별 cut·batch·서버 자원 공동 최적화기와 전체 로컬 Client 선택이 공개 학습기에 없다. 이번에는 공개 고정 cut2/B32를 유지한다. 이전 재구현의 max integer-BN-counter 집계를 쓰지 않고, 공개 코드처럼 floating zero accumulator로 integer buffer까지 평균한 뒤 모델 dtype으로 load한다.
- HSFL의 AutoAugment·RandomErasing·native partition·drop_last도 그대로 유지한다. 우리 Phase D의 모델/분할/증강/Adam 조건으로 바꾸지 않았다.

## 원본·최소 호환 수정

원본 commit은 MergeSFL `89802ed4928ec8cf7aeb09164da40a069011c4a2`, HSFL `35b431cee13e502959762a561d82fd0a3defda91`이다. 기존 [고정 공개 코드](../../../src/results/20261120_mergesfl_hsfl_baselines/upstream_manifest.json) 52 text files와 이전 구현·결과를 보존했다. 이번 새 사본만 [source](../../../src/results/20261120_code_first_paper_runs/source/)에 있다.

[compatibility_patch.json](../../../src/results/20261120_code_first_paper_runs/compatibility_patch.json)에 native 7파일의 변경 전후 SHA 및 diff가 있다. 모델 정의, loss/gradient 식, 학습률·optimizer 수명·batch/집계 정책은 바꾸지 않았다. 호환 변경은 다음과 같다.

1. 하드코딩된 CUDA7/rank별 장치를 명시적 UUID의 `cuda:0`으로 연결하고 CPU fallback을 거절한다. MPI11 ranks는 모두 같은 GPU1을 사용한다.
2. MergeSFL의 현재 NumPy에 없는 `np.float`를 동등한 Python `float`로 바꾸고, 서버 partition이 무시하던 `--data_path`를 전달한다.
3. HSFL CLI `resnet18sl` 이름을 원래 모델 생성 분기에 연결한다. 집계의 `.to(args.device)` list 오류는 실제 `.to(self.device)`로 고친다. 호출하지 않는 `torchstat` import를 제거한다.
4. Merge asyncio task 예외를 상위 실행으로 전달해 실패 시 MPI 전체가 종료되게 한다. 모델 계산을 바꾸지 않는 관찰기로 round 시간·실제 feature bytes·수신 완료·서비스 구간을 기록한다.
5. `NATIVE_SMOKE=1`에서만 native 로컬 반복을 2batch로 제한한다. 본학습에서는 원래42steps 또는 전체 native local epoch를 실행한다.

현재 Python3.10/PyTorch2.4/CUDA12.1을 사용한다. HSFL 논문의 Python3.8/PyTorch1.11 런타임과 동일하지 않다. [environment.json](../../../src/results/20261120_code_first_paper_runs/environment.json)에 버전 및 이번에 같은 keepalive 컨테이너에 추가한 TensorBoard/torchaudio/PDF renderer를 기록했다. 이미지 rebuild·컨테이너 재생성·Torch 버전 변경은 하지 않았다.

## 무엇을 논문과 대조하는가

HSFL 전문 Table II의 CIFAR10 목표 정확도는 **IID84%, alpha=.5에서81%**다. 해당 목표 최초 도달 round, 실제 누적 학습+집계 시간, best/final/last10을 기록한다. 논문 시간은 각각 21969.30/20754.61초지만, 이번 실행은 원문 시스템·자원 할당 solver와 다르므로 절대초 및 speedup 재현 판정에 사용하지 않는다.

MergeSFL Fig6(c)는 IID에서 대략 80% 초반 정확도에 수렴하는 그림이다. 정확한 최종 수치/원시 곡선 데이터가 제공되지 않아 운영 참고값80% 도달과 실제 best/final을 기록하고 그림과 정성적으로 대조한다. Fig7(c)의 대표 Non-IID 농도는 명확하게 특정하지 못했으므로 alpha=.5 실행을 해당 곡선의 정확 재현이라고 표시하지 않는다. alpha=.5는 논문 Fig10의 p2에 해당하는 명시된 시나리오다.

참고한 원문 그림은 [HSFL TableII/Fig4](../../../src/results/20261120_code_first_paper_runs/paper_figures/HSFL_page9.png), [MergeSFL Fig6/7](../../../src/results/20261120_code_first_paper_runs/paper_figures/MergeSFL_page9.png)이다. 한 seed 결과이며 정확한 논문 최종값·분산·다장치 TTA의 동일성을 입증하는 실험은 아니다. 공개 코드로 해당 수준의 정확도와 수렴이 나오는지를 우선 확인한다.

## 검증·보존·저장 위치

[smoke_gate.json](../../../src/results/20261120_code_first_paper_runs/smoke_gate.json)이 네 조건 통과를 기록한다. 각2R×2batches/steps, 전체 공식 Test10k를 사용했으며 **8R/10240 visits**다. 4조건의 CUDA rank11/1, actual samples, 수신/서비스 순서, native 의존 소스 snapshot SHA, PNG/PDF 네 그림을 확인했다. 보호 파일330개의 SHA가 유지됐다. 기존 GPU 회귀 suite는 실행하지 않았다.

Merge 첫 시도는 학습 전 관찰기의 NumPy int64 JSON 저장 오류로 중단했다. 원본 [실패 기록](../../../src/results/20261120_code_first_paper_runs/runs/smoke_merge_iid_attempt01/status.json)을 보존했고 관찰기의 ID 목록만 Python int로 변환해 attempt02에서 확인했다. HSFL의 성공한 두 smoke는 실제 소비한 의존 파일이 모두 바이트 동일함을 확인해 재사용했으며 GPU 재실행하지 않았다.

시스템 디스크의 사용자 가용 공간이 0으로 확인돼 **이번 새 실행 묶음만** 기존 데이터 디스크 `/mnt/data/sunmin/HSFL_results/20261120_code_first_paper_runs/`에 저장하고 원래 `src/results/20261120_code_first_paper_runs/` 경로를 심볼릭 링크로 유지했다. 기존 결과/모델은 이동·삭제하지 않았다. 이번에 추가 설치한 PDF renderer의 raw library도 바이트 동일 검증 후 데이터 디스크로 연결해 시스템 디스크 공간을 확보했다. 학습 라이브러리 파일은 변경하지 않았다. [저장 기록](../../../src/results/20261120_code_first_paper_runs/storage.json), [PDF library 기록](../../../src/results/20261120_code_first_paper_runs/pdf_library_storage.json).

실행 중 source/input 수정·동일 조건 중복 실행을 금지한다. 재시도·LR/배치 탐색·추가 seed·후속 실험 자동 실행은 없다. 한 방법에서 오류가 나면 그 방법의 다음 조건을 차단하고, 독립된 다른 방법은 계속할 수 있다. Native HSFL checkpoint는 이 새 결과 폴더 안에 원래 코드의 latest/best로 저장하며 기존 registry를 덮어쓰지 않는다. 자동 재개는 하지 않는다.

## 산출과 네 그래프

각 실행은 `rounds.json`, `events.jsonl`, `partition.json`, `devices/`, `process.log`, `source_snapshot/`, `command.json`, `summary.json`, `completion_audit.json`을 보존한다. 주 시간은 **실제 shared-GPU 학습+집계/모델 broadcast**다. 평가·보고·checkpoint 시간을 제외하고 virtual time은 null이다. 다른 GPU에서 실행한 두 방법의 wall을 같은 하드웨어의 성능 비교로 해석하지 않는다.

Merge timeline은 서버가 MPI recv/deserialize를 완료해 feature 전체를 사용할 수 있게 된 시점부터 merged service 시작까지의 **application-level packet 대기**다. NIC 수신 시각이나 내부 MPI FIFO를 측정한 것은 아니다. HSFL은 프로세스 내부에서 활성값을 넘기는 private server 호출이므로 네트워크 수신/FCFS queue가 없다. physical GPU kernel 이용률과 이 서비스 구간을 구분한다.

공통 `render_standard_four`로 네 그래프를 PNG/PDF 및 hash manifest와 함께 생성한다. 완료된 본학습 세 조건의 그래프는 위 결과 절에 있다. 아래는 완료된 smoke의 네 종류이며 장기 성능 결과가 아니다.

| Smoke | round/accuracy | time/accuracy | 대표 timeline | 최대 queue |
|---|---|---|---|---|
| Merge IID | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_merge_iid_attempt02/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_merge_iid_attempt02/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_merge_iid_attempt02/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_merge_iid_attempt02/standard_plots/maximum_queue_snapshot.png) |
| Merge Dir.5 | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_merge_dirichlet_attempt02/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_merge_dirichlet_attempt02/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_merge_dirichlet_attempt02/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_merge_dirichlet_attempt02/standard_plots/maximum_queue_snapshot.png) |
| HSFL IID | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_hsfl_iid_attempt01/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_hsfl_iid_attempt01/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_hsfl_iid_attempt01/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_hsfl_iid_attempt01/standard_plots/maximum_queue_snapshot.png) |
| HSFL Dir.5 | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_hsfl_dirichlet_attempt01/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_hsfl_dirichlet_attempt01/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_hsfl_dirichlet_attempt01/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261120_code_first_paper_runs/runs/smoke_hsfl_dirichlet_attempt01/standard_plots/maximum_queue_snapshot.png) |

본학습 경로는 각각 `runs/main_merge_iid_attempt01`, `runs/main_merge_dirichlet_attempt01`, `runs/main_hsfl_iid_attempt01`, `runs/main_hsfl_dirichlet_attempt01`이다. 조건 종료 시 동일한 `standard_plots/`와 exact summary를 자동 생성하고 전체 종료 후 `paper_comparison.json`으로 모은다. 진행 조회는 읽기 전용으로 수행한다.
