# NA-SFL Phase2 — Selective SD 학습 검증 완료

작성·완료일: **2026-11-15 (Asia/Seoul)**. 관리자 완료: **21:26:27KST**.

**네 조건 모두 fresh20R를 완료했다. Local CE 선택이 Random보다 좋다는 가정은 이번 실험에서 지지되지 않았다.** 같은20% 예산에서는 Entropy가 가장 좋았다. Phase1의 높은 난이도 예측 Recall이 실제 선택 학습의 정확도 개선을 보장하지 않는다는 결과다.

[사용자 명세](../../../src/results/20261115_phase2_selective_sd/inputs/user_spec.md) · [권위 완료 상태](../../../src/results/20261115_phase2_selective_sd/recovery_01/status.json) · [통합 비교 CSV](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/experiment_comparison.csv) · [독립 사후 감사](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/verification.json) · [구현](../../../src/phase2_selective).

## 정확도 비교와 최종 질문

단위는 공식 CIFAR10 Test accuracy(%)다. 평가는 선택 정책 없이 전체 Client+Server 경로를 사용한다.

| 조건 | Final | Best(라운드) | 마지막5R 평균 | 마지막10R 평균 |
|---|---:|---:|---:|---:|
| A Full SD | **48.02** | **54.68(R19)** | **49.882** | **46.652** |
| B Random20% | 36.90 | 41.54(R17) | 38.088 | 35.920 |
| C Entropy20% | **44.30** | **44.30(R20)** | **43.180** | **40.427** |
| D Local CE20% | 23.07 | 26.31(R15) | 21.836 | 21.090 |

![네 정책의 공식 Test accuracy](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/accuracy_vs_round.png)

**Q1. Local CE 선택이 Random보다 학습 정확도를 높이는가?** 이번20R/seed42에서는 **아니다**. D는 B보다 Final **13.83%p**, 마지막10R 평균 **14.83%p** 낮았다. H1은 지지되지 않는다. 같은20% 예산에서 단순히 어려운 표본만 선택하면 성능이 좋아진다는 전제는 유지할 수 없다.

**Q2. Entropy보다 Local CE가 유리한가?** **아니다**. D는 C보다 Final **21.23%p**, 마지막10R 평균 **19.337%p** 낮아 H2도 지지되지 않는다. 반대로 C는 B보다 Final **7.40%p**, 마지막10R 평균 **4.507%p** 높았다. 이번 범위에서는 C가 가장 좋은 Partial 기준선이다.

**Q3. Full 대비 정확도 손실은?** Final 기준 B/C/D는 각각 **11.12/3.72/24.95%p** 낮았다. 마지막10R 기준으로는 **10.732/6.225/25.562%p** 손실이다. C가 Full에 가장 가까웠지만 손실이 없는 결과는 아니다. 사전에 비열등성 허용폭을 정하지 않았으므로, 20%로 Full 성능을 보존했다고 단정하지 않는다. 20R의 유한 학습 예산 결과이며 완전 수렴을 확인한 실험도 아니다.

**Q4. 독립 Aux만으로 충분한가, Backbone Local Loss가 필요한가?** **현재 D 정책과 독립 Aux 전체배치 학습만으로는 Full 성능 유지에 실패했다.** 다만 Backbone Local Loss 유무를 비교하지 않았으므로, Local Loss가 필요하거나 이를 추가하면 해결된다고 결론내릴 수 없다. 같은 독립 Aux 구조의 C가 더 좋은 점도 함께 봐야 한다. 이번에는 Local Loss를 Backbone에 적용하지 않았으며 후속 실험을 자동 시작하지 않았다.

Phase1의 Spearman/Recall은 Full SD 학습 궤적에서 측정한 값이다. 선택 정책으로 표현·모델이 달라진 Phase2에서 그 값이 유지된다는 뜻은 아니다. 이번에는 미전송 SD의 Server CE를 계산하지 않았고, Partial Hard Recall이나 진단용 Server oracle도 만들지 않았다.

## 학습 구간과 Auxiliary 성능

| Test accuracy 평균 | A Full | B Random | C Entropy | D Local CE |
|---|---:|---:|---:|---:|
| 초기 R2~5 | 31.015 | 24.265 | 21.288 | 18.120 |
| 중기 R6~10 | 34.628 | 31.492 | 29.370 | 18.730 |
| 후기 R11~20 | 46.652 | 35.920 | 40.427 | 21.090 |

C는 초기에는 B보다 낮았지만 후기에는 높았다. D는 세 구간 모두 낮았다. 원본 데이터·초기 파라미터는 같지만 실제 FCFS 순서가 달라, 이 차이를 단일seed에서 통계적 유의성이나 완전히 분리된 인과효과로 해석하지 않는다.

전체 방문의 **online Aux accuracy**는 A/B/C/D **76.59/72.24/73.59/67.17%**, 마지막5R 평균은 **81.20/75.76/77.99/70.62%**다. 별도 Full SD 실행이었던 Phase1 Residual B의 전체 online accuracy는77.12%였다. Phase1과는 독립 FCFS 궤적이므로 Phase2의 비교 기준은 새 A다. 이 값들은 로컬 학습 중 pre-step 예측이며 위 공식 Global Test와 구분한다.

출처: [시기별 정확도](../../../src/results/20261115_phase2_selective_sd/recovery_01/post_analysis/test_accuracy_by_stage.csv), [Client별 Aux 지표](../../../src/results/20261115_phase2_selective_sd/recovery_01/post_analysis/auxiliary_client_summary.csv), [사후 분석 JSON](../../../src/results/20261115_phase2_selective_sd/recovery_01/post_analysis/selection_summary.json).

## 전송량과 선택 편중

R1은 모두 전체 전송이다. R2~20의 Partial은 B128→26/B56→12, Client당610개/R·전체6100개/R다. 모든 조건에서 원래240 Server Jobs/R와240 Client steps/R를 유지했다.

| 20R 누적 | Full | Partial 각 조건 |
|---|---:|---:|
| 원본 Client 방문 | 600,000 | 600,000 |
| 실제 Server 학습 SD | 600,000 | 145,900 |
| SD upload payload | 78,643,200,000bytes | 19,123,404,800bytes |
| Gradient download payload | 78,643,200,000bytes | 19,123,404,800bytes |
| 별도 Client 모델 upload | 541,865,600bytes | 동일 |
| 별도 모델 broadcast | 541,865,600bytes | 동일 |

SD와 Gradient는 실제 tensor의 shape/dtype에 따른 `numel×element_size`다. R2 이후 전송 표본 비율은 **20.3333%**, 감소율은 **79.6667%**다. Warm-up 포함20R 누적 비율은 **24.3167%**, SD/Gradient payload 감소율은 **75.6833%**다. 위 모델 교환 payload도 합치면 총 감소율은 **75.1654%**다. Label/index/프로토콜 header는 이 표에 포함하지 않는다. 실제 NIC 전송량·가상 UL/DL 시간·TTA는 산출하지 않았다.

**D는 클래스가 완전히 사라지기보다 비중을 크게 바꿨다.** R2~20에서 클라이언트 내 데이터 비중으로 클래스를 나눈 선택률은 다음과 같다.

| 클래스 집단 | 원본 방문 | B Random | C Entropy | D Local CE |
|---|---:|---:|---:|---:|
| 로컬 비중5% 미만,29개 Client–Class 쌍 | 15,200 | 19.59% | 35.51% | **90.73%** |
| 로컬 비중5~20%,15쌍 | 108,509 | 20.48% | 31.86% | 43.03% |
| 로컬 비중20% 이상,18쌍 | 446,291 | 20.32% | 17.01% | **12.42%** |

각 Client–Round의 선택 클래스 분포와 원본 분포 사이 Total Variation(절대차 합의 절반,0이 동일)은 B/C/D 평균 **0.0221/0.1734/0.3811**이었다. 전역 Server 학습 비중도 D에서 클래스3이 원래9.93%→4.34%, 클래스5는9.82%→17.23%로 바뀌었다. 선택 편중은 명확하지만 이 분석만으로 정확도 저하의 원인을 확정할 수는 없다.

D에서는 관측된62개 Client–Class 쌍 모두 매 라운드 적어도 한 번 선택됐다. 배치 내 클래스 종류 coverage도 B/C/D **83.43/87.97/97.04%**로 D가 가장 높았다. 즉 **클래스 종류의 누락과 클래스별 학습 비중의 왜곡은 다르다.** R2~20 내내 누락된 쌍은 B/D에는 없고, C에는 Client1/label5 하나(원래 Client에1장,19회 방문)가 있었다. 모든 방법에서 전역10개 클래스는 유지됐다.

선택/미선택 Local CE 평균은 B **0.7115/0.7129**, C **1.0779/0.5779**, D **2.0867/0.4907**이었다. D가 실제로 높은 CE의 표본을 고르는 것은 확인됐으나, 이것이 더 좋은 최적화나 전체 Test 성능을 의미하지 않았다.

출처: [클래스 비중별 선택률](../../../src/results/20261115_phase2_selective_sd/recovery_01/post_analysis/class_retention_by_local_share.csv) · [Client–Class 누락·연속 미선택](../../../src/results/20261115_phase2_selective_sd/recovery_01/post_analysis/class_retention_after_warmup.csv) · [전역 클래스 분포](../../../src/results/20261115_phase2_selective_sd/recovery_01/post_analysis/global_class_distribution_after_warmup.csv).

## 조건·검증·재현성 범위

CIFAR10/기존 CIFAR3×3 stem ResNet18/cut2/SD `[B,128,16,16]`·10명×3000·capacity-balanced Dirichlet α=.1/seed42·기존 증강·B128/마지막56·local epoch1·20R다. 기존 Adam lr.001/wd.0005/β(.9,.999)/eps1e-8, Client FedAvg 후 Adam reset·Single Shared Server Adam 지속을 유지했다. Client별 Phase1 Residual B(296,714parameters)는 전체 detached SD로 학습하고 모델·Adam을 round간 유지하며 Aux FedAvg는 하지 않았다.

기존 FCFS 실행기의 `prepare_sd_upload`와 원래 Client completion을 재사용했다. 점수는 현재 Aux의 한 번뿐인 forward의 pre-step logits다. 선택 index를 원래 배치 순서로 정렬하고, 동점은 원래 배치 위치로 결정했다. Random은 별도 stateless NumPy Generator를 쓴다. Server는 선택된 m개에 대한 원래 mean CE로 job당1회 업데이트하고, 해당 gradient를 원래 전체 Client forward의 `index_select` graph에 배율 없이 적용했다. 미전송 위치에는 직접 cut-gradient가 없지만 전체 Client BN의 배치 결합은 유지된다.

- 제어13개 PASS. CUDA 대조8건에서 Phase1–A의B128/B56 모델·gradient·Observer·Adam 정확 일치, Partial3방식×B128/B56의26/12입력·label·미전송 cut-gradient0·무배율mean CE·Client/Server state 차이0 확인.
- Aux detach/BN forward1회·독립 optimizer·FedAvg 후 Aux 모델/Adam 보존과 기존 Client reset PASS. 각 Client의 Aux는20R 동안480번 업데이트했다.
- 네 조건 Smoke2R/총160Jobs/20,480원본방문/14,360 Server샘플·50 PNG/PDF 검증 후 본학습을 시작했다.
- 본학습 전체 **80R/19,200Jobs/2,400,000원본방문/1,037,700 Server샘플**. 조건 간 동일 partition·초기 backbone/Server/Aux·전체4800공통 원본배치/증강 input SHA 일치 PASS.
- **Aux logits를 저장했다.** 모든 조건240만 방문의 pre-step Aux logits로 prediction/CE/entropy/confidence를 독립 재계산해 최대 절대오차 **9.82×10⁻⁷** 확인. 선택 index/labels/실제 Server tensor shape·dtype/SD·gradient bytes/원래 job·step 수와 클래스 집계 PASS.
- 본학습 **50 PNG/PDF SHA** 검증, 새 source82·복구 입력8/원 입력5·Phase1 532파일·이전 canonical114/학습669/모델registry19·원시와 원 Phase2의677파일 보존 PASS. [완료·보존 검사](../../../src/results/20261115_phase2_selective_sd/recovery_01/completion_review.json) · [추가 원시272파일 SHA](../../../src/results/20261115_phase2_selective_sd/recovery_01/post_analysis/raw_results_sha256.json).

학습 전 공식 초기 Test는 네 조건 모두 정확히10.00%/loss2.4469208252였다. 그러나 R1부터 실제 FCFS 서비스 순서는 달랐고, R1 Test는 A/B/C/D **18.37/24.24/15.80/21.91%**로 벌어졌다. [서비스 순서 SHA·첫10작업](../../../src/results/20261115_phase2_selective_sd/recovery_01/post_analysis/selection_summary.json)에 이를 기록했다. 순서를 강제로 고정해 FCFS 알고리즘을 바꾸지는 않았다. 단일seed·반복 방문·별도 실행 순서·Server BN batch 차이의 한계가 있어 p-value나 통계적 유의성으로 표현하지 않는다.

Network/Compute simulation·SD 비율 최적화·Class-aware quota·Exploration·Prototype·GradEst·W2·Multi-update·Replay·KD·Aux loss의 Backbone 적용은 실행하지 않았다. 모델 checkpoint는 저장하지 않아 학습 상태 재개를 지원하지 않는다. 실제 누적 학습+FedAvg A/B/C/D는 **675.053/432.314/432.567/430.756초**로 기록했지만 공유 GPU의 선택·Aux·스케줄링이 포함된 참고값이며 TTA 평가가 아니다.

## CSV·원시 기록

[통합 experiment_comparison.csv](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/experiment_comparison.csv)와 각 조건의 파일은 다음과 같다.

| CSV | A Full | B Random | C Entropy | D Local CE |
|---|---|---|---|---|
| `training_accuracy.csv` | [A](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/full/training_accuracy.csv) | [B](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/random/training_accuracy.csv) | [C](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/entropy/training_accuracy.csv) | [D](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/local_ce/training_accuracy.csv) |
| `auxiliary_accuracy.csv` | [A](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/full/auxiliary_accuracy.csv) | [B](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/random/auxiliary_accuracy.csv) | [C](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/entropy/auxiliary_accuracy.csv) | [D](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/local_ce/auxiliary_accuracy.csv) |
| `sd_transmission_per_round.csv` | [A](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/full/sd_transmission_per_round.csv) | [B](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/random/sd_transmission_per_round.csv) | [C](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/entropy/sd_transmission_per_round.csv) | [D](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/local_ce/sd_transmission_per_round.csv) |
| `sd_transmission_per_client.csv` | [A](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/full/sd_transmission_per_client.csv) | [B](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/random/sd_transmission_per_client.csv) | [C](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/entropy/sd_transmission_per_client.csv) | [D](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/local_ce/sd_transmission_per_client.csv) |
| `sampling_metrics.csv` | [A](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/full/sampling_metrics.csv) | [B](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/random/sampling_metrics.csv) | [C](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/entropy/sampling_metrics.csv) | [D](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/local_ce/sampling_metrics.csv) |
| `selected_class_distribution.csv` | [A](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/full/selected_class_distribution.csv) | [B](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/random/selected_class_distribution.csv) | [C](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/entropy/selected_class_distribution.csv) | [D](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/local_ce/selected_class_distribution.csv) |

추가로 각 조건에 `sampling_batches.csv`, `sd_transmission_client_round.csv`, CPU NPZ `auxiliary_samples/roundNN.npz`, `rounds/NN/jobs.json`·`server_inputs.json`·`server_batches.json`을 보존한다. 사후 분석 코드와 SHA는 [post_analysis](../../../src/results/20261115_phase2_selective_sd/recovery_01/post_analysis)에 있다.

## 그래프

요청한8종과 저장소용 실제 시간 참고 그림1종을 합본 PNG/PDF로 제공한다. [비교 manifest](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/comparison.json).

| 합본 그림 | PNG | PDF |
|---|---|---|
| Final/Best/Last10 accuracy | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/accuracy_summary.png) | [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/accuracy_summary.pdf) |
| 실제 학습+FedAvg 시간 참고(TTA 미평가) | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/accuracy_vs_actual_time_reference.png) | [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/accuracy_vs_actual_time_reference.pdf) |
| Round–Global Test accuracy | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/accuracy_vs_round.png) | [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/accuracy_vs_round.pdf) |
| Round–Aux online accuracy | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/auxiliary_accuracy_vs_round.png) | [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/auxiliary_accuracy_vs_round.pdf) |
| R2~20 Client별 클래스 선택률 | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/class_selection_distribution.png) | [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/class_selection_distribution.pdf) |
| Client별 누적 전송 SD | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/client_sd_counts.png) | [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/client_sd_counts.pdf) |
| Round–SD upload bytes | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/sd_upload_bytes_vs_round.png) | [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/sd_upload_bytes_vs_round.pdf) |
| Round–선택 SD Local CE | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/selected_local_ce_vs_round.png) | [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/selected_local_ce_vs_round.pdf) |
| Round–Test loss | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/test_loss_vs_round.png) | [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/comparison/plots/test_loss_vs_round.pdf) |

각 조건의 기본4종도 모두 보존한다. 시간축은 실제 학습 호출(선택·Aux·스케줄링 포함)+FedAvg이며 평가·파일출력·주변 검사를 제외한다. 대표 라운드는 A/B/C/D **11/3/6/4**, 최대 대기 FIFO는 각8Jobs다. 네트워크 OFF의 도착은 Server-visible enqueue 시점이며, 큐는 전송 중·처리 중을 제외한다. 이 기록을 이전 가상 TFLOPS/링크 환경의 병목 결과로 해석하지 않는다.

| 조건 | 라운드–정확도 | 실제시간–정확도 | 대표 타임라인 | 최대 큐 |
|---|---|---|---|---|
| A Full | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/full/standard_plots/accuracy_vs_round.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/full/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/full/standard_plots/accuracy_vs_time.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/full/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/full/standard_plots/representative_round_timeline.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/full/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/full/standard_plots/maximum_queue_snapshot.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/full/standard_plots/maximum_queue_snapshot.pdf) |
| B Random | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/random/standard_plots/accuracy_vs_round.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/random/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/random/standard_plots/accuracy_vs_time.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/random/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/random/standard_plots/representative_round_timeline.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/random/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/random/standard_plots/maximum_queue_snapshot.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/random/standard_plots/maximum_queue_snapshot.pdf) |
| C Entropy | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/entropy/standard_plots/accuracy_vs_round.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/entropy/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/entropy/standard_plots/accuracy_vs_time.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/entropy/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/entropy/standard_plots/representative_round_timeline.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/entropy/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/entropy/standard_plots/maximum_queue_snapshot.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/entropy/standard_plots/maximum_queue_snapshot.pdf) |
| D Local CE | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/local_ce/standard_plots/accuracy_vs_round.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/local_ce/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/local_ce/standard_plots/accuracy_vs_time.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/local_ce/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/local_ce/standard_plots/representative_round_timeline.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/local_ce/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/local_ce/standard_plots/maximum_queue_snapshot.png) / [PDF](../../../src/results/20261115_phase2_selective_sd/recovery_01/main/local_ce/standard_plots/maximum_queue_snapshot.pdf) |

## 실행·복구 이력과 종료

20:37KST 검증·Smoke 관리 시작 후 A를20:40:37, B를20:54:08, C를21:03:36KST에 fresh 시작했다. C 종료 후 D의 첫 자식은 **CUDA 학습 전** strict idle 검사에서 거절됐다. 부모 snapshot은 무프로세스/0%/충분한 메모리였지만 자식 원시값이 없어 원인은 확정하지 않는다. 원 root.failed와677파일은 보존했다.

새 `recovery_01`는 source82와 바이트 동일한 사본에서 완료된 A/B/C·전체 Smoke·CUDA 검증을 재사용했다. 관리1827360/child1827363이 **21:16:00KST** D만 fresh20R로 시작했고, 원래 UUID/no-process/0%/free80% 기준을 통과했다. 결정 기준은 바꾸지 않고 자식의 동일 검사 query를 추가 기록했다. **21:26:27KST** 네 조건 합본·사후 감사·보존 검사까지 완료했다. 원래 failed와 현재 completed를 구분하며 [권위 포인터](../../../src/results/20261115_phase2_selective_sd/recovery_pointer.json)와 위 완료 상태를 따른다.

[재사용 검증](../../../src/results/20261115_phase2_selective_sd/recovery_01/verification_reused.json) · [자식 strict 검사 원시값](../../../src/results/20261115_phase2_selective_sd/recovery_01/child_admission.json) · [첫 D main 명령](../../../src/results/20261115_phase2_selective_sd/recovery_01/main_local_ce_launch.json) · [입력8 SHA](../../../src/results/20261115_phase2_selective_sd/recovery_01/input_sha256.json).

모든 실행·분석은 기존 `hsfl-keepalive`의 `/workspace/HSFL/src`에서 수행했다. 학습 후 추가 GPU 학습·평가나 Local Loss/전송비율/다른 seed 실험을 실행하지 않았다. 완료 경로를 덮어쓰거나 기존 관리자를 재실행하지 않는다.
