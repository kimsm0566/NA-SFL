# NA-SFL Phase1 — Auxiliary의 서버 난이도 예측 검증

작성·완료일: **2026-11-15 (Asia/Seoul)**.

**GPU0에서 20라운드 학습과 결과 분석을 완료했다. 이번 조건에서는 Residual Aux B의 Local CE가 서버의 어려운 표본을 가장 잘 찾았다.** 배치 내부 Recall@20%는 B CE **72.62%**, A CE **59.54%**, Random **20.34%**였다. B CE는 모든 10개 클라이언트와 모든 20개 라운드에서 A CE보다 높았다. 단일 seed의 진단 결과이며, 실제 SD 선택에 따른 통신량·최종 정확도·TTA 개선은 아직 검증하지 않았다.

[사용자 원문 명세](../../../src/results/20261115_phase1_aux_difficulty/inputs/user_spec.md) · [완료 상태](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/status.json) · [학습 요약](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/summary.json) · [독립 사후 검증](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/post_analysis/verification.json) · [구현](../../../src/phase1_difficulty).

## 주요 결과와 최종 답

아래 값은 동일 실행의 **600,000회 표본 방문/4,800개 미니배치** 전체를 사용한다. 30,000개 고유 학습 표본을 20회 방문한 것이며, 60만 개의 독립 표본이라는 뜻은 아니다. CE/entropy와 서버 정답 집합의 순위는 항상 **각 클라이언트의 각 미니배치 내부**에서 계산한다.

| 지표 | Aux A: GAP+Linear | Aux B: Residual |
|---|---:|---:|
| CE–Server CE 배치 내부 Spearman 평균 | 0.6152 | **0.8062** |
| 전체 방문을 합친 pooled Spearman | 0.6930 | 0.8247 |
| **CE 기반 Hard Recall@20%** | **59.54%** | **72.62%** |
| Entropy 기반 Hard Recall@20% | 33.34% | 44.50% |
| 같은 예산의 Random Recall, 100회 평균±SD | 20.336% ± 0.102%p | 동일 |
| Local online accuracy | 68.27% | 77.12% |
| Local CE 평균 | 0.8428 | 0.6243 |
| Server online accuracy / CE | 74.85% / 0.7213 | 동일한 Server |

출처: [전체 진단 요약](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_summary.json), [독립 재계산·추세·비용](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/post_analysis/report_metrics.json). Pooled 상관에는 클라이언트 간 차이와 학습 시점 차이가 섞일 수 있어, 결론은 배치 내부 상관과 Recall을 중심으로 내린다. Random의 SD는 반복 선택 100회에 따른 변동이며, seed 간 불확실성이나 신뢰구간이 아니다.

**Q1. Auxiliary로 서버가 어려워하는 표본을 탐지할 수 있는가?** 이번 조건에서는 가능하다. H1과 H2를 지지하는 양의 배치 내부 상관과 Random 대비 높은 Recall을 확인했다. B CE는 Random보다 **52.29%p**, 약 **3.57배**의 Recall을 얻었다. 여기서 어려움은 동일 시점의 Server CE가 높은 표본이라는 정의다. 그 표본을 실제 선택하면 학습 기여도가 더 높아진다는 결론까지 증명한 것은 아니다.

**Q2. GAP+Linear와 Residual 중 어떤 구조가 적절한가?** 난이도 예측 성능을 우선하면 **B**가 적절하다. B CE의 Recall은 A보다 **13.08%p** 높고, 10/10 클라이언트·20/20 라운드에서 앞서 H3를 지지한다. A도 Random보다 충분히 높아 저비용 기준선으로 가치가 있다. B는 파라미터가 약 230배이고 추가 연산·메모리도 커, 통신 절감까지 포함한 최종 선택은 후속 실험에서 판단해야 한다.

**Q3. 이후 SD 선택에는 Entropy와 Local CE 중 무엇이 타당한가?** **Local CE를 우선 후보로 삼는 것이 타당하다.** CE는 A/B 모두에서 Entropy보다 높았고, 20/20 클라이언트×Aux 조합에서도 동일했다. B에서 CE의 이점은 **28.12%p**다. 실제 선택·전송 생략 기능은 이번에 구현하거나 실행하지 않았다.

![배치 내부 Hard Recall 비교](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/hard_recall_vs_round.png)

## 학습 시점·클라이언트별 해석

**초기에는 예측하지 못하는가?** 각 클라이언트의 Aux가 아직 한 번도 업데이트되지 않은 R1/batch0의 10개 배치에서는 A/B 배치 내부 상관 평균이 **−0.2065/−0.0883**, CE Recall이 **18.85/23.85%**였다. 이 10개 배치만으로 초기 예측 능력을 확정할 수는 없지만, 학습 전부터 좋은 점수라고 가정할 근거는 없다. 한 라운드 안에서도 Aux가 학습되므로 R1 전체 평균은 이 초기 상태와 구분해야 한다.

| 초기 5R 평균 → 마지막 5R 평균 | Aux A | Aux B |
|---|---:|---:|
| 배치 내부 CE Spearman | 0.5537 → 0.6174 | 0.7622 → 0.8231 |
| CE Hard Recall@20% | 55.32% → 59.99% | 69.43% → 73.42% |

초기에는 개선되지만 20R 내내 단조 증가하지는 않는다. B는 비교적 일찍 높은 수준에 도달하고, A는 중반 이후 정체·일부 하락도 보인다. 초기 점수를 바로 선택에 사용하는 정책은 별도 검증이 필요하다.

**일부 클라이언트에서 나빠지는가?** 그렇다. CE Recall의 클라이언트별 범위는 A **43.69~70.65%**, B **64.32~78.39%**다. 가장 낮은 A는 Client7, 가장 낮은 B는 Client5였으며, 모두 각자의 Random 기준보다 높았다. 이 실행에는 IID나 다른 α 대조군이 없으므로 편차의 원인을 Non-IID 하나로 분리해 단정하지 않는다. [클라이언트별 원시 지표](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/auxiliary_metrics_per_client.csv).

**소수 클래스의 과신도 관찰됐다.** 클라이언트 내 학습 비중이 5% 미만인 관측 클래스들을 합치면 29개 Client–Class 쌍/16,000회 방문이다. 이 집단의 Local accuracy는 A **1.11%**, B **10.31%**였다. 특히 B의 confidence≥0.9인 1,604회 방문 중 **86.78%**가 오답이었고, 배치 내부 저엔트로피 구간의 1,250회 방문 중 **81.04%**가 오답이었다. A의 고신뢰 방문은 269회이고 전부 오답이었다. 전체 집단에서의 고신뢰 오답률 A/B **2.35/3.55%**만 보면 이 현상이 가려진다. 반복 방문을 포함한 기술적 집계이며, 클래스 비중 5%는 사후 분석을 위한 명시적 구분이다. [클래스별 CSV](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/overconfidence_per_client_class.csv) · [비중별 집계·재현 코드](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/post_analysis/client_class_summary.json).

## Gradient 진단과 비용

R1/5/10/15/20의 각 클라이언트 local batch0에서만 진단했다. **BN으로 결합된 mean-CE gradient의 표본별 slice**이며 독립적인 단일 표본 gradient가 아니다. Whole-batch 값도 별도로 남겼다.

| 지표 | Aux A | Aux B |
|---|---:|---:|
| 표본 slice cosine 평균, 각 6,400개 | 0.0452 | 0.0694 |
| 표본 slice 음의 cosine 비율 | 15.48% | 16.77% |
| 표본 slice norm ratio 중앙값 | 0.1388 | 0.2149 |
| Whole-batch cosine 평균, 각 50개 | 0.0476 | 0.0727 |
| Whole-batch 음의 cosine 비율 | 8.00% | 8.00% |
| Whole-batch norm ratio 중앙값 | 0.1420 | 0.3570 |

R1의 slice 음수 비율은 A/B **43.20/47.81%**였고 이후 줄었다. Whole-batch 음수는 R1에서 각 4/10개였으며 R5/10/15/20에는 없었다. **난이도 예측 성능에 비해 gradient 방향 일치는 약하다.** 이 결과를 근거로 Aux gradient로 Server gradient를 대체해서는 안 된다. 이번 학습에서도 Aux gradient는 Client에 적용하지 않았다.

| 추가 비용 | Aux A | Aux B |
|---|---:|---:|
| 클라이언트별 파라미터 | 1,290 | 296,714 |
| 본학습 배치당 forward CUDA span 평균 | 0.289ms | 8.549ms |
| 본학습 배치당 backward+Adam CUDA span 평균 | 0.687ms | 9.068ms |
| 진단용 입력 gradient의 전체 추가 CUDA span | 0.0967초 | 0.6296초 |
| 별도 B128 shadow head 첫 step 추가 peak allocated | 1,124,864bytes | 101,867,520bytes |

본학습 시간은 공유 GPU에서 측정한 CUDA event span이며 다른 Client 작업의 경합을 포함할 수 있다. 독립 장치의 처리량이나 TTA로 해석하지 않는다. Peak 비교는 별도 검증의 **shape가 같은 zero SD 입력·동시 모델 작업 없는 첫 step**이고 common SD 입력은 제외했다. 10명 전체 메모리 증가량이나 정상상태 실데이터 throughput 측정이 아니다. 본학습 전체 GPU allocated peak는 **5,704,702,976bytes**였다. [실행 계측](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/auxiliary_execution.json) · [독립 CUDA 검증](../../../src/results/20261115_phase1_aux_difficulty/verification/verification.json).

## 실행 조건과 학습 경로

| 항목 | 설정 |
|---|---|
| 실제 GPU | GPU0 NVIDIA RTX A5000, UUID7d535c37… |
| 모델 | 기존 CIFAR용 3×3 stem ResNet18/cut2, SD `[B,128,16,16]` |
| 데이터 | CIFAR10 train50k 중 기존 정책 30k 사용/Test10k, 10명×3000장 |
| 분포·전처리 | 기존 capacity-balanced Dirichlet α=.1/seed42·기존 loader/증강 |
| 학습 | B128/마지막56·local epoch1·정확히20R·목표/미개선 종료 없음 |
| 기본 경로 | 기존 SplitFedV2 individual live_async FCFS·100% SD·실제 Server CE gradient |
| Optimizer | 기존 Adam lr.001/wd.0005/β(.9,.999)/eps1e-8 |
| Base 상태 | Client 매R FedAvg 후 Adam reset·Shared Server/Adam 지속 |
| Aux 상태 | Client별 A/B 독립 파라미터·Adam, 모델/Adam 모두 round간 지속·Aux FedAvg 없음 |
| 비활성 | Network/Compute simulation·SD 선택/생략·Prototype·추정 gradient·W2·multi-update·adaptive scheduling |

이번 사용자 명세의 별도 진단 조건이 기존 VGG5 네트워크 이질성/PipeSFL 기준 환경보다 우선한다. 기존 환경 JSON과 NA-SFLv1~v7, 모델·결과는 보존했다. Aux optimizer의 lr/wd/betas는 Base와 같고, 모델과 Adam 상태의 round간 지속은 구현 시 명시한 정책이다. 이번 실행은 checkpoint를 저장하지 않아 해당 학습 상태의 재개를 지원하지 않는다.

원래 `NASFLTrainer`의 초기화/배치 생성/Client FedAvg/공식 Test와 `run_async_round`의 Client worker·stream/단일 FCFS를 재사용했다. A/B에는 같은 `Z.detach()`를 주며, 원래 `SFLV2Server.process`의 **한 번뿐인 forward**를 hook해 pre-step logits를 기록한다. 추가 Server forward/step/BN 갱신은 없다. 원래 Client에는 Server mean-CE cut-gradient만 반환한다.

Client별 Aux 관측은 단일 공유 GPU의 Server callback 안에서 직렬 수행한다. 같은 SD·label·pre-step 시점을 맞추기 위한 진단 배치이며, 실제 분산 Client의 실행시간 모사가 아니다. Aux 초기화의 CPU/CUDA RNG는 fork/restore로 격리했다. 추가 연산이 실제 도착 시점을 바꿀 수 있어, **독립 실행 사이의 20R 전체 FCFS 순서나 최종 모델이 비트 동일하다고 주장하지 않는다.** OFF/ON 수치 대조는 동일 초기 state·동일 고정 배치·동일 job 순서에서 수행했다.

## 완료·검증

**19:47:32KST 시작 → 20:02:43KST 관리자 완료.** 20R/600,000visits/4,800 Server·Client steps이며, 각 클라이언트의 A/B는 각각 480회 업데이트했다. 공식 Global Client+Server Test는 최고 **53.84%(R19)**, 최종 **49.43%**였다. 위 표의 online accuracy와 평가 데이터가 다르므로 구분한다.

실제 누적 학습+FedAvg는 **742.216763초**다. 이 시간은 Aux·진단 오버헤드를 포함하고 Test/파일 출력/그림 생성을 제외한다. 학습 loop 시계 시작 이후 초기 Test·라운드별 Test·보고까지 포함한 원시 경과는 **897.297688초**이며 앞선 데이터 로드·모델 초기화 시간은 포함하지 않는다. Phase1의 TTA 성능 지표로 사용하지 않는다.

- 모델 없는 제어 10개 PASS.
- B128과 실제 마지막 B56의 Aux OFF/ON: **Client/Server state·cut-gradient 최대 차이0**, Adam state 정확 일치. detach 격리·Aux optimizer 독립·Server BN 추가 forward 없음·Aux B BN 배치당1회·Aux의 Base FedAvg 비참여·기존 Client FedAvg/reset PASS.
- 사후 검증: 20개 NPZ의 세 모델 raw logits 전체로 prediction/CE/entropy/confidence를 재계산. 저장 CSV 대비 최대 절대 오차 **9.11×10⁻⁷**.
- 모든 라운드·Client의 표본 ID/원래 partition, 미니배치 230×B128+10×B56/R, 연속 Server version·SD/gradient bytes, 초기 모델과 전체 1R smoke/main 공통 240배치 입력 SHA 일치 PASS.
- 4,800배치의 Top-k Recall 및 배치 내부 Spearman을 독립 재계산해 일치 확인. Gradient **12,900행**(12,800 slices+100 whole-batch)·진단 round/batch/ID와 Aux 업데이트 횟수 검증 PASS.
- 기본4+진단9그림의 **26개 PNG/PDF SHA** 검증. source69/입력8, 기존 canonical114/base60/모델registry19·이전 실행 소스/원시·초기 실패156파일·recovery01의136파일 보존 PASS.

[사후 검증](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/post_analysis/verification.json) · [실제 사후 검증 소스](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/post_analysis/audit.py) · [원시 진단 SHA](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/post_analysis/raw_diagnostics_sha256.json) · [관리자 완료·보존 검사](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/completion_review.json).

## CSV·원시 데이터

모든 최종 데이터는 `recovery_02/main`에 있다. 실패 실행이나 smoke 결과를 최종 통계에 합치지 않았다.

| 파일 | 내용 |
|---|---|
| [training_accuracy.csv](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/training_accuracy.csv) | 공식 Test/online Server accuracy·실제 시간·step 수 |
| [auxiliary_metrics_per_round.csv](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/auxiliary_metrics_per_round.csv) | 20R×A/B 상관·Recall·accuracy·과신 |
| [auxiliary_metrics_per_client.csv](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/auxiliary_metrics_per_client.csv) | 10명×A/B 별도 지표 |
| [sample_difficulty_probe.csv](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/sample_difficulty_probe.csv) | 60만 방문의 ID/label/세 모델 pre-step 점수 |
| [hard_sample_recall.csv](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/hard_sample_recall.csv) | 배치 내부 선택의 round/client-round 집계·Random100회 |
| [gradient_alignment.csv](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/gradient_alignment.csv) | 진단 round·Client·batch·Aux·sample ID·scope·cosine·norm |
| [auxiliary_metrics_per_client_round.csv](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/auxiliary_metrics_per_client_round.csv) | Client×Round 추세 |
| [overconfidence_per_client_class.csv](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/overconfidence_per_client_class.csv) | 로컬 클래스 비중·고신뢰/저엔트로피 오답 |
| [logits/](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/logits) | 모든 방문의 원시 A/B/Server pre-step logits, round별 NPZ |

## 그래프

명세의 7범주는 A/B scatter를 나눠 **9그림/18 PNG·PDF**로 제공한다. Scatter의 8,000방문 추출은 시각화에만 적용하고 통계는 전체 60만 방문을 사용했다. [진단 manifest](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/manifest.json).

| 진단 그림 | PNG | PDF |
|---|---|---|
| Round–Server/Aux accuracy | [PNG](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/accuracy_vs_round_aux_server.png) | [PDF](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/accuracy_vs_round_aux_server.pdf) |
| Round–CE Spearman | [PNG](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/spearman_vs_round.png) | [PDF](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/spearman_vs_round.pdf) |
| Round–Hard Recall | [PNG](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/hard_recall_vs_round.png) | [PDF](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/hard_recall_vs_round.pdf) |
| A CE–Server CE | [PNG](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/aux_a_ce_vs_server_ce.png) | [PDF](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/aux_a_ce_vs_server_ce.pdf) |
| B CE–Server CE | [PNG](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/aux_b_ce_vs_server_ce.png) | [PDF](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/aux_b_ce_vs_server_ce.pdf) |
| A Entropy–Server CE | [PNG](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/aux_a_entropy_vs_server_ce.png) | [PDF](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/aux_a_entropy_vs_server_ce.pdf) |
| B Entropy–Server CE | [PNG](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/aux_b_entropy_vs_server_ce.png) | [PDF](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/aux_b_entropy_vs_server_ce.pdf) |
| Gradient cosine 분포 | [PNG](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/gradient_cosine_distribution.png) | [PDF](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/gradient_cosine_distribution.pdf) |
| Client별 Hard Recall | [PNG](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/client_hard_recall.png) | [PDF](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/difficulty_plots/client_hard_recall.pdf) |

기본 네 그래프도 함께 생성했다. 이번은 단일 진단 실행이므로 조건이 다른 과거 알고리즘의 정확도 곡선을 섞지 않았다. 대표 라운드는 실제 학습시간 중앙값에 가장 가까운 **R13**, 최대 FIFO 대기는 **R1의 9Jobs**이며 해당 첫 peak 구간은 약 **5.430ms**다. 네트워크 OFF이므로 도착은 같은 GPU에서 SD를 Server가 사용할 수 있게 된 enqueue 시점이다. Server wrapper 서비스에는 A/B 관측이 포함되고, 별도 CUDA Server forward/backward span에는 Aux가 제외된다. 따라서 이 큐를 이전 가상 시스템 시계의 서버 병목 결과로 해석하지 않는다.

| 기본 네 그래프 | PNG | PDF |
|---|---|---|
| accuracy_vs_round | [PNG](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/standard_plots/accuracy_vs_round.png) | [PDF](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/standard_plots/accuracy_vs_round.pdf) |
| accuracy_vs_time | [PNG](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/standard_plots/accuracy_vs_time.png) | [PDF](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/standard_plots/accuracy_vs_time.pdf) |
| representative_round_timeline | [PNG](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/standard_plots/representative_round_timeline.png) | [PDF](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/standard_plots/representative_round_timeline.pdf) |
| maximum_queue_snapshot | [PNG](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/standard_plots/maximum_queue_snapshot.png) | [PDF](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/standard_plots/maximum_queue_snapshot.pdf) |

[기본 네 그림 manifest·시간/큐 정의](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main/standard_plots/four_plot_manifest.json).

## 구현·복구 이력과 범위

첫 main은 100번째 job의 native periodic logger가 연결되지 않아 실패했다. `recovery_01`은 source69 중 `phase1_difficulty/train.py`의 logger 연결만 수정했고, 전체1R/240Jobs/30,000visits·B56·모든 산출을 정상 완료했다. 그다음 관리자가 로그 주기를50으로 잘못 가정해 로그4개를 요구하면서 main 전환을 막았다. 실제 주기는100이고 100/200 로그가 모두 정상이었다. `recovery_02`는 검증이 끝난 source69와 **바이트 동일**하며, 완료된 전체1R/CUDA 검증을 재사용한 뒤 fresh20R를 완료했다. 실패 상태와 각각156/136파일은 보존했다.

현재 권위는 [recovery_02/status.json](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/status.json)과 [권위 포인터](../../../src/results/20261115_phase1_aux_difficulty/recovery_pointer.json)다. 원 root.failed/recovery01.failed는 당시 이력이다. [수치·전체1R 재사용 검증](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/verification_reused.json) · [학습 코드 수정내역](../../../src/results/20261115_phase1_aux_difficulty/recovery_01/source_delta.json) · [실제 main 명령/환경](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/main_launch.json) · [동결 입력 정책](../../../src/results/20261115_phase1_aux_difficulty/recovery_02/inputs/policy.json).

실행·분석은 기존 `hsfl-keepalive` 컨테이너의 `/workspace/HSFL/src`에서 수행했다. 기존 완료 경로를 재실행하거나 덮어쓰지 않는다. 사후 분석 소스와 입력 SHA는 `post_analysis/`에 보존했다. 이번 범위는 Phase1에서 끝나며 SD 선택/전송량 최적화·Gradient Estimation·Prototype·Knowledge Distillation·Aux gradient의 Client 적용·새 시뮬레이션·100R 자동 실행을 추가하지 않았다.
