# Phase D — Learning-State-Based SD Budget 비교

작성일: **2026-11-19**, Asia/Seoul. 기존 [Adaptive SD 네트워크 실험](../../11-18/02-adaptive-sd-network/README.md)을 보존한 새 사본이다.

## 3seed × 4정책 완료 결과

후속 **D2/D3 R1 및 D2 R5/R10 entropy 분포 요청**:
D2와D3의R1은3seed모두저장된NPZ 전체배열(logits/entropy/labels/selected 등)이 exact일치한다.
각round의 전체원본방문 pre-step Aux normalized entropy를 사용하며 R1도24배치동안Aux가학습되는과정의분포다.
전체개요는10Client×3seed=90,000visits/round를합쳤다. 개요표시만32bin이며Controller와Client별그림은256bin이다.
개요의점선은30개의Client별threshold평균이며합친분포에서Otsu를재계산한값이아니다.

| 관측round | 평균 entropy | 중앙값 | Client threshold평균 | 자신의threshold보다높은비율 |
|---|---:|---:|---:|---:|
| R1 (D2=D3) | .571070 | .568110 | .589714 | 45.032% |
| R5 D2 | .318659 | .322050 | .320443 | 50.126% |
| R10 D2 | .278039 | .275677 | .289323 | 46.058% |

- 전체분포: [PNG](../../../src/results/20261119_phase_d_entropy_r1_r5_r10/entropy_overview.png) · [PDF](../../../src/results/20261119_phase_d_entropy_r1_r5_r10/entropy_overview.pdf)
- C0/C3/C7 상세 seed42: [PNG](../../../src/results/20261119_phase_d_entropy_r1_r5_r10/entropy_clients_seed42.png) · [PDF](../../../src/results/20261119_phase_d_entropy_r1_r5_r10/entropy_clients_seed42.pdf)
- C0/C3/C7 상세 seed43: [PNG](../../../src/results/20261119_phase_d_entropy_r1_r5_r10/entropy_clients_seed43.png) · [PDF](../../../src/results/20261119_phase_d_entropy_r1_r5_r10/entropy_clients_seed43.pdf)
- C0/C3/C7 상세 seed44: [PNG](../../../src/results/20261119_phase_d_entropy_r1_r5_r10/entropy_clients_seed44.png) · [PDF](../../../src/results/20261119_phase_d_entropy_r1_r5_r10/entropy_clients_seed44.pdf)
- [Client별 모든 seed·round 통계 CSV](../../../src/results/20261119_phase_d_entropy_r1_r5_r10/entropy_by_client_seed_round.csv) · [요약CSV](../../../src/results/20261119_phase_d_entropy_r1_r5_r10/entropy_summary.csv) · [입력/그림SHA manifest](../../../src/results/20261119_phase_d_entropy_r1_r5_r10/manifest.json)

Client상세그림의R5/R10도D2분포이며회색R1reference선만참고로겹쳤다. D3의후속학습분포라고해석하지않는다.
원래입력보존·추가학습/평가없음이다.

후속 **라운드별 실제 SD 전송 비율 그림**: nominal budget 대신 각 round의 실제 선택SD/전체원본방문(30,000)을 사용했다.
평균·음영은3seed 평균±표본SD(ddof1)이고 Client별패널은각ID의3seed 평균이다.
R1/R2 전원100%, R20 전체 실제평균 D0/D1/D2/D3는31.00/30.61/63.97/24.08%다.
배치별ceil 때문에 nominal예산과 소폭 다르다. D0는같은seed에서모든Client비율이동일하다.

- 4정책 합본: [PNG](../../../src/results/20261119_phase_d_transmission_ratio/sd_ratio_comparison.png) · [PDF](../../../src/results/20261119_phase_d_transmission_ratio/sd_ratio_comparison.pdf)
- 정책별 Client 곡선: [PNG](../../../src/results/20261119_phase_d_transmission_ratio/sd_ratio_client_panels.png) · [PDF](../../../src/results/20261119_phase_d_transmission_ratio/sd_ratio_client_panels.pdf)
- [평균·SD CSV](../../../src/results/20261119_phase_d_transmission_ratio/ratio_mean_std.csv) · [Client/seed/round CSV](../../../src/results/20261119_phase_d_transmission_ratio/ratio_by_client_seed_round.csv) · [입력·그림SHA manifest](../../../src/results/20261119_phase_d_transmission_ratio/manifest.json)

**2026-11-19 21:02:18 KST**, `status.completed`로12조건 각20R·총240R/57,600Jobs/720만원본visits를 완료했다. 아래 시작 시점 진행 기록은 과거 이력이다.
표는 seed42/43/44 평균±표본표준편차(ddof1)이며, 시간은 가상 학습+FedAvg+모델교환으로 평가/보고를 제외한다.

| 정책 | 최종 정확도% | 최고 정확도% | last5 평균% | last10 평균% | 누적 SD GB | 누적 가상초 |
|---|---:|---:|---:|---:|---:|---:|
| D0 Global Fixed .5 | 48.55±4.79 | 48.55±4.79 | 45.65±3.44 | 41.10±2.44 | 39.28±1.52 | 6727±253 |
| D1 Client Fixed .5 | 46.83±5.09 | 49.32±3.49 | 44.70±1.56 | 41.37±1.41 | 39.84±1.83 | 6367±803 |
| D2 Client Dynamic Otsu | 49.51±1.59 | 52.51±1.39 | 45.96±1.42 | 42.26±0.51 | 57.67±1.83 | 10571±847 |
| D3 Client R1Reference Otsu | 42.60±6.16 | 46.87±0.28 | 41.10±2.42 | 38.84±1.37 | 35.54±1.31 | 5903±281 |

### RQ 해석

- D1−D0 last10은 +.272±1.634%p(대응seed차이),2/3seed만 양수다. SD는D0보다1.42% 많고 누적시간은5.36% 짧았다. 개별예산의 정확도 우세는 미확정이다.
- D2는 last10 평균이 가장 높지만 D0 대비 +1.159±2.835%p,2/3seed만 양수다. SD46.81%·가상시간57.14% 증가를 동반해 정확도/전송효율을 함께 개선했다고 볼 수 없다.
- D3는 D0보다 SD9.51%·시간12.25% 감소했으나 last10−2.251±1.098%p로3/3seed 모두 낮았다. seed42최종35.52% 등 마지막 지점 변동도 크다.
- Dynamic Otsu의 mean threshold는R1 .589714→R20 .256771로 낮아지고, mean entropy .571070→.234190에도 high-H비율45.032%→42.006%로 유지됐다. 따라서 R20 평균 적용예산이63.577%였다. 학습 상태의 절대 개선과 함께 threshold도 이동하는 현상이 관측됐다.
- Reference Otsu는 mean threshold .589714 고정으로 high-H비율45.032%→3.294%, R20 평균 예산23.747%까지 줄었다. D0 R20은threshold.5/high-H9.532%/budget30.659%다. 초기reference의 적합성·과신·정확도 손실의 인과를 확정하지 않는다.
- 사용threshold fallback은전체0건이다. Otsu 분리도·peak 진단은 formal 두집단/단봉성 증명이 아니며 raw histogram과 함께 해석한다.

### TTA

| 정책 | 40% 도달 가상초(평균±SD) | 도달seed | 45% 도달 가상초 | 도달seed |
|---|---:|---:|---:|---:|
| D0 | 5850±87 | 3/3 | 6206±47 | 2/3 |
| D1 | 4910±986 | 3/3 | 5945±830 | 3/3 |
| D2 | 7623±653 | 3/3 | 8823±759 | 3/3 |
| D3 | 5072±433 | 3/3 | 5648±298 | 3/3 |

40%TTA는D1이D0보다평균16.07% 짧지만seed43은더늦어2/3seed개선이다. D3는40%TTA가3/3seed빠르지만last10은3/3seed낮아도달속도와후반정확도를구분한다. D2는40%TTA가3/3seed늦다. 45%의D0는2seed조건부평균이므로3seed도달정책과같은모집단평균으로순위화하지않는다. 최초crossing은지속유지/수렴보장이아니다.

가상Serveridle은 정책평균99.60–99.66%이며 지속서버큐혼잡조건이 아니다. 같은네트워크 trace를공유한3개데이터/모델seed·20R 결과로네트워크시나리오일반성이나장기수렴을주장하지않는다.

### 완료 검증과 그래프

CPU57/CUDA18·각seed네정책3R Smoke·각main 원시/시간/entropy/Controller/선택/Server shape/bytes/version/공통입력 감사를 통과했다. D0 seed42는기존D의전체20R plan/jobs/실입력/Aux logits/선택/Test loss·정확도/가상시각과 exact 일치했다. 보고시점 평균/표본SD·원시요약 재계산, 모든494 PNG/PDF SHA, source146/input7·이전7103파일/legacy모델 보존을 재확인했다. 새 학습·평가·재개를 시작하지 않았다.

- [완료검증](../../../src/results/20261119_phase_d_budget/completion_review.json) · [독립 결과검토](../../../src/results/20261119_phase_d_budget/result_review_20261119.json)
- [정책별3seed 평균·표준편차 CSV](../../../src/results/20261119_phase_d_budget/main/comparison/summary_mean_std.csv) · [각seed 수치 CSV](../../../src/results/20261119_phase_d_budget/main/comparison/summary_by_seed.csv)
- [TTA 평균·도달수 CSV](../../../src/results/20261119_phase_d_budget/main/comparison/tta_mean_std.csv) · [각seed TTA CSV](../../../src/results/20261119_phase_d_budget/main/comparison/tta_by_seed.csv)
- [Entropy/threshold/budget 추세 CSV](../../../src/results/20261119_phase_d_budget/entropy_trends_review_20261119.csv)
- 3seed 정확도–round: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/accuracy_vs_round.pdf)
- 3seed 정확도–가상time: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/accuracy_vs_time.pdf)
- SD 업로드–round: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/sd_upload_vs_round.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/sd_upload_vs_round.pdf)
- Final/Best/last10: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/accuracy_summary.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/accuracy_summary.pdf)
- SD–last10절충: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/payload_accuracy_tradeoff.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/payload_accuracy_tradeoff.pdf)
- Test loss: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/test_loss_vs_round.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/test_loss_vs_round.pdf)
- TTA: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/tta_comparison.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/tta_comparison.pdf)
- seed42 threshold변화: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/entropy_threshold_seed42.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/entropy_threshold_seed42.pdf)
- seed42 high-H비율: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/high_entropy_ratio_seed42.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/high_entropy_ratio_seed42.pdf)
- seed42 개별budget: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/client_budget_seed42.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/client_budget_seed42.pdf)
- seed42 C0/C3/C7의R1/5/10/20 histogram: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/entropy_histograms_seed42.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/entropy_histograms_seed42.pdf)
- seed43 threshold변화: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/entropy_threshold_seed43.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/entropy_threshold_seed43.pdf)
- seed43 high-H비율: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/high_entropy_ratio_seed43.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/high_entropy_ratio_seed43.pdf)
- seed43 개별budget: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/client_budget_seed43.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/client_budget_seed43.pdf)
- seed43 C0/C3/C7의R1/5/10/20 histogram: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/entropy_histograms_seed43.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/entropy_histograms_seed43.pdf)
- seed44 threshold변화: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/entropy_threshold_seed44.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/entropy_threshold_seed44.pdf)
- seed44 high-H비율: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/high_entropy_ratio_seed44.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/high_entropy_ratio_seed44.pdf)
- seed44 개별budget: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/client_budget_seed44.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/client_budget_seed44.pdf)
- seed44 C0/C3/C7의R1/5/10/20 histogram: [PNG](../../../src/results/20261119_phase_d_budget/main/comparison/plots/entropy_histograms_seed44.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/comparison/plots/entropy_histograms_seed44.pdf)

각 실행 표준4그림(정확도 비교는 위 합본 사용):

| seed·정책 | 라운드–정확도 | 가상시간–정확도 | 대표 타임라인 | 최대 대기큐 |
|---|---|---|---|---|
| 42 D0 | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D0/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D0/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D0/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D0/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D0/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D0/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D0/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D0/standard_plots/maximum_queue_snapshot.pdf) |
| 42 D1 | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D1/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D1/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D1/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D1/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D1/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D1/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D1/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D1/standard_plots/maximum_queue_snapshot.pdf) |
| 42 D2 | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D2/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D2/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D2/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D2/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D2/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D2/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D2/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D2/standard_plots/maximum_queue_snapshot.pdf) |
| 42 D3 | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D3/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D3/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D3/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D3/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D3/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D3/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed42/D3/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed42/D3/standard_plots/maximum_queue_snapshot.pdf) |
| 43 D0 | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D0/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D0/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D0/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D0/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D0/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D0/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D0/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D0/standard_plots/maximum_queue_snapshot.pdf) |
| 43 D1 | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D1/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D1/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D1/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D1/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D1/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D1/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D1/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D1/standard_plots/maximum_queue_snapshot.pdf) |
| 43 D2 | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D2/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D2/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D2/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D2/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D2/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D2/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D2/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D2/standard_plots/maximum_queue_snapshot.pdf) |
| 43 D3 | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D3/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D3/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D3/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D3/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D3/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D3/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed43/D3/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed43/D3/standard_plots/maximum_queue_snapshot.pdf) |
| 44 D0 | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D0/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D0/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D0/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D0/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D0/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D0/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D0/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D0/standard_plots/maximum_queue_snapshot.pdf) |
| 44 D1 | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D1/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D1/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D1/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D1/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D1/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D1/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D1/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D1/standard_plots/maximum_queue_snapshot.pdf) |
| 44 D2 | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D2/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D2/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D2/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D2/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D2/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D2/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D2/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D2/standard_plots/maximum_queue_snapshot.pdf) |
| 44 D3 | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D3/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D3/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D3/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D3/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D3/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D3/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261119_phase_d_budget/main/seed44/D3/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261119_phase_d_budget/main/seed44/D3/standard_plots/maximum_queue_snapshot.pdf) |

아래는 준비·실행 시작 당시의 조건과 기록이다.


사용자 명세에 따라 **D0/D1/D2/D3 × seed42/43/44 × fresh20R**를 GPU0에서 순차 실행한다.
C는 OFF이며 현재 C 개선 실험과 섞지 않는다. 명세의 완료 범위는 총12조건·240R·57600Jobs·720만원본visits다.
현재 실제 진행은 [새 status.json](../../../src/results/20261119_phase_d_budget/status.json)이 권위다.

**2026-11-19 17:20:49 KST 본학습 시작:** 관리1830034/child1830218이 GPU0에서 seed42 D0 fresh20R를 시작했다.
CPU57 제어·CUDA18 exact 수치 및 FedAvg/Aux 지속성·실제CUDA 가상callback20Jobs,
seed42 네정책 각3R Smoke(12R/240Jobs/30720원본visits/30506Server샘플),
공통입력·초기모델·trace·entropy/Otsu·Controller·시간/큐·70 PNG/PDF SHA 검증이 PASS했다.
D0 Smoke는 원래 D의 전체3R jobs/실Server입력/Aux logits·선택/계획/정확도·loss·가상시각과 exact 일치했다.
현재 D0 진행→D1/D2/D3→seed43/44이며 **전체12조건 완료 결과가 아니다.**
첫 본학습 R1의30,000visits/240Steps·Test14.33%/loss2.73309·가상668.630578초가 기존 D와 동일함을 확인했다.
[본학습 CUDA0 확인](../../../src/results/20261119_phase_d_budget/launch_confirmation.json).
[Smoke 검증](../../../src/results/20261119_phase_d_budget/smoke_seed42_verified.json) · [D0 기존결과 대조](../../../src/results/20261119_phase_d_budget/d0_smoke_equivalence.json) · [본학습 시작 기록](../../../src/results/20261119_phase_d_budget/main_s42_D0_launch.json).

## 비교 정책

| 정책 | 예산 범위 | 관측 entropy threshold |
|---|---|---|
| D0 | Client 평균 p + .2 → Global budget | 고정 .5; 기존 D와 동일 |
| D1 | 각 Client p_i + .2 → 개별 budget | 고정 .5 |
| D2 | 각 Client p_i + .2 → 개별 budget | 해당 관측 round 분포의 Otsu |
| D3 | 각 Client p_i + .2 → 개별 budget | R1 분포의 Otsu를 고정 |

공통으로 이전 완료 round의 전체 원본 방문 pre-step Aux logits에서 normalized entropy를 계산한다.
R1/R2 모두Full, R3부터 예산을 적용한다. 첫 활성 EMA는 R2 raw 후보로 초기화하며 이후 .3 EMA,
예산하한.2/상한1/변화폭.1/복원ON은 기존 `GlobalBudget`을 그대로 재사용한다.
Threshold는 다음 round의 예산만 결정하며 현재 배치 선택 cutoff로 사용하지 않는다.
실제 선택은 기존 `ceil(rB)` 및 Mix80의 half-up Entropy80% + 나머지 후보의 중복없는Random20%다.
D1–D3에서 `controller_rounds.csv`의 `applied_budget`은 실제 개별 예산이다.
호환용 `b_global` 필드는 개별 예산의 평균을 표시하며 개별 갱신이나 선택에 공통 예산으로 적용하지 않는다.

## 유지 조건과 명세 충돌 처리

CIFAR10 / CIFAR-stem ResNet18 / cut2 / SD[B,128,16,16], 10×3000, capacity-balanced Dirichletα=.1,
B128/마지막56·LocalEpoch1, Adam.001/wd.0005·ClientFedAvg/reset·ServerAdam지속·Client별Aux B/Adam지속·AuxFedAvg없음이다.
전체 B Client forward·전체 detached B Aux 학습·선택 m의 Server meanCE/반환gradient(배율1)만 Client backbone에 적용한다.
기존 individual FCFS·Client별1 outstanding·FedAvg·BN·Selection을 변경하지 않는다. v6 W2/Proto/추정gradient를 추가하지 않는다.

- Client0–2 UL/DL9–11Mbps,3–6 45–55,7–9 90–110, Client·방향·round별 독립 추출/round내고정이다.
- **명세2.1의 동일 UL/DL 변동계수는 기존 사용자 확정의 독립 UL/DL과 충돌한다.** 같은 절의 기존 설정 우선 확인·보고 조항에 따라 기존 독립 UL/DL과 원본20R trace를 그대로 유지했다.
- 네트워크 trace는 seed42의 기존 값을 **세 데이터seed·모든정책 공통**으로 사용한다. 데이터 분할/기본모델/Aux/증강/선택에는 해당42/43/44 seed를 적용한다. 네트워크 재추출로 정책 비교를 교란하지 않는다.
- Client 전원1.5TFLOPS, Server20TFLOPS·전파/RTT/loss/jitter0, 가상FLOPs/FLOPS+bytes/Mbps 및 모델교환/FedAvg 시간 유지다.
- 실제 CUDA0 학습이며 wall을 가상 시계에 더하지 않는다. 평가/보고 제외·실제wall별도다. 8192/sleep/A5000 실측 정규화 없음이다.
- Otsu/Controller CPU 후처리에 별도 임의 가상 비용은 부과하지 않았다. 연산·네트워크 모사를 유지한 알고리즘 비교이며 Controller 실제 overhead까지 포함한 하드웨어 TTA 재현이 아니다.

## Otsu 규칙과 진단

고정 **256bin·[0,1]** histogram, bin center를 threshold로 사용한다. between-class variance 최대값,
정확한 동점은 낮은 center를 택한다. 실제 p는 원본 entropy에 strict `>`로 계산한다.
범위≤1e-8·점유bin1개·유효한 split 없음이면 threshold.5 fallback을 사용하고 원인을 기록한다.
NaN/Inf/범위 밖 값·빈 입력은 거절하며 조용히 대체하지 않는다.

각 Client/round의 histogram·mean/median/std/min/max·동적Otsu·R1reference·사용threshold·p·raw/EMA/적용budget을 저장한다.
D3의 **실제reference fallback**과 매 round **진단용dynamic Otsu fallback**을 구분한다.
분리도는 histogram between/total variance, peak수는 고정 smoothing의 보조 진단이다.
peak<2 또는 분리도<.5를 weak/unimodal 후보로 기록하지만 formal 단봉성 검정이나 두 난이도 집단의 증거가 아니며 예산을 추가 변경하지 않는다.

## 검증과 실행 순서

소스146/input7 동결, 기존7103파일 및 legacy source/model registry를 보존한다.
학습 루프 변경은 Controller import/variant 및 전체 entropy 관측 adapter 연결에 한정한다.
원래 Client/Server/Aux·선택·optimizer·FCFS·가상engine·FLOPs프로파일·집계는 동일하다.

1. 기존34+새23 모델 없는 제어 테스트: Otsu 독립 brute-force·상수/저·고·NaN/Inf/fallback·독립예산·EMA·복원·인과성·D0 기존20R Controller 동작 exact.
2. CUDA에서 D0-vs기존D plan으로 B128/B56·Full/Partial gradient/Client/Server/Aux/Adam exact4건, 기존고정/동적비율14건 및 가상callback/FedAvg 지속성 검증.
3. 각 seed의4정책 실제GPU0 **3R×2batch/client Smoke**→원시/시간/entropy/Controller·입력공통성 audit→합본 보고.
4. 같은 seed의4정책 fresh20R→각 원시 audit/합본. seed42 통과 뒤43,44를 순차 진행한다.
5. seed42 D0는 Smoke3R와 본학습20R에서 **원래 D와 전체 plan·SD count·jobs·실Server입력·pre-stepAux logits/선택mask·Test loss/정확도·가상시각 exact 대조**한다.
6. 세 seed가 모두 완료되면 mean/sampleSD(ddof1), TTA 도달seed 수, entropy/threshold 변화 및 합본을 생성한다.

오류 시 후속 차단·중복실행 금지·활성소스/입력 수정금지·checkpoint 저장/재개 미지원이다.
완료 후 추가 실험은 자동으로 시작하지 않는다. 현재 완료 여부는 새 status를 확인한다.

## 원시·분석·그림

- [사용자 명세 사본](../../../src/results/20261119_phase_d_budget/inputs/user_spec.md)
- [동결 조건](../../../src/results/20261119_phase_d_budget/inputs/policy.json) · [시스템·네트워크 trace](../../../src/results/20261119_phase_d_budget/inputs/system.json)
- [준비 manifest](../../../src/results/20261119_phase_d_budget/preparation.json)
- [관리자](../../../src/results/20261119_phase_d_budget/source/phase_d/launch.py) · [새 Controller](../../../src/results/20261119_phase_d_budget/source/phase_d/controller.py) · [Otsu](../../../src/results/20261119_phase_d_budget/source/phase_d/otsu.py)
- [본학습 폴더](../../../src/results/20261119_phase_d_budget/main) / [Smoke 폴더](../../../src/results/20261119_phase_d_budget/smoke)

각 `main/seed42|43|44/D0|D1|D2|D3/`에 학습정확도/전송량/Controller/실제jobs·Server입력,
`entropy_rounds.csv`, `entropy/roundNN.json`의 Client별256bin histogram과 사용/동적/reference threshold,
원본 `auxiliary_samples/roundNN.npz` logits·entropy·labels·selectedmask를 보존한다.
각 실행은 표준4 PNG/PDF와 manifest를 저장한다: accuracy_vs_round / accuracy_vs_time /
representative_round_timeline / maximum_queue_snapshot.

각 seed 및 전체 `comparison/`는 정확도–round/가상time, TestLoss, Aux정확도, SD전송량,
Client별실제비율/mean·medianEntropy/threshold/p/budget/raw/EMA, 완료격차/평균Q,
Final/Best/last10 막대, 누적SD–last10 tradeoff, TTA를 생성한다.
대표 Client0/3/7의 R1/5/10/20 histogram에 D2와D3 분포·사용threshold를 함께 표시한다.
두 정책의 학습분포가 다르므로 같은 분포에 threshold만 바꾼 통제라고 해석하지 않는다.

TTA는 사전30/40/45%의 최초 공식평가 도달점이며 미달은 missing으로 남긴다.
도달한 seed에 대한 조건부 평균·표준편차와 도달/전체 seed수를 함께 보고한다.
세 seed 시간곡선은 **같은 round의 평균시간·평균정확도**이며 같은시간 보간 평균이 아니다.
20R 초기 검증이므로 장기 수렴이나 최종 우월성을 일반화하지 않는다.
