# Adaptive SD — 독립·라운드 변동 네트워크 실험

작성일: **2026-11-18**, Asia/Seoul.

수정일: **2026-11-19**. **7조건×20R 본학습·감사·비교그림 모두 완료**, 종료 **2026-11-19 01:29:22 KST**.
권위는 `status.completed`다. 아래 본학습 시작 시점의 진행 표시는 과거 기록이다.

## 완료 결과

후속 **2026-11-19 C 타임라인·D loss 진단**:

- C는 기존 표준 manifest의 중앙값 근접 대표 **R10**(학습 horizon88.161608초)을 그대로 선택하고 R1과 대조했다. 완료격차600.548892→34.747210초로 감소했지만 R10 저속80.84–88.16초/중속53.41–58.86초/고속53.46–61.49초로 완전 정렬되지는 않았다. 패널별 시간축 범위가 다르다. Client compute(Aux포함)/SD UL/완전수신/Queue/Server service/gradient DL/round barrier wait를 원시240Jobs의 실제 가상구간으로 표시하고 FedAvg·모델교환·평가를 제외했다. 짧은 서비스·큐 구간을 임의로 확대하지 않았다.
- D는 **선택된 Server 학습 CE**, **전체Test CE**, **전체원본방문 Aux CE**를 구분하고 high-entropy 비율 및 실제 적용budget을 별도 축에 표시했다. Server train CE는 배치평균CE×선택표본수의 합/전체선택표본수다. R1→R20 Test CE2.73309→1.51992, Aux CE1.15959→.52375, Server train CE1.27870→.89186, 높은entropy 비율59.63→11.563%, 적용budget100→32.657%다. D의 직접 피드백은 Test/Server loss가 아니라 이전 round 전체원본 Aux entropy이다. 서로 다른 표본·모델의 loss 절대값을 직접 비교하거나 수렴/과신 문제 해결을 단정하지 않는다.
- C 타임라인: [PNG](../../../src/results/20261119_adaptive_sd_cd_diagnostics/c_representative_timeline.png) · [PDF](../../../src/results/20261119_adaptive_sd_cd_diagnostics/c_representative_timeline.pdf)
- D 라운드별 loss·budget: [PNG](../../../src/results/20261119_adaptive_sd_cd_diagnostics/d_loss_vs_round.png) · [PDF](../../../src/results/20261119_adaptive_sd_cd_diagnostics/d_loss_vs_round.pdf)
- [C 타임라인 이벤트 CSV](../../../src/results/20261119_adaptive_sd_cd_diagnostics/c_timeline_events.csv) · [D 라운드별 loss CSV](../../../src/results/20261119_adaptive_sd_cd_diagnostics/d_loss_by_round.csv) · [그림·입력SHA 및 통계 manifest](../../../src/results/20261119_adaptive_sd_cd_diagnostics/manifest.json)

기존 입력 SHA 보존·새 학습/평가 없음이다.

후속 **2026-11-19 라운드별 전송량 그림**: 7방법 각각의 `sd_transmission_per_round.csv` 원시값으로 생성했다.
Client10명 합계 SD activation upload를 decimal GB(1GB=10^9bytes)로 표시하며 label/gradient/model 교환은 제외한다.
Gradient tensor의 byte 수는 SD와 정확히 같다. 표본 수 ceil 적용 때문에 고정20%의 실제 전송 비율은20.333%다.
모든 방법 R1은3.93216GB이고, R20 A/B/C/D/E/F/G는3.93216/.79954/1.33366/1.29106/.55365/.56269/.56885GB다.
E/F/G 곡선은 전송량이 비슷해 겹칠 수 있다. 기존 입력 SHA 보존·새 학습/평가 없음이다.

- 방법별7패널: [PNG](../../../src/results/20261119_adaptive_sd_transmission_plots/sd_transmission_per_method.png) · [PDF](../../../src/results/20261119_adaptive_sd_transmission_plots/sd_transmission_per_method.pdf)
- 합본 전송량·실제 비율: [PNG](../../../src/results/20261119_adaptive_sd_transmission_plots/sd_transmission_comparison.png) · [PDF](../../../src/results/20261119_adaptive_sd_transmission_plots/sd_transmission_comparison.pdf)
- [전체 round CSV](../../../src/results/20261119_adaptive_sd_transmission_plots/round_transmission_all_methods.csv) · [그림/입력SHA manifest](../../../src/results/20261119_adaptive_sd_transmission_plots/manifest.json)

시간은 가상 학습+FedAvg+모델교환이며 평가·보고를 제외한다. 모든 조건은 같은 seed42·20R 입력/네트워크 trace를 사용한다.

| 방법 | 최종 정확도% | 최고 정확도% (R) | last10 평균% | 가상 누적초 | SD/gradient 감소% |
|---|---:|---:|---:|---:|---:|
| A Full SD | 47.67 | 48.35 (18) | 42.388 | 13285.0 | 0.00 |
| B 고정20% Mix80 | 37.31 | 37.31 (20) | 32.275 | 3369.6 | 75.68 |
| C 시간균형만 | 37.27 | 48.95 (17) | 40.601 | 4503.2 | 46.42 |
| D Global budget만 | 47.05 | 47.05 (20) | 40.587 | 6914.8 | 48.62 |
| E 제안 Mix80 | 40.10 | 40.10 (20) | 32.924 | 3766.2 | 66.42 |
| F 제안 Entropy-only | 40.24 | 43.53 (15) | 35.428 | 3766.2 | 66.43 |
| G 제안 Random-only | 34.90 | 39.05 (18) | 33.360 | 3771.5 | 66.26 |

D는 Full 대비 최종 −0.62%p·last10 −1.801%p, 누적시간 52.05%를 사용했다. E는 Full 대비 최종 −7.57%p·last10 −9.464%p이며 누적시간28.35%·SD/gradient66.42% 감소다. 같은20R 총시간 비교이며 동일 정확도 TTA와 구분한다.
C는 최고48.95%(R17)이지만 최종37.27%로 변동이 크다. F는 E보다 last10 +2.504%p/최고 +3.43%p이며, 이번 단일seed·20R에서는 Mix80의 우월성을 확인하지 못했다.

40% 첫 도달 가상초는 A9294.51/B미달/C3822.31/D5760.88/E3766.18/F3389.01/G미달이다.
45%는 A10623.06/C4126.04/D6239.33초이며 다른 방법은 미달이다. 도달은 평가점 최초 crossing이며 지속 유지나 수렴 보장이 아니다.

### 큐·시간균형

| 방법 | 시간가중 평균 대기Jobs | 대기큐 비어있지 않음% | 가상 Server idle% | 최대 대기Jobs | R20 Client완료 격차초 |
|---|---:|---:|---:|---:|---:|
| A | 0.0000502 | 0.005021 | 99.632797 | 1 | 607.658 |
| B | 0.0000455 | 0.004472 | 99.639788 | 2 | 123.557 |
| C | 0.0001187 | 0.011465 | 99.411210 | 3 | 30.416 |
| D | 0.0000394 | 0.003899 | 99.634954 | 2 | 199.514 |
| E | 0.0000572 | 0.005657 | 99.556607 | 2 | 54.917 |
| F | 0.0000764 | 0.007640 | 99.556714 | 1 | 54.755 |
| G | 0.0000547 | 0.005471 | 99.555198 | 1 | 54.714 |

큐·idle은 전체 학습 round horizon 가중값이며 FedAvg/모델교환 구간을 분모에 넣지 않는다. 물리GPU idle이 아니다.
R1 완료 격차600.549초에서 R20 C30.416/E54.917초로 감소했다. C 최종 비율은 저속10%/중속30.1–30.9%/고속60.4–62.2%다.
E의 R20 budget .34306·비율은 저속10%/중속10.65–10.86%/고속21.50–22.15%로 저속3명은 하한에 도달했다. 하한이 추가 보정을 제한하지만 정확도 차이의 인과는 이 실험만으로 확정하지 않는다.
평균 큐0.000039–0.000119Jobs/최대1–3Jobs·Server idle99.41–99.64%로 서버 지속 혼잡 조건이 아니다. 현재 결과는 주로 네트워크 병목에서의 절충이며 연산+통신 이중병목 해결의 증거가 아니다.

### 검증·원시 및 그래프

140R/33,600Jobs/420만원본visits, 모든 조건4800Client/ServerSteps다. 완전수신 대기큐 재적분, entropy/Controller/선택labels·실shape·bytes·version·연산/통신/집계 누적시간 감사가 PASS했다. 보고 시점 그림82PNG/PDF SHA와 source132/input6·기존4894 및 legacy 모델 보존을 재확인했다. 추가GPU 학습·평가·재개는 하지 않았다.

- [보고시점 독립 요약·그림/보존 검증](../../../src/results/20261118_adaptive_sd_network/result_review_20261119.json)
- [전체 7조건 원시 감사](../../../src/results/20261118_adaptive_sd_network/main/audit_ABCDEFG.json)
- [완료 검증](../../../src/results/20261118_adaptive_sd_network/completion_review.json)
- [정확도·전송량·시간 CSV](../../../src/results/20261118_adaptive_sd_network/main/comparison/experiment_summary.csv)
- [TTA CSV](../../../src/results/20261118_adaptive_sd_network/main/comparison/tta.csv)
- 합본 라운드–정확도: [PNG](../../../src/results/20261118_adaptive_sd_network/main/comparison/plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/comparison/plots/accuracy_vs_round.pdf)
- 합본 가상시간–정확도: [PNG](../../../src/results/20261118_adaptive_sd_network/main/comparison/plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/comparison/plots/accuracy_vs_time.pdf)

각 실행 표준4그림은 원시 보존용이며 정확도 비교는 위 합본을 사용한다. 같은 새 환경의 SplitFedV2/NA-SFLv6/FedOptima/PiPAR 학습 결과는 없으므로 과거 다른 환경 결과를 섞지 않았다.

| 실행 | 라운드–정확도 | 시간–정확도 | 대표 round timeline | 최대 대기큐 snapshot |
|---|---|---|---|---|
| A | [PNG](../../../src/results/20261118_adaptive_sd_network/main/A/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/A/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/A/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/A/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/A/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/A/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/A/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/A/standard_plots/maximum_queue_snapshot.pdf) |
| B | [PNG](../../../src/results/20261118_adaptive_sd_network/main/B/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/B/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/B/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/B/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/B/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/B/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/B/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/B/standard_plots/maximum_queue_snapshot.pdf) |
| C | [PNG](../../../src/results/20261118_adaptive_sd_network/main/C/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/C/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/C/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/C/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/C/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/C/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/C/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/C/standard_plots/maximum_queue_snapshot.pdf) |
| D | [PNG](../../../src/results/20261118_adaptive_sd_network/main/D/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/D/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/D/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/D/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/D/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/D/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/D/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/D/standard_plots/maximum_queue_snapshot.pdf) |
| E | [PNG](../../../src/results/20261118_adaptive_sd_network/main/E/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/E/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/E/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/E/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/E/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/E/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/E/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/E/standard_plots/maximum_queue_snapshot.pdf) |
| F | [PNG](../../../src/results/20261118_adaptive_sd_network/main/F/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/F/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/F/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/F/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/F/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/F/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/F/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/F/standard_plots/maximum_queue_snapshot.pdf) |
| G | [PNG](../../../src/results/20261118_adaptive_sd_network/main/G/standard_plots/accuracy_vs_round.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/G/standard_plots/accuracy_vs_round.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/G/standard_plots/accuracy_vs_time.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/G/standard_plots/accuracy_vs_time.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/G/standard_plots/representative_round_timeline.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/G/standard_plots/representative_round_timeline.pdf) | [PNG](../../../src/results/20261118_adaptive_sd_network/main/G/standard_plots/maximum_queue_snapshot.png) · [PDF](../../../src/results/20261118_adaptive_sd_network/main/G/standard_plots/maximum_queue_snapshot.pdf) |

아래는 초기 설계·실행 시작 기록이다.


사용자의 새 네트워크 설정과 UL·DL 매 라운드 독립 추출 확정에 따라 기존
[Adaptive SD v1 구현·Smoke](../01-adaptive-sd-v1/README.md)의 별도 사본으로 실행한다.
기존 VGG5 네트워크 이질성 환경, PipeSFL 환경, Phase2.5 OFF 결과는 변경하지 않는다.

## 조건

| 항목 | 설정 |
|---|---|
| 데이터·모델 | CIFAR10, CIFAR-stem ResNet18, cut2, SD `[B,128,16,16]` |
| Client·분할 | 10명×3,000장, balanced Dirichlet α=0.1, seed42 |
| 배치·학습 | B128/마지막56, 각24jobs/R, Adam .001/wd .0005, 기존 v1과 동일 |
| Client0–2 | UL Uniform[9,11], DL Uniform[9,11] Mbps |
| Client3–6 | UL Uniform[45,55], DL Uniform[45,55] Mbps |
| Client7–9 | UL Uniform[90,110], DL Uniform[90,110] Mbps |
| 네트워크 추출 | Client·방향·round별 독립 추출, round 내 고정, 모든 방법 공통20R trace |
| 링크 | Client마다 독립 UL/DL, 공유 대역폭 제한 없음, 추가 RTT/전파·loss·jitter0 |
| 연산 | **모든 Client1.5 TFLOPS**, Server20 TFLOPS 유지; 동일 연산은 Client 간 동일로 해석한 가정 |
| 실행 | 물리GPU0 A5000에서 실제CUDA 학습, 가상 FLOPs/FLOPS·bytes/Mbps 시계 |
| 범위 | A–G 각각 fresh20R, seed42; 사전 각3R×2배치/client Smoke |
| 종료 | 정확히20R, checkpoint/재개 미지원, 오류 시 후속 차단, 완료 후 추가 실험 없음 |

A Full SD, B 고정20% Mix80, C 시간균형만, D Global budget만,
E 시간균형+Global budget Mix80, F E의 Entropy-only, G E의 Random-only다.
R1은 전원Full warm-up, a는 이전 완료 round의 시간으로만 갱신,
b는 R3부터 이전 round의 전체 원본 SD entropy 통계로 갱신한다.
Auxiliary는 Client마다 독립 Residual B/Adam이며 detach, 전체 원본 SD로 학습한다.
Client backbone에는 선택 SD의 실제 Server gradient만 적용한다.

## 시간 정의와 한계

GPU wall은 가상 시계에 더하지 않는다. 8192·sleep·A5000 실측 정규화를 사용하지 않는다.
`config.json` 최상위의 native `network`·`compute_model`은 물리 pacing을 끄기 위해 null이며,
실제 가상 조건은 `adaptive_sd.system`과 매 round `resolved_system.json`에 기록한다.
SD와 label upload, 실제 선택 m의 Server forward/backward+Adam, gradient download,
원본 B의 Client forward/backward+Adam 및 전체 B의 Aux 비용을 계산한다.
각 Client 한 outstanding job, 완전 수신 시 Server FCFS에 도착한다.
Aux 비용은 upload 전에 직렬로 부과하는 기존 어댑터 가정이며 실제 wall overlap을 재현하지 않는다.
MAC2, backward2×forward, Adam14/parameter의 근사이고, CE·선택·CPU 준비·복사 등은 모델링하지 않는다.

라운드 주 시간은 마지막 Client 완료까지+Client model UL+Server FedAvg+model DL이다.
모델 교환은 독립 링크의 최장 소요시간, SD/gradient는 Client별 해당 round의 UL/DL을 사용한다.
Test·출력 시간은 제외하고 실제 wall은 별도 보존한다.
큐는 SD 완전수신→서비스 시작 대기만 센다. 처리중·전송중은 제외한다.
시간균형 피드백에는 큐 대기가 포함되고, queue-free 값은 진단용이다.

학습 결과가 나오기 전 효능·수렴·TTA 우세를 주장하지 않는다.
20R·단일 seed의 한계를 유지한다. 기존 OFF 결과와 가상 TTA로 비교하지 않는다.
30/40/45% TTA 임계값은 기존 v1 사전 설정을 유지하며 미달은 not_reached다.

## 실행·검증·출력

권위 상태: [status.json](../../../src/results/20261118_adaptive_sd_network/status.json).
[동결 정책](../../../src/results/20261118_adaptive_sd_network/inputs/policy.json),
[시스템·20R 네트워크 trace](../../../src/results/20261118_adaptive_sd_network/inputs/system.json),
[준비 manifest](../../../src/results/20261118_adaptive_sd_network/preparation.json).

**2026-11-18 23:31:35 KST 본학습 시작 확인:** 관리자1829416/main A child1829640으로
fresh20R를 시작했다. 현재 A 진행, B–G 대기이며 전체 완료가 아니다.
첫 본학습 round의 30,000원본visits·240Client/ServerSteps·Test14.33%,
가상 학습+FedAvg+모델교환668.630578초/실제 학습56.317897초를 확인했다.
이는 R1 중간 진행 수치이며 최종 성능이 아니다.
CPU34 제어, A–G 각3R×2배치/client의 실제GPU0 가상시계 Smoke,
21R/420Jobs/53,760원본visits/47,368Server샘플,
공통 초기모델·분할·증강입력·round 네트워크 trace·R1 정확도/시간,
원시 entropy 최대오차3.82e-7·Controller 인과성·전송/서비스/연산·누적시간·큐 및
각4그림+합본13종 총82 PNG/PDF SHA가 통과했다.
[Smoke 검증](../../../src/results/20261118_adaptive_sd_network/smoke_verified.json),
[7조건 공통 감사](../../../src/results/20261118_adaptive_sd_network/smoke/audit_ABCDEFG.json),
[본학습 시작 기록](../../../src/results/20261118_adaptive_sd_network/main_A_launch.json).
학습/Controller/선택 등 기존123파일은 동일하며 train.py와 report.py만 확장했다.

새source132/input6, 기존4,894파일 및 legacy/model registry를 SHA로 보호한다.
기존 source125를 재사용하며 학습 train.py는 round별 시스템 해석과 동일 시스템의 FedAvg 적용만 확장했다.
Controller/selection/Client/Server/옵티마이저 코드는 기존 검증본과 동일하다.
기존 실제CUDA14 수치 검증을 재사용하고, 새 CPU34 제어→새 실제 가상 시스템7조건 Smoke→
독립 audit를 통과해야 본학습을 진행한다.

Audit는 원본 방문 entropy 재계산, Controller plan 재생, 초기모델·분할·증강입력 공통성,
실제 indices·labels·Server shape·bytes·version, 전송/서비스/연산 소요,
같은 round 링크의 모델 UL/DL, 누적 시간, 시간가중 큐를 재계산한다.
각 실행의 standard4 PNG/PDF SHA 및 합본13진단 PNG/PDF도 검증한다.

- [관리자](../../../src/results/20261118_adaptive_sd_network/source/adaptive_network/launch.py)
- [학습 사본](../../../src/results/20261118_adaptive_sd_network/source/adaptive_sd/train.py)
- [네트워크 trace 생성](../../../src/results/20261118_adaptive_sd_network/source/adaptive_network/network.py)
- [독립 audit](../../../src/results/20261118_adaptive_sd_network/source/adaptive_network/audit.py)
- [본학습 출력 폴더](../../../src/results/20261118_adaptive_sd_network/main)
- [Smoke 출력 폴더](../../../src/results/20261118_adaptive_sd_network/smoke)

각 `main/A`–`main/G`에 원시jobs/실제Server입력/round시스템/Aux logits/Controller/전송량/정확도를 저장한다.
각 `standard_plots/`는 `accuracy_vs_round`, `accuracy_vs_time`,
`representative_round_timeline`, `maximum_queue_snapshot` PNG/PDF와 manifest를 생성한다.
최종 `main/comparison/`에는 A–G 합본 정확도·시간·TTA·비율·완료시간·budget·payload·Serveridle/queue 등을 생성한다.
