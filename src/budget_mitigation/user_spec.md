# NA-SFL | C·D Budget 결합 및 Straggler Mitigation 실험 명세서

**실험 목적:** Network-Aware SD Budget Control과 Learning-Aware SD Budget Control의 개별 효과를 분석하고, 저속 Client의 SD 전송량 감소 및 중·고속 Client의 유휴시간 활용을 통해 Time-to-Accuracy(TTA)를 개선할 수 있는지 검증한다.

**실험 상태:** 신규 알고리즘 확정 전 탐색 실험

---

# 1. 연구 배경 및 문제 정의

## 1.1 기존 알고리즘

현재 NA-SFL은 두 가지 SD Budget Controller를 사용한다.

**C — Time-Aware Budget Controller**

- Client별 완료시간을 기반으로 SD 전송 비율을 결정한다.
- Network Heterogeneity로 인해 발생하는 Straggler를 완화하는 것이 목적이다.
- 기존 구현의 C 갱신 규칙을 유지한다.
- 현재 C는 감소 중심의 Controller이며, 양방향 제어로 수정하지 않는다.

**D1 — Learning-Aware Budget Controller**

- Client별 Auxiliary Classifier의 Prediction Entropy를 활용한다.
- 정규화된 Entropy가 고정 Threshold 0.5를 초과하는 샘플의 비율을 이용해 Client별 SD 예산을 결정한다.
- 기본 추가 예산은 0.2이다.
- 기존 D1의 EMA, 변화량 제한 및 예산 범위를 유지한다.

기존 결합 방식은 다음과 같다.

[
r_i^{(t)}=\max(c_i^{(t)},d_i^{(t)})
]

여기서 (r_i^{(t)})는 Client (i)가 Round (t)에 전송하는 최종 SD 비율이다.

## 1.2 기존 실험 결과

Seed 42, 100 Rounds에서 MAX(C,D1)의 결과는 다음과 같다.

| 지표                           |       결과 |
| ---------------------------- | -------: |
| Final Accuracy               |   66.02% |
| Best Accuracy                |   74.67% |
| Last 10R Average Accuracy    |  69.772% |
| Cumulative SD                | 137.07GB |
| Simulated Training Time      |  17,701초 |
| Last 20R Average Round Time  |  141.64초 |
| Last 20R Average Client Idle |   80.23초 |
| Last 20R Idle Ratio          |   56.64% |

특히 100라운드 모두 저속 Client 0, 1, 2 중 하나가 마지막으로 완료되었다.

후반 20라운드 평균은 다음과 같다.

| Network Tier    | Completion Time | Synchronization Idle |
| --------------- | --------------: | -------------------: |
| Slow (10Mbps)   |         136.66초 |                4.98초 |
| Medium (50Mbps) |          35.61초 |              106.03초 |
| Fast (100Mbps)  |          20.56초 |              121.08초 |

저속 Client의 C Budget은 10%까지 감소했지만 D1 Budget이 약 20%였으므로 MAX 결과는 약 20%로 유지되었다.

따라서 MAX(C,D1)은 Learning-Aware Budget을 보존했지만, Straggler Mitigation에는 한계가 있다.

## 1.3 이번 실험의 핵심 연구 질문

**RQ1.** C Only와 D1 Only는 각각 라운드 시간과 학습 성능에 어떤 영향을 미치는가?

**RQ2.** MAX(C,D1)의 저속 Client 전송 비율을 추가로 낮추면 Straggler를 얼마나 줄일 수 있는가?

**RQ3.** 저속 Client의 전송량 감소로 발생한 학습 성능 손실을 중·고속 Client의 추가 SD 학습으로 완화할 수 있는가?

**RQ4.** Client별 SD Budget 재배분이 실제 TTA 개선으로 연결되는가?

---

# 2. 공통 실험 환경

기존 NA-SFL 실험 환경을 유지한다.

| 항목                        | 설정                                  |
| ------------------------- | ----------------------------------- |
| Dataset                   | CIFAR-10                            |
| Clients                   | 10                                  |
| Data per Client           | 3,000 Samples                       |
| Data Distribution         | Capacity-balanced Dirichlet Non-IID |
| Dirichlet Alpha           | 0.1                                 |
| Model                     | ResNet-18, CIFAR Stem               |
| Cut Layer                 | Cut 2                               |
| SD Shape                  | [B, 128, 16, 16]                    |
| Local Epoch               | 1                                   |
| Local Batch Size          | 128, 마지막 Batch 56                   |
| Client Computing Capacity | Homogeneous                         |
| Server                    | Single Shared Server                |
| Server Scheduling         | FCFS                                |
| Client Aggregation        | 기존 FedAvg                           |
| Auxiliary Aggregation     | 없음                                  |
| SD Selection              | Mix80                               |
| Initial Warm-up           | Round 1–2 Full SD                   |
| Rounds                    | 100                                 |
| Primary Seed              | 42                                  |
| Validation Seeds          | 42, 43, 44                          |

네트워크 설정:

| Client ID | Bandwidth Tier |
| --------- | -------------- |
| 0–2       | 10Mbps         |
| 3–6       | 50Mbps         |
| 7–9       | 100Mbps        |

각 Client의 기준 대역폭에는 기존 설정과 동일하게 ±10% 변동을 적용한다.

Client별 독립적인 Upload/Download Link와 기존 Network Trace 생성 방식을 유지한다.

**중요:** 같은 Seed에서는 모든 실험이 동일한 데이터 분할, 초기 모델 가중치, 네트워크 변동 시퀀스를 사용해야 한다. 실험군별 Random Sampling을 위한 RNG는 별도로 관리해 실행 순서가 네트워크나 데이터 분할을 바꾸지 않도록 한다.

---

# 3. 변경하지 않을 학습 구조

이번 실험은 최종 SD Budget Control의 효과를 분석하는 것이 목적이다.

따라서 다음 요소를 변경하지 않는다.

1. Client Backbone 구조와 Optimizer
2. Server Model 구조와 Optimizer
3. Cut Layer
4. Local Epoch 및 Local Batch Size
5. Auxiliary Network 구조
6. Auxiliary Loss 및 Update 규칙
7. Mix80 Selection
8. Server FCFS Scheduling
9. Client FedAvg
10. Network Simulation 및 가상시간 계산 방식

## 3.1 Auxiliary Network 동작

전체 Local Batch에 대해 Client Backbone이 SD를 생성한다.

Auxiliary Classifier는 Detach된 SD를 입력받아 전체 Batch의 CE Loss로 학습한다.

Auxiliary Gradient는 Client Backbone에 전달하지 않는다.

Auxiliary Model은 Client별 로컬 상태로 유지하며 FedAvg하지 않는다.

## 3.2 SD Selection

최종 Budget (r_i^{(t)})가 결정되면 기존 Mix80을 적용한다.

- 선택 예산의 80%: Entropy가 높은 SD
- 선택 예산의 20%: Uniform Random SD
- 선택된 SD는 동일한 Server CE Loss로 처리
- 기존 Server-to-Client Gradient Backpropagation 유지

추가 학습 실험에서도 이 규칙을 유지한다.

---

# 4. Experiment 0 — 기본 Controller 비교

## 목적

C와 D1의 독립적인 효과를 확인하고, MAX 결합이 실제로 어느 정도의 이점을 제공하는지 평가한다.

## 실험군

| ID | Method      | Final SD Budget     |
| -- | ----------- | ------------------- |
| B0 | Full SD SFL | (r_i=1)             |
| B1 | C Only      | (r_i=c_i)           |
| B2 | D1 Only     | (r_i=d_i)           |
| B3 | MAX(C,D1)   | (r_i=\max(c_i,d_i)) |

모든 방법은 Round 1–2에서 Full SD를 전송한다.

Round 3부터 각 Controller의 기존 정책을 적용한다.

### B1 — C Only

- 기존 Time-Aware C 사용
- D1은 최종 Budget에 반영하지 않음
- 기존 C 갱신식 및 제한 조건 유지

### B2 — D1 Only

- 기존 Per-Client Fixed Threshold D1 사용
- C는 최종 Budget에 반영하지 않음
- Threshold 0.5, 추가 예산 0.2
- EMA 0.3, 라운드당 최대 변화량 0.1
- Budget 범위 0.2\~1.0

### B3 — MAX(C,D1)

기존 실험 결과를 그대로 사용한다(따로 실험 X)

[
r_i=\max(c_i,d_i)
]

Controller 업데이트에 사용하는 관측 완료시간 및 Auxiliary Entropy는 해당 실험군에서 실제로 실행된 학습 결과를 사용한다.

**주의:** C Only 및 D1 Only의 결과를 MAX 실행 로그에서 추출해 대체하지 않는다. 각각 독립적으로 학습을 실행해야 한다.

---

# 5. Experiment 1 — Slow Client Budget Cap Sweep

## 목적

MAX(C,D1)에서 저속 Client가 D1의 최소 예산 때문에 Straggler로 남는 문제를 분석한다.

저속 Client의 전송 비율을 단계적으로 감소시켜 Round Time과 학습 성능의 Trade-off를 측정한다.

## 실험군

| ID   | Slow Client Cap | Medium/Fast |
| ---- | --------------: | ----------- |
| E1-0 |              없음 | MAX(C,D1)   |
| E1-1 |             15% | MAX(C,D1)   |
| E1-2 |           10.0% | MAX(C,D1)   |
|      |                 |             |
|      |                 |             |

Slow Clients는 현재 실험 환경에서 Client 0, 1, 2로 지정한다.

Round 1–2의 Full SD Warm-up에는 Cap을 적용하지 않는다.

Round 3부터 다음 규칙을 적용한다.

[
r_i^{(t)}=
\begin{cases}
\min(\max(c_i^{(t)},d_i^{(t)}),r\_{\mathrm{cap}}),
&i\in{0,1,2}\\
\max(c_i^{(t)},d_i^{(t)}),
&\mathrm{otherwise}
\end{cases}
]

Cap 실험에서는 최종 SD 전송 비율의 하한을 0.1로 유지한다. D1 Controller 내부의 최소 예산 0.2는 변경하지 않는다.

**주의:** 이 실험은 네트워크가 느린 Client를 사전에 지정한 Diagnostic Experiment다. 최종 제안 알고리즘에서 Client ID에 의존하는 정책을 사용한다는 의미가 아니다.

### 주요 분석

1. Slow Client의 SD Upload Time 감소
2. Slow Client의 Gradient Download Time 감소
3. 전체 Round Time 감소
4. Medium/Fast Client의 Synchronization Idle 감소
5. Accuracy 및 TTA 변화
6. Class별 Accuracy 및 Client별 학습 기여 변화

단순 Final Accuracy뿐 아니라 동일한 목표 정확도에 도달하는 Simulated Time을 비교한다.

### 판단 기준

- Cap을 낮출수록 Round Time이 실제로 감소하는가?
- 20%에서 15% 또는 10%로 감소했을 때 정확도 저하가 발생하는가?
- Round Time 감소에 비해 수렴 라운드 수가 얼마나 증가하는가?
- TTA 관점에서 적절한 Cap이 존재하는가?

가장 빠른 100R 완료시간이 아니라 목표 정확도 도달시간을 우선한다.

---

# 6. Experiment 2 — Slack-Based Additional SD Feasibility

## 목적

Slow Client의 SD 감소로 생길 수 있는 학습 성능 손실을 Medium/Fast Client의 추가 SD 학습으로 보완할 수 있는지 확인한다.

Experiment 1에서 유망한 Slow Client Cap을 선정한 뒤 실행한다.

초기 기본 Cap 후보는 15%로 설정하되, E1 결과에 따라 변경할 수 있다. 선택된 Cap과 선정 근거를 로그 및 결과 요약에 명시한다.

## 실험군

| ID   | Slow Client | Medium/Fast Client |
| ---- | ----------- | ------------------ |
| E2-0 | 선택된 Cap     | MAX 유지             |
| E2-1 | 선택된 Cap     | MAX + 10%p         |
| E2-2 | 선택된 Cap     | MAX + 20%p         |
| E2-3 | 선택된 Cap     | 최대 100%            |

Medium/Fast는 Client 3–9로 지정한다.

Round 1–2에서는 모든 Client가 Full SD를 전송한다.

Round 3부터 다음 예산을 적용한다.

저속 Client:

[
r_i=\min(\max(c_i,d_i),r\_{\mathrm{cap}})
]

중·고속 Client:

[
r_i=\min(1,\max(c_i,d_i)+\Delta)
]

여기서 (\Delta)는 0, 0.1, 0.2 중 하나이며 E2-3에서는 최대 1.0까지 허용한다.

## 추가 SD 학습 방식

추가 SD는 동일 Batch의 선택 예산을 확대하는 방식으로 구현한다.

- 기존 Local Batch 전체는 그대로 처리한다.
- 추가 예산에 따라 선택되는 SD 수가 증가한다.
- 최종 선택 집합에는 같은 Batch의 SD가 중복되지 않아야 한다.
- 최종 선택 집합에 기존 Mix80 규칙을 적용한다.
- Server Forward/Backward 및 Gradient 반환은 기존 방식 유지
- Batch당 Server Update 횟수와 Loss 정규화 방식은 기존 구현 유지

**중요:** 추가 예산이 정해졌다고 이전에 완료한 Batch의 SD를 새로운 Server Update로 재전송하지 않는다. 이번 E2는 각 Batch에서 최종 선택 SD 수만 늘리는 실험으로 정의한다.

따라서 E2는 추가 Update 횟수의 효과가 아니라 서버에 전달하는 SD 샘플 수 증가의 효과를 측정한다.

## 주요 분석

- E1 대비 Accuracy 회복량
- Round Time 증가량
- 추가 SD 전송량
- Client별 Completion Time
- Server Queue 변화
- Network Tier별 학습 샘플 기여량
- TTA 개선 여부

**주의:** E2는 실제 Idle 기반 자동 할당 알고리즘이 아니다. 추가 SD가 유휴시간에 들어갈 여지가 있는지를 검증하는 탐색 실험이다.

추가 예산을 배정한 뒤에는 FCFS Simulation으로 실제 Round Time을 다시 계산해야 한다.

---

# 7. Experiment 3 — Adaptive C+D Budget Allocation

## 목적

Experiment 1과 2에서 관찰한 Trade-off를 기반으로, 고정된 Slow Client ID 또는 수동 Cap 없이 Client별 SD 예산을 자동으로 조절하는 알고리즘을 설계하고 평가한다.

이 단계는 E1·E2 분석 이후 수행한다.

## 기본 설계 방향

C와 D1의 기존 출력을 유지한다.

[
c_i^{(t)}=\text{Time-Aware Proposal}
]

[
d_i^{(t)}=\text{Learning-Aware Proposal}
]

그리고 Client의 시간적 상태를 활용해 최종 예산을 결정한다.

f(c_i^{(t)},d_i^{(t)},s_i^{(t)})
]

여기서 (s_i^{(t)})는 Client별 시간 여유 또는 예상 지연을 나타낸다.

### 원하는 동작

**Straggler Client**

- 완료시간이 긴 Client는 C의 시간 예산을 상대적으로 더 반영
- 필요할 경우 D1보다 적은 SD 전송 허용
- 단, 과도한 학습 성능 저하를 제한할 장치 필요

**Slack Client**

- 완료시간이 짧은 Client는 D1 이상의 SD 전송 허용
- 단, 추가 SD로 전체 Round Time이 크게 증가하지 않아야 함

### 설계 제약

- Client ID에 의존하지 않을 것
- 완료시간 측정 및 네트워크 정보를 활용할 것
- 미래 Round의 실제 완료시간을 미리 사용하지 않을 것
- Controller의 피드백은 직전까지 관측된 정보만 사용할 것
- D1의 학습 관련 신호를 무시하지 않을 것
- 기존 Mix80 및 학습 파이프라인 유지
- 최종 Budget은 유효 범위 내에서 결정할 것

**현 단계에서는 E3의 최종 수식을 임의로 확정하거나 구현하지 않는다.** E1·E2 결과를 통해 감소·증가 예산의 효과가 확인된 이후 알고리즘을 결정한다.

---

# 8. 실험 결과 로깅

모든 실험에서 Round별, Client별 상세 로그를 저장한다.

## 8.1 Round-Level Metrics

- Round Index
- Test Accuracy
- Test Loss
- Round Simulated Time
- Cumulative Simulated Time
- Total SD Upload Bytes
- Total Gradient Download Bytes
- Cumulative SD Upload Bytes
- Max Client Completion Time
- Min Client Completion Time
- Mean Client Completion Time
- Mean Synchronization Idle
- Synchronization Idle Ratio
- Server Queue Time
- Server Busy/Idle Time

## 8.2 Client-Level Metrics

각 Round의 각 Client에 대해 다음을 저장한다.

- Client ID
- Network Tier
- Actual UL/DL Bandwidth
- C Proposed Budget
- D1 Proposed Budget
- MAX Budget
- Applied Budget
- Applied Cap
- Applied Extra Budget
- Actual Selected SD Count
- Actual Visited Sample Count
- Client Compute Time
- SD Upload Time
- Server Queue Time
- Server Service Time
- Gradient Download Time
- Client Completion Time
- End Synchronization Idle Time
- Auxiliary Mean Entropy
- D1 Threshold
- D1 Raw Budget

C와 D1이 실제 최종 Budget에 미친 영향을 확인할 수 있도록, 최종 Budget을 결정하는 Controller 및 Cap/Extra 조정 내역도 저장한다.

## 8.3 Batch-Level Budget 검증

기존 구현과 동일하게 Batch별 선택 수는 다음 규칙으로 계산한다.

[
m\_{i,b}=\lceil B\_{i,b}r_i\rceil
]

여기서 (B\_{i,b})는 해당 Batch의 실제 샘플 수다.

마지막 Batch가 56개이므로, 전체 Dataset에 Budget을 한 번 곱한 수와 실제 전송 수가 다를 수 있다.

정확한 비교를 위해 실제 선택 샘플 수와 전송 Byte를 기준으로 기록한다.

**MAX에서 실제 전송량은 Client별 MAX를 적용한 후 합산해야 한다.** C 전체 전송량과 D 전체 전송량 중 큰 값을 사용하는 방식으로 계산하면 안 된다.

---

# 9. 평가 지표

## 9.1 Time-to-Accuracy

핵심 평가 지표는 다음과 같다.

[
TTA(a)=
\min\left{
T_t\mid Accuracy_t\geq a
\right}
]

목표 정확도는 50%, 60%, 65%, 70%를 사용한다.

해당 정확도에 도달하지 못한 방법은 **Not Reached**로 표시한다.

정확도 변동성이 크므로 연속 3라운드 이상 목표 정확도를 유지하는 Stable TTA도 별도로 측정한다.

Stable TTA는 연속 구간의 첫 도달 시점까지의 누적시간으로 정의하고, 사용한 정의를 모든 실험에 동일하게 적용한다.

## 9.2 Accuracy

- Final Accuracy
- Best Accuracy
- Last 10R Average Accuracy
- Last 20R Average Accuracy
- Accuracy vs. Round
- Accuracy vs. Simulated Time

## 9.3 Straggler Mitigation

- Average Round Time
- Max–Min Completion Time Gap
- Client별 Synchronization Idle
- Idle Ratio
- Straggler Client Frequency
- Network Tier별 Completion Time
- Completion Time Max/Median Ratio

## 9.4 Communication

- Round별 SD Upload
- Round별 Gradient Download
- Cumulative SD Upload
- Network Tier별 SD 전송 비율
- Client별 SD 전송 기여도

---

# 10. 필수 결과 그래프

최소한 다음 그래프를 생성한다.

**Figure 1. Accuracy vs. Simulated Time**

모든 Baseline 및 실험군의 학습 효율 비교.

**Figure 2. Accuracy vs. Round**

전송량 조절에 따른 수렴 속도 비교.

**Figure 3. Round Time vs. Round**

Straggler 완화에 따른 라운드 완료시간 변화.

**Figure 4. Client Completion Time by Network Tier**

Slow/Medium/Fast 그룹별 완료시간 비교.

**Figure 5. Synchronization Idle Ratio vs. Round**

유휴시간 감소 효과 분석.

**Figure 6. Actual SD Transmission vs. Round**

라운드별 전송량 및 누적 전송량 비교.

**Figure 7. Client Budget Heatmap**

Client별·라운드별 최종 SD 전송 비율 시각화.

**Figure 8. Accuracy–Time Trade-off**

목표 정확도별 TTA를 표 또는 막대그래프로 비교.

E2에서는 추가로 Extra Budget에 따른 Accuracy 회복량 및 Round Time 변화를 분석한다.

---

# 11. 실행 단계

## Phase A — Baseline

먼저 다음 네 방법을 Seed 42, 100R로 실행한다.

- B0: Full SD
- B1: C Only
- B2: D1 Only
- B3: MAX(C,D1)

기존 결과를 재사용할 경우 모델 설정, 데이터 분할, Network Trace, 시간 계산 규칙이 동일한지 확인한다.

## Phase B — Slow Cap Sweep

E1-0\~E1-2를 Seed 42, 100R로 실행한다.

가장 중요한 것은 Cap에 따른 Straggler 개선량과 Accuracy 감소량이다.

후보 Cap을 선정할 때는 정확도와 Round Time을 별도로 보지 말고 TTA를 함께 고려한다.

## Phase C — Additional SD Sweep

Phase B에서 유망한 Cap 하나를 선정한다.

E2-0\~E2-3을 Seed 42, 100R로 실행한다.

추가 SD 전송이 실제 Accuracy 및 TTA 개선으로 연결되는지 확인한다.

---

# 12. 구현 시 주의사항

1. 기존 C 및 D1의 내부 수식을 변경하지 않는다.
2. MAX(C,D1)의 동작을 변경하지 않는다.
3. Budget 결합 및 Cap/Extra 조정 부분만 실험군별로 분리한다.
4. Round 1–2 Full SD Warm-up을 유지한다.
5. C 및 D1 Controller 상태는 매 실험 실행마다 독립적으로 초기화한다.
6. 모든 Controller 갱신은 해당 실험에서 관측한 값으로 수행한다.
7. 학습 데이터 분할, Network Trace, 초기 Model State를 통제한다.
8. Auxiliary Model은 로컬 유지, FedAvg하지 않는다.
9. Auxiliary Loss를 Backbone에 역전파하지 않는다.
10. Server CE 및 Gradient 반환 구조를 변경하지 않는다.
11. 추가 SD로 인해 Server Queue와 Round Time이 어떻게 변하는지 반드시 기록한다.
12. E1·E2에서는 Client ID를 이용한 정책이 진단 목적임을 명시한다.
13. 가상시간과 실제 GPU Wall-clock Time을 혼동하지 않는다.
14. Aggregation 및 Model Exchange를 기존 가상시간 계산에 포함했다면 동일하게 유지한다. Client Time Composition 그래프에서만 제외한 값을 전체 Round Time으로 대체하지 않는다.
15. 기존 구현에 없는 최적화 기법이나 새로운 Gradient Weighting을 임의로 추가하지 않는다.

---

# 13. 완료 기준

모든 실험이 완료되면 다음 질문에 답할 수 있어야 한다.

**Q1. C Only와 D1 Only 중 실제 TTA에 더 유리한 방법은 무엇인가?**

**Q2. MAX(C,D1)은 두 Controller를 결합함으로써 어떤 이득과 한계를 갖는가?**

**Q3. Slow Client의 SD 전송 비율을 20% 이하로 제한하면 Straggler가 얼마나 완화되는가?**

**Q4. 이때 발생하는 학습 성능 손실은 어느 정도인가?**

**Q5. Medium/Fast Client의 추가 SD 전송은 그 손실을 보완하는가?**

**Q6. 추가 SD 전송을 포함해도 전체 Round Time과 TTA가 개선되는가?**

**Q7. 최종적으로 Client별 학습 필요량과 네트워크 상태를 함께 고려하는 Adaptive Budget Controller가 필요한가?**

최종 산출물은 실험별 Accuracy–Time Curve, TTA 비교표, Client별 Budget/Completion Time 분석, Straggler 분석 및 결론으로 구성한다.

---

# 14. 최종 목표

본 실험은 새로운 Controller를 즉시 확정하기 위한 것이 아니다.

**C와 D1의 개별 효과를 분리해 검증하고, Straggler를 줄이기 위한 SD Budget 감소가 학습 성능에 미치는 영향 및 유휴시간 활용 가능성을 실험적으로 파악하는 것이 목적이다.**

이를 통해 최종적으로 다음을 만족하는 Network-Aware and Learning-Aware SD Budget Allocation 방법을 설계한다.

[
\boxed{
\min\ TTA
\quad\text{while mitigating stragglers and preserving learning performance}
}
]

**우선 실행 범위: B0\~B3 + E1-0\~E1-4.**

E2는 E1 결과 분석 후 실행하고, E3의 최종 알고리즘 설계는 E1·E2 결과가 확보된 이후 수행한다.
