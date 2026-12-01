# NA-SFL Adaptive SD Transmission — Codex 구현 명세서

**Version:** Initial Implementation v1.0  
**기반:** NA-SFL v6 + Phase 2 / Phase 2.5 Selective SD  
**연구 목적:** Heterogeneity-Aware Training Acceleration  
**구현 방식:** Heuristic-Based Adaptive SD Budget Control

---

## 1. 연구 배경 및 최종 목표

### 1.1 연구 배경

Split Federated Learning(SFL)에서는 각 Client가 Client-side Model을 통해 Smashed Data(SD)를 생성하고 Server에 전송한다.

Server는 전달받은 SD를 이용해 Forward/Backward를 수행한 후, SD Gradient를 Client에 반환한다.

이 과정에서 Client별 Upload/Download Bandwidth와 Computing Capability가 서로 다르면, 동일한 SD 전송량을 사용하더라도 Client별 학습 완료시간에 차이가 발생한다.

동기식 SFL에서는 모든 Client의 학습이 완료되어야 다음 라운드로 진행할 수 있으므로, 늦게 종료하는 Client가 전체 Round Time을 증가시킬 수 있다.

따라서 본 연구에서는 다음 두 단계의 Training Acceleration을 달성하고자 한다.

**Stage 1 — Network-Aware Time Balancing**

Client별 시스템 성능 차이를 고려하여 SD 전송 비율을 조절함으로써 Client 간 Round Completion Time의 불균형을 완화한다.

**Stage 2 — Learning-State-Aware Progressive SD Reduction**

학습이 진행되면서 Auxiliary Classifier가 관측한 불확실성 정보를 기반으로 전체 SD 전송 예산을 감소시켜 추가적인 학습시간 단축을 추구한다.

이 과정에서 Entropy-Based SD Selection을 통해 SD 감소에 따른 학습 성능 저하를 완화한다.

최종 연구 목표는 다음과 같다.

> **Client별 시스템 이질성을 고려한 SD 전송량 조절과 Learning-State-Based SD Reduction을 통해, 학습 정확도를 최대한 유지하면서 Time-to-Accuracy(TTA)를 단축한다.**

이번 구현의 목적은 위 가설을 검증할 수 있는 프레임워크를 만드는 것이며, TTA 개선이 이미 입증된 것으로 가정하지 않는다.

---

## 2. 기존 코드 및 학습 구조 유지

새로운 학습 프레임워크를 처음부터 구현하지 않는다.

기존 NA-SFL v6 및 Phase 2.5 Selective SD 코드를 우선 분석하고, 학습 동작을 최대한 유지하면서 Adaptive SD Budget Controller를 추가한다.

### 2.1 기존 실험 환경

| 항목 | 설정 |
|---|---|
| Dataset | CIFAR-10 |
| Model | CIFAR 3×3 stem ResNet18 |
| Cut Layer | 2 |
| SD Shape | [B, 128, 16, 16] |
| Clients | 10 |
| Client별 Dataset | 3,000 samples |
| Data Partition | Capacity-balanced Dirichlet α=0.1 |
| Local Epoch | 1 |
| Batch Size | 128, 마지막 Batch 56 |
| Optimizer | 기존 Adam 설정 |
| Aggregation | Client FedAvg |
| Server Model | Single Shared Server |
| Scheduling | 기존 FCFS |
| Auxiliary Classifier | Phase 1 Residual B |
| Auxiliary Learning | Detached Full-Batch CE |
| Backbone Learning | Selected SD의 Server Gradient |

위 설정은 기존 구현을 확인한 후 실제 Config에서 가져온다. 기존 구현과 다른 값을 임의로 변경하지 않는다.

### 2.2 반드시 유지할 학습 구조

각 Client는 전체 Batch를 Client Backbone에 통과시켜 SD를 생성한다.

Auxiliary Classifier는 전체 SD를 이용해 독립적으로 학습한다.

Auxiliary Loss는 Client Backbone에 전달하지 않는다.

Server는 선택된 SD만 학습하고, 선택된 SD의 Gradient만 Client에 반환한다.

Client Backbone은 반환받은 Server Gradient로 업데이트한다.

**Server CE**

$$
\\mathcal L_{server}^{(i)}
=
\\frac{1}{|\\mathcal S_i|}
\\sum_{j\\in\\mathcal S_i}
CE(g_\\phi(z_{i,j}),y_{i,j})
$$

**Auxiliary CE**

$$
\\mathcal L_{aux}^{(i)}
=
\\frac{1}{B_i}
\\sum_{j=1}^{B_i}
CE(a_{\\psi_i}(\\operatorname{detach}(z_{i,j})),y_{i,j})
$$

두 Loss를 합치지 않는다.

선택된 SD 사이에 별도의 Loss Weight를 부여하지 않는다.

기존 Client FedAvg, Adam Reset, Shared Server Optimizer State 유지, Auxiliary Optimizer 및 Local State 유지 방식을 변경하지 않는다.

---

## 3. 전체 Framework 구조

새로운 알고리즘에서 조절하는 변수는 Client별 SD 전송 비율이다.

Client $i$의 Round $t$ 전송 비율을 $r_i^{(t)}$로 정의한다.

전송 비율은 두 계수로 결정한다.

1. **Client-specific Factor:** $a_i^{(t)}$
2. **Global SD Budget:** $b^{(t)}$

최종 전송 비율은 다음과 같다.

$$
\\boxed{
r_i^{(t)}
=
\\operatorname{clip}
\\left(
b^{(t)}a_i^{(t)},r_{min},1
\\right)
}
$$

각 변수의 역할은 다음과 같다.

| 변수 | 역할 |
|---|---|
| $a_i^{(t)}$ | Client 간 학습시간 불균형 완화 |
| $b^{(t)}$ | 학습 상태 기반 전체 SD 전송량 조절 |
| $r_{min}$ | Client별 최소 전송 비율 |
| $r_i^{(t)}$ | 실제 Client별 SD 전송 비율 |

`clip(x, lower, upper)`는 값을 지정된 범위로 제한하는 함수다.

$$
\\operatorname{clip}(x,l,u)
=
\\min(\\max(x,l),u)
$$

최종 선택 SD 개수는 기존 Phase 2의 정수 변환 규칙을 재사용한다.

$$
m_{i,k}^{(t)}
=
\\max(1,\\lceil r_i^{(t)}B_{i,k}\\rceil)
$$

여기서 $k$는 Client $i$의 Batch 인덱스다.

**주의:** $a_i$ 및 $b$의 산출 규칙은 이번 구현에서 검증할 휴리스틱이며, 시간 균형이나 학습 성능을 수학적으로 보장하는 최적해가 아니다.

---

## 4. Round 1 — Full SD Profiling

첫 번째 라운드에서는 모든 Client가 SD 100%를 전송한다.

$$
r_i^{(1)}=1,\\quad\\forall i
$$

목적은 Client별 시스템 성능과 학습 상태를 관측하는 것이다.

### 4.1 Client별 시스템 정보

각 Client에 대해 다음 정보를 기록한다.

- Round 시작 및 완료 시각
- Client Computing Time
- SD Upload Time
- Server Queue Waiting Time
- Server Processing Time
- Gradient Download Time
- Client별 Round Completion Time
- Client별 실제 전송 SD 수 및 Payload

기존 System Modeling의 가상 Network/Compute 시간이 제공된다면 이를 우선 활용한다.

실제 GPU Wall-Clock Time과 Simulated Time을 혼합하지 않는다.

**Client Completion Time의 정의는 라운드 시작부터 해당 Client의 마지막 학습 Job 완료까지로 통일한다.**

FedAvg와 Global Model Broadcast는 별도 지표로 기록한다.

### 4.2 학습 상태 정보

전체 Batch에 대해 Auxiliary Classifier가 계산한 Entropy를 기록한다.

Client별 평균 Entropy 및 Threshold를 초과하는 샘플 비율을 수집한다.

Round 1이 종료되면 모든 Client에 대한 시스템 및 학습 상태 통계가 확보되어야 한다.

---

## 5. Client-Specific Time Balancing Factor

### 5.1 목적

Client마다 완료시간이 다르므로 이를 이용해 다음 라운드의 SD 전송량을 조절한다.

느린 Client는 전송 비율을 줄이고, 빠른 Client는 상대적으로 높은 전송 비율을 유지한다.

### 5.2 첫 번째 보정 계수

Round 1에서 측정한 Client별 완료시간을

$$
T_i^{(1)}
$$

라고 정의한다.

기준 완료시간은

$$
T_{ref}^{(1)}=\\min_i T_i^{(1)}
$$

이다.

초기 보정 계수는 다음과 같이 설정한다.

$$
\\boxed{
a_i^{(2)}
=
\\operatorname{clip}
\\left(
\\left(\\frac{T_{ref}^{(1)}}{T_i^{(1)}}\\right)^\\eta,
a_{min},1
\\right)
}
$$

여기서

- $\\eta$: 보정 강도
- $a_{min}$: 최소 보정 계수

다.

초기 구현에서는 $\\eta=1$을 기본값으로 두되 Config에서 변경할 수 있도록 한다.

이 식은 초기 추정식으로만 사용한다. 전체 완료시간이 SD 개수에 비례한다고 가정할 수 없으므로 실제 동작에서는 후속 피드백으로 보정한다.

### 5.3 Round별 계수 업데이트

Round $t$가 종료된 후 다음 라운드의 계수를 갱신한다.

$$
T_{ref}^{(t)}=\\min_iT_i^{(t)}
$$

$$
\\boxed{
a_i^{(t+1)}
=
\\operatorname{clip}
\\left(
a_i^{(t)}
\\left(
\\frac{T_{ref}^{(t)}}{T_i^{(t)}}
\\right)^\\eta,
a_{min},1
\\right)
}
$$

이 식의 동작은 다음과 같다.

- 가장 빠른 Client: 계수 유지
- 상대적으로 느린 Client: 계수 감소
- 비율 하한에 도달한 Client: 추가 감소 중단

단, 이 단순 규칙은 빠르게 종료한 Client의 계수를 다시 증가시키지 못할 수 있다. 또한 FCFS Queue와 최소 Client 연산시간 때문에 완료시간이 줄지 않는 Client의 예산을 과도하게 감소시킬 위험이 있다.

따라서 다음 안전장치를 포함한다.

1. 계수의 최소·최대값 제한
2. Round당 계수 변화폭 제한
3. 연속 측정값의 이동평균 또는 EMA 옵션
4. 전송 비율 하한에 반복 도달하는 Client 기록
5. 필요 시 계수를 복원할 수 있는 옵션

**구현 우선순위:** 위의 기본 갱신식을 먼저 재현하고, 안전장치가 실제로 동작하는지 확인한다. 시간 균형 성능이 부족하면 Queue 영향을 분리한 개선 휴리스틱을 후속 실험으로 추가한다.

### 5.4 Server Queue의 처리

FCFS Queue Waiting은 Client별 완료시간에 영향을 준다.

기존 FCFS 알고리즘을 변경하지 않는다.

다만 Queue Waiting을 포함한 완료시간만으로 Client의 고유 네트워크 성능을 판단하면 잘못된 보정이 발생할 수 있으므로 아래 두 값을 모두 기록한다.

- End-to-End Client Completion Time
- Queue Waiting을 제외한 관측 시간

첫 구현에서는 전체 Completion Time을 피드백으로 사용하되, 별도의 Queue-Free Time 기반 보정 정책을 비교할 수 있도록 계측 데이터를 보존한다.

---

## 6. Global Learning-State-Based Budget

### 6.1 목적

Time Balancing만 수행하면 가장 빠른 Client는 계속 높은 SD 전송 비율을 유지할 가능성이 있다.

따라서 학습 상태에 따라 모든 Client의 전송 비율을 함께 낮추는 Global Budget Controller를 추가한다.

$$
b^{(t)}\\in[b_{min},1]
$$

### 6.2 샘플별 Entropy

Auxiliary Classifier 출력 확률을 $P_{i,j,c}^{(t)}$라고 하자.

$$
H_{i,j}^{(t)}
=
-\\sum_{c=1}^{K}
P_{i,j,c}^{(t)}
\\log P_{i,j,c}^{(t)}
$$

$K$는 클래스 수다.

CIFAR-10에서는 $K=10$이므로 Entropy의 가능한 최대값은 $\\log 10$이다.

Threshold를 해석하기 쉽도록 Normalized Entropy 사용을 권장한다.

$$
\\widetilde H_{i,j}^{(t)}
=
\\frac{H_{i,j}^{(t)}}{\\log K}
$$

이를 사용하면 Entropy 값이 이론적으로 0부터 1 사이에 위치한다.

### 6.3 Client별 불확실한 샘플 비율

Client별 불확실한 샘플 비율을 다음과 같이 정의한다.

$$
\\boxed{
p_i^{(t)}
=
\\frac{
\\sum_{j=1}^{M_i}
\\mathbb 1(\\widetilde H_{i,j}^{(t)}>\\tau)
}{
M_i
}
}
$$

- $\\tau$: Normalized Entropy Threshold
- $M_i$: 해당 라운드에서 Client $i$가 실제 방문한 전체 원본 샘플 수
- $p_i^{(t)}$: 높은 불확실성을 가진 샘플의 비율

여기서 $M_i$는 실제 라운드 전체 원본 방문 수를 의미한다. Batch 하나의 크기를 사용하지 않는다.

중복 방문이 있는 경우 기존 학습 실행에서의 Sample Visit 기준으로 통계를 집계한다.

### 6.4 Global Budget 계산

$$
\\boxed{
b^{(t+1)}
=
\\operatorname{clip}
\\left(
\\frac1N\\sum_{i=1}^{N}p_i^{(t)}
+\\rho,
b_{min},1
\\right)
}
$$

여기서

- $\\rho$: 불확실성이 낮은 샘플도 일정 수준 전송하도록 확보하는 여유 Budget
- $b_{min}$: 최소 Global Budget

이다.

예를 들어 평균 고불확실성 비율이 0.5이고 $\\rho=0.2$라면,

$$
b^{(t+1)}=0.7
$$

이 된다.

### 6.5 중요한 구현 규칙

**라운드 $t$에서 관측한 통계는 라운드 $t+1$에만 반영한다.**

현재 라운드의 모든 Client 통계가 수집되기 전에 미래의 Global Budget을 계산하거나 적용하지 않는다.

통계 수집과 예산 결정 시점이 명확해야 하며, 학습 중 미래 정보를 참조해서는 안 된다.

### 6.6 Budget Reduction 안전장치

Entropy 기반 Budget은 학습 상태를 근사하는 지표이지, 실제 정확도 손실을 직접 예측하는 모델이 아니다.

따라서 다음 설정을 제공한다.

- Entropy Threshold $\\tau$
- Safety Margin $\\rho$
- Minimum Global Budget $b_{min}$
- EMA Smoothing Factor
- 최대 Round당 Budget 감소폭
- Budget 감소 활성화 시작 Round
- Budget 재증가 허용 여부

초기 실험에서는 Budget을 강제로 단조 감소시키지 않는다.

Entropy가 증가하면 Budget이 다시 증가할 수 있도록 허용하는 정책을 기본으로 하고, 단조 감소 정책은 별도 Ablation으로 둔다.

Accuracy 기반 예산 제어는 이번 첫 구현에서 필수 기능으로 포함하지 않는다.

---

## 7. 두 Controller의 결합

Round 1은 Full SD Profiling으로 수행한다.

Round 2부터 Time Balancing Factor를 적용한다.

초기 동작을 명확히 검증하기 위해 기본 설정에서는 Round 2에 Global Budget을 1로 유지하고, Round 3부터 Learning-State-Based Budget을 적용한다.

이는 최초 기준 Fast Client가 Round 2에서 100% SD를 전송하도록 하기 위한 초기 설정이다. 이후 Budget 활성화 시점은 Config로 변경 가능해야 한다.

최종 비율:

$$
\\boxed{
r_i^{(t)}
=
\\operatorname{clip}
\\left(
b^{(t)}a_i^{(t)},r_{min},1
\\right)
}
$$

예시:

| Client | $a_i$ | $b=1.0$ | $b=0.8$ | $b=0.5$ |
|---|---:|---:|---:|---:|
| Fast | 1.0 | 100% | 80% | 50% |
| Medium | 0.7 | 70% | 56% | 35% |
| Slow | 0.4 | 40% | 32% | 20% |

계수는 가상의 값이다.

비율 하한 또는 반올림 때문에 실제 SD 수는 계산된 연속 비율과 조금 다를 수 있다.

또한 공통 Budget을 곱해도 Client별 완료시간이 비슷하게 유지된다는 보장은 없으므로, 계속 Completion Time을 관측하고 계수를 갱신한다.

---

## 8. SD Selection Policy

기존 Phase 2.5의 **Entropy80 + Random20 (Mix80)** 정책을 기본으로 사용한다.

Client별 전송 비율이 결정되면 각 Batch에서 다음 절차를 수행한다.

1. 전체 SD에 대해 Auxiliary Classifier의 Pre-step Logits 획득
2. 샘플별 Entropy 계산
3. 최종 전송 SD 개수 $m_i$ 결정
4. $m_i$의 약 80%를 높은 Entropy 순서로 선택
5. 나머지는 미선택 샘플에서 Random Sampling
6. 선택된 Index를 기존 Batch 순서로 정렬
7. 선택된 SD와 Label을 Server에 전송
8. Server는 선택된 전체 SD에 동일한 Mean CE Loss 사용
9. 반환된 Gradient로 Client Backbone 업데이트

Entropy SD와 Random SD를 서로 다른 종류의 학습 데이터로 취급하지 않는다.

**선택 후에는 동일한 Server Loss, 동일한 Gradient 및 동일한 Optimizer 정책을 적용한다.**

Mix80의 80:20은 선택된 SD 예산 내부의 구성 비율이다.

추가로 다음 Selection Policy를 Config에서 선택할 수 있도록 한다.

- `mix80` — 기본 정책
- `entropy_only` — 순수 Entropy
- `random_only` — Random Baseline

현재 Phase 2.5 결과에서는 Mix80이 Last 10R 평균에서 가장 높았지만 순수 Entropy보다 확실히 우수하다고 입증되지는 않았으므로, 두 방법을 비교할 수 있어야 한다.

---

## 9. 전체 라운드 실행 순서

### Round 1

- 모든 Client의 SD 전송 비율을 100%로 설정
- 기존 Full SD 학습 실행
- Client별 완료시간 측정
- Entropy 통계 수집
- Round 종료 후 $a_i^{(2)}$ 계산
- 다음 라운드 제어 정보 준비

### Round 2

- 기본값 $b^{(2)}=1$
- Client별 $a_i^{(2)}$를 적용
- 각 Client가 자신의 전송 비율에 맞게 Mix80 Selection
- Selected SD 기반 정상 SFL 학습
- Client별 Completion Time 및 Entropy 통계 재측정
- $a_i^{(3)}$, $b^{(3)}$ 계산

### Round 3 이후

- 이전 라운드에서 계산한 $a_i^{(t)}$ 및 $b^{(t)}$ 적용
- Client별 SD Selection 및 전송
- 정상 Client/Server 학습
- Completion Time 및 Entropy 관측
- 다음 라운드 Controller 상태 갱신
- 기존 FedAvg 및 Global Model Broadcast 유지

Controller 계산과 Client/Server 학습 순서에 미래 정보 누수가 없어야 한다.

---

## 10. 추천 초기 Config

아래 값은 확정된 하이퍼파라미터가 아니라, 첫 번째 구현을 검증하기 위한 시작값이다.

| 항목 | 초기값 |
|---|---|
| `adaptive_sd_enabled` | true |
| `profiling_rounds` | 1 |
| `budget_start_round` | 3 |
| `selection_policy` | mix80 |
| `entropy_fraction` | 0.8 |
| `entropy_threshold` | 0.5 (normalized) |
| `rho` | 0.2 |
| `b_min` | 0.2 |
| `r_min` | 0.1 |
| `a_min` | 0.1 |
| `time_balance_eta` | 0.5 |
| `budget_ema_alpha` | 0.3 |
| `max_budget_change_per_round` | 0.1 |
| `allow_budget_recovery` | true |
| `server_gradient_enabled` | true |
| `backbone_aux_loss_enabled` | false |
| `network_simulation` | 기존 시스템 모델 설정 재사용 |

$\\eta=0.5$는 업데이트가 과도하게 발생하는 것을 줄이기 위한 보수적인 실험 시작값이다.

기존 Network/Compute Simulation이 OFF인 환경에서는 Time Balancing 개선을 최종 검증했다고 주장하지 않는다.

기존 링크 및 연산 설정이 존재하면 임의 수치로 덮어쓰지 않는다.

---

## 11. 반드시 구현할 Baseline 및 Ablation

최종 연구 목표가 두 단계의 가속화이므로 각 단계의 효과를 분리해야 한다.

| 실험 | Time Balancing | Global Budget | SD Selection |
|---|---|---|---|
| A. Full SD | OFF | 100% | Full |
| B. Uniform Mix80 | OFF | 고정 20% | Mix80 |
| C. Time Balancing Only | ON | 100% | Mix80 |
| D. Global Reduction Only | OFF | Adaptive | Mix80 |
| E. Proposed | ON | Adaptive | Mix80 |
| F. Proposed + Entropy Only | ON | Adaptive | Entropy |
| G. Proposed + Random Only | ON | Adaptive | Random |

가능하다면 별도로 고정 Global Budget과 Learning-State-Based Budget을 비교한다.

비교 목적은 다음과 같다.

- C vs. A: Client별 Time Balancing의 영향
- D vs. B: Global Budget 변화의 영향
- E vs. C: Progressive Budget의 추가 효과
- E vs. D: Client별 Time Balancing의 추가 효과
- E vs. F/G: Selection Policy의 영향

주의할 점은 정책별 총 SD 전송량이 달라질 수 있다는 것이다. 따라서 정확도 비교뿐 아니라 누적 SD 수와 누적 시스템 시간도 함께 보고한다.

---

## 12. 필수 로깅 및 평가 지표

### 12.1 Controller Logs

각 라운드마다 다음 정보를 CSV로 저장한다.

- `round`
- `client_id`
- `a_i`
- `b_global`
- `r_i`
- `selected_sd_count`
- `total_sd_count`
- `entropy_threshold`
- `high_entropy_ratio`
- `mean_entropy`
- `client_completion_time`
- `upload_time`
- `download_time`
- `server_processing_time`
- `queue_waiting_time`
- `client_compute_time`

Controller의 Raw Value, EMA Value, Clipped Value를 구분하여 저장한다.

### 12.2 학습 성능

- Global Test Accuracy vs. Round
- Global Test Loss vs. Round
- Auxiliary Classifier Accuracy vs. Round
- Accuracy vs. Simulated Time
- 목표 정확도별 Time-to-Accuracy

TTA 목표 정확도는 Baseline이 실제로 도달 가능한 값을 사전에 정하고, 여러 Threshold에서 평가한다.

20라운드 실험 결과만으로 200라운드 장기 수렴 또는 TTA 개선을 추론하지 않는다.

### 12.3 시스템 성능

- Round Completion Time
- Client별 Completion Time
- Client Completion Time의 Max–Min Gap
- Client별 Round-end Synchronization Waiting
- SD Upload/Gradient Download 시간
- Server Queue Waiting
- Server Busy/Idle
- 누적 SD 및 Gradient Payload
- Client별 SD 전송 비율 변화
- Global Budget 변화

Idle은 기존 System Modeling에서 정의한 의미에 따라 집계하고, 동기화 대기시간과 Client 전체 유휴시간을 혼동하지 않는다.

### 12.4 시각화

최소 다음 그래프를 생성한다.

1. Round vs. Client별 SD 전송 비율
2. Round vs. Global Budget
3. Round vs. Client별 Completion Time
4. Round vs. Completion Time Gap
5. Round vs. High-Entropy Sample Ratio
6. Round vs. Global Test Accuracy
7. Simulated Time vs. Global Test Accuracy
8. 정책별 TTA 비교
9. Round vs. SD/Gradient Payload
10. 대표 라운드의 Client–Server Timeline

기존 표준 그래프 생성 코드와 저장 규칙을 최대한 재사용한다.

---

## 13. 구현 안정성 및 검증 요구사항

기존 Phase 1, Phase 2, Phase 2.5 결과와 코드를 보존한다.

기존 완료된 결과 디렉터리를 덮어쓰지 않는다.

새로운 Experiment Directory를 생성한다.

**Control Equivalence Test**

Adaptive Controller를 비활성화하고 전송 비율을 기존 정책과 동일하게 설정했을 때 기존 Phase 2.5의 동작을 재현해야 한다.

**Selection Test**

Batch 128, 56에서 전송 개수, Entropy/Random 구성, 선택 Index, 중복 여부 및 Gradient Shape를 검증한다.

**Time Balancing Test**

가상의 Client 완료시간을 입력해 느린 Client의 계수가 감소하고 값이 설정 범위를 벗어나지 않는지 검증한다.

**Global Budget Test**

Entropy 비율이 감소할 때 Raw Global Budget이 적절하게 변화하는지 검증한다.

**Causality Test**

라운드 $t$에서 관측된 Completion Time 및 Entropy가 해당 라운드의 이미 확정된 전송 비율을 변경하지 않는지 검증한다.

**Gradient Test**

Auxiliary Gradient는 Backbone에 전달하지 않고, 미선택 SD 위치에 직접적인 Server Cut-Gradient가 전달되지 않아야 한다.

**FCFS Test**

기존 Scheduling Policy와 Job 순서를 임의로 변경하지 않는다.

동일 Seed 및 동일 설정을 사용하더라도 FCFS 서비스 순서가 달라질 수 있으므로 이를 기록한다.

---

## 14. 개발 진행 순서

### Step 1 — Repository Inspection

기존 NA-SFL v6, Phase 2, Phase 2.5 구현을 조사한다.

다음 위치를 확인한다.

- Client/Server 학습 실행기
- SD Selection 구현
- Auxiliary Classifier
- FCFS Scheduling
- 기존 System Simulation
- Experiment Config 및 Result Logger

기존 코드 구조와 재사용 가능한 함수를 먼저 보고한다.

### Step 2 — Controller 구현

Client Time Balancing Controller와 Global Budget Controller를 별도 모듈로 구현한다.

학습 모델 및 Optimizer 코드 변경을 최소화한다.

### Step 3 — 학습 실행기에 통합

각 라운드 시작 시 Controller로부터 Client별 전송 비율을 전달받는다.

기존 SD Selection 코드에 고정 비율 대신 동적 $r_i$를 전달한다.

### Step 4 — CPU Unit Test 및 Smoke Test

전체 학습 전에 Controller 계산, 전송 개수, 선택 Index, Gradient, 이전 라운드 통계 반영 여부를 검증한다.

### Step 5 — 실험 실행

기존 설정을 유지한 상태에서 Baseline 및 Proposed 조건을 실행한다.

기본 Training Round를 임의로 변경하지 않는다.

200 Round는 장기 실험을 위한 후보 설정이며, 첫 구현부터 무조건 200 Round 학습을 실행할 필요는 없다.

GPU 학습에 앞서 실험 조건과 예상 실행 범위를 명확히 보고한다.

---

## 15. 이번 구현에서 하지 않을 것

다음 기능은 이번 버전의 범위에서 제외한다.

- 수학적 최적화 Solver
- Cut Layer Optimization
- 새로운 FCFS/Queue Scheduling 알고리즘
- 새로운 Auxiliary Network 구조
- Auxiliary Loss의 Backbone 전달
- Server Gradient 제거 또는 근사
- Gradient Reconstruction
- Knowledge Distillation
- 별도의 Class-Aware Quota
- 새로운 Loss Weighting
- Prototype 또는 Replay 기반 SD 선택

목적은 기존 학습 프레임워크의 효과를 유지하면서 **동적 SD 전송 비율 제어의 영향을 독립적으로 분석하는 것**이다.

---

## 16. 완료 기준

이번 구현이 완료되었다고 판단하려면 다음 조건을 충족해야 한다.

1. Round 1에서 모든 Client가 Full SD를 전송한다.
2. Round 2에서 이전 라운드 시스템 측정값을 사용해 Client별 전송 비율이 달라진다.
3. Round 3 이후 학습 상태에 따라 Global Budget이 갱신된다.
4. 각 Client는 결정된 비율에 맞춰 기존 Mix80 SD Selection을 수행한다.
5. Client/Server/Auxiliary Loss와 Gradient 경로가 기존 구현과 일치한다.
6. Client별 Completion Time 및 Global Budget 변화가 기록된다.
7. Baseline과 Proposed의 Accuracy–Time 비교가 가능하다.
8. 기존 코드 및 결과가 보존된다.

**최종 요청**

먼저 기존 Repository를 분석하여 이번 명세서에서 재사용할 수 있는 모듈과 새롭게 구현해야 하는 모듈을 구분한다.

그다음 기존 학습 기능을 유지하면서 두 개의 Controller를 추가하고, CPU 검증과 짧은 Smoke Test를 통해 동작을 확인한다.

이번 개발은 최적화 알고리즘 구현이 아니라, **Network-Aware Time Balancing과 Learning-State-Based Progressive SD Reduction이 실제 SFL 학습시간을 단축할 수 있는지 검증하는 프레임워크 구현**이다.