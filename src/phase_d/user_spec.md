# NA-SFL Phase D — Learning-State-Based SD Budget Controller 비교 실험 명세서

**목적:** Client별 SD 전송 예산 및 Entropy Threshold 결정 방식 검증  
**기반 코드:** NA-SFL v6 + Phase 2.5 + Adaptive SD Controller  
**실험 종류:** D Controller Ablation Study  
**실험 조건:** 4 Policies × 동일 Network/Compute/Data 환경

---

## 1. 연구 배경

현재 NA-SFL은 두 개의 Controller를 통해 SD 전송 비율을 결정한다.

- C: Client별 완료시간 기반 Time Balancing
- D: Auxiliary Classifier의 Entropy 기반 SD Budget 조절

기존 D는 모든 Client의 고불확실성 샘플 비율을 평균 내어 하나의 Global Budget을 계산한다.

그러나 Non-IID 환경에서는 Client별 학습 상태와 Entropy 분포가 다르므로 동일한 SD 예산을 적용하는 것이 비효율적일 수 있다.

또한 기존 방식은 Normalized Entropy Threshold를 임의로 0.5로 고정한다.

이에 따라 다음 두 가지 문제를 검증한다.

**RQ1. Client별 Entropy 분포에 따라 서로 다른 SD 전송 비율을 결정하는 것이 공통 Budget보다 유리한가?**

**RQ2. 고정 Threshold 대신 Entropy 분포에서 자동으로 Threshold를 결정하는 방식이 학습 성능 및 전송 효율을 개선하는가?**

이번 실험에서는 D Controller 자체의 효과를 확인하기 위해 C Controller를 비활성화한다.

---

## 2. 공통 실험 환경

| 항목 | 설정 |
|---|---|
| Dataset | CIFAR-10 |
| Model | ResNet-18 (기존 CIFAR 3×3 stem) |
| Cut Layer | 2 |
| Clients | 10 |
| Client별 데이터 | 3,000 samples |
| Data Partition | Dirichlet α=0.1, capacity-balanced |
| Local Epoch | 1 |
| Batch Size | 128, 마지막 Batch 56 |
| Training Rounds | 20R 초기 검증 |
| Initial Seed | 42 |
| 추가 Seed | 43, 44 |
| Client Computing | Homogeneous |
| Network Heterogeneity | ON |
| SD Selection | Entropy80 + Random20 |
| Server Gradient | ON |
| Client Backbone Aux Loss | OFF |
| Time Balancing Controller | OFF |
| 기존 FCFS 및 FedAvg | 유지 |

### 2.1 Network Simulation

총 10개 Client를 다음과 같이 구성한다.

| 그룹 | Client 수 | 기준 UL/DL 대역폭 | 변동 범위 |
|---|---:|---:|---:|
| Slow | 3 | 10 Mbps | 9–11 Mbps |
| Medium | 4 | 50 Mbps | 45–55 Mbps |
| Fast | 3 | 100 Mbps | 90–110 Mbps |

각 Client는 독립 링크를 사용한다. Client 간 대역폭 공유는 없다.

기본 대역폭에 매 라운드 ±10%의 변동을 적용한다.

$$
R_{i,t}=R_i^{base}(1+\\epsilon_{i,t})
$$

$$
\\epsilon_{i,t}\\sim U(-0.1,0.1)
$$

UL/DL은 동일 Client의 동일 라운드에서 같은 변동 계수를 사용하되, 기존 System Simulation의 설정과 충돌하면 기존 설정을 우선 확인하고 보고한다.

네 가지 정책에 동일한 네트워크 변동 시나리오를 적용한다.

### 2.2 기존 학습 구조 유지

Client는 전체 Batch의 SD를 생성하고 Auxiliary Classifier를 학습한다.

Auxiliary Classifier는 기존과 동일하게 Detached Full-Batch CE를 사용한다.

Server는 선택된 SD만 학습한다.

Client Backbone은 Server에서 반환한 선택 SD Gradient로 업데이트한다.

기존 Optimizer, FedAvg, BN, FCFS 및 SD Selection 구현을 변경하지 않는다.

---

## 3. 공통 Entropy 계산

Client $i$의 Round $t$에서 샘플 $j$의 Normalized Entropy는 다음과 같다.

$$
h_{i,j}^{(t)}
=
\\frac{
-\\sum_{k=1}^{K}P_{i,j,k}^{(t)}\\log P_{i,j,k}^{(t)}
}{
\\log K
}
$$

CIFAR-10에서는 $K=10$이다.

$$
0\\leq h_{i,j}^{(t)}\\leq1
$$

각 Client가 해당 라운드에서 방문한 모든 원본 샘플의 Pre-step Auxiliary Logits를 이용해 Entropy를 계산한다.

Round $t$의 관측값은 Round $t+1$의 Budget 계산에만 사용한다.

---

## 4. 실험 D0 — 기존 Global Fixed Threshold

**목적:** 기존 D Controller를 재현하는 Baseline.

모든 Client에 공통 Threshold 0.5를 적용한다.

Client별 고불확실성 샘플 비율:

$$
p_i^{(t)}
=
\\frac{1}{M_i}
\\sum_{j=1}^{M_i}
\\mathbf 1[h_{i,j}^{(t)}>0.5]
$$

전체 Client 평균:

$$
\\bar p^{(t)}
=
\\frac1N\\sum_{i=1}^{N}p_i^{(t)}
$$

Budget 후보:

$$
u^{(t+1)}
=
\\bar p^{(t)}+\\rho
$$

EMA와 변화폭 제한을 적용해 Global Budget $b^{(t+1)}$을 계산한다.

모든 Client에 동일한 예산 적용:

$$
\\boxed{r_i^{(t+1)}=b^{(t+1)}}
$$

기존 구현과 수치적으로 동일하게 작동해야 한다.

---

## 5. 실험 D1 — Client-Specific Fixed Threshold

**목적:** 공통 Budget 대신 Client별 Budget을 적용하는 효과만 검증.

Threshold는 D0와 동일하게 0.5를 유지한다.

$$
p_i^{(t)}
=
\\frac1{M_i}
\\sum_j
\\mathbf1[h_{i,j}^{(t)}>0.5]
$$

Client별 Budget 후보:

$$
u_i^{(t+1)}
=
p_i^{(t)}+\\rho
$$

Client별로 EMA 및 변화폭 제한을 적용한다.

$$
\\boxed{
r_i^{(t+1)}=d_i^{(t+1)}
}
$$

D0와 D1의 차이는 오직 Global Budget과 Client-Specific Budget 여부다.

---

## 6. 실험 D2 — Client-Specific Dynamic Otsu

**목적:** 각 Client의 Entropy 분포에서 매 라운드 자동으로 Threshold를 결정하는 방법 검증.

Round $t$에서 Client별 Entropy 분포를 정의한다.

$$
\\mathcal H_i^{(t)}
=
\\{h_{i,1}^{(t)},\\ldots,h_{i,M_i}^{(t)}\\}
$$

Otsu Thresholding 적용:

$$
\\boxed{
\\tau_i^{(t)}
=
\\operatorname{Otsu}(\\mathcal H_i^{(t)})
}
$$

고불확실성 샘플 비율:

$$
p_i^{(t)}
=
\\frac1{M_i}
\\sum_j
\\mathbf1[h_{i,j}^{(t)}>\\tau_i^{(t)}]
$$

Client별 Budget 후보:

$$
u_i^{(t+1)}=p_i^{(t)}+\\rho
$$

이후 EMA 및 변화폭 제한을 적용한다.

$$
\\boxed{
r_i^{(t+1)}=d_i^{(t+1)}
}
$$

Otsu는 실제 Entropy 분포에 두 집단이 존재한다는 것을 보장하지 않는다.

분포가 단봉형이거나 분리도가 약한 경우도 별도로 기록한다.

---

## 7. 실험 D3 — Client-Specific Reference Otsu

**목적:** 초기 Entropy 분포에서 자동으로 Threshold를 결정한 뒤 기준값으로 고정하여 Learning-State 변화를 측정.

### 7.1 Reference Threshold 결정

Round 1은 Full SD Warm-up으로 수행한다.

각 Client의 Round 1 Entropy 분포에서 Otsu Threshold를 계산한다.

$$
\\boxed{
\\tau_i^{ref}
=
\\operatorname{Otsu}(\\mathcal H_i^{(1)})
}
$$

이 값은 이후 라운드에서 변경하지 않는다.

### 7.2 라운드별 고불확실성 비율

$$
p_i^{(t)}
=
\\frac1{M_i}
\\sum_j
\\mathbf1[h_{i,j}^{(t)}>\\tau_i^{ref}]
$$

Budget 후보:

$$
u_i^{(t+1)}
=
p_i^{(t)}+\\rho
$$

EMA 및 변화폭 제한 적용:

$$
\\boxed{
r_i^{(t+1)}=d_i^{(t+1)}
}
$$

D2는 Threshold가 매 라운드 움직이고, D3는 기준 Threshold가 고정된다는 점이 핵심 차이다.

초기 Auxiliary가 불안정할 수 있으므로 Round 1 Reference Threshold의 분포 분리도와 이후 변화도 기록한다.

---

## 8. 공통 Budget Smoothing

네 가지 실험 모두 동일한 Budget 후처리를 적용한다.

### 8.1 기본 파라미터

| Parameter | Value |
|---|---:|
| Safety Margin $\\rho$ | 0.2 |
| Minimum Budget | 0.2 |
| Maximum Budget | 1.0 |
| EMA Alpha | 0.3 |
| Maximum Change / Round | 0.1 |
| Budget Recovery | ON |

모든 Controller는 동일한 EMA 및 변화폭 제한을 사용한다.

### 8.2 EMA

Client별 예산의 경우:

$$
e_i^{(t+1)}
=
0.3u_i^{(t+1)}
+
0.7e_i^{(t)}
$$

Global Budget의 경우 동일한 연산을 공통 예산에 적용한다.

### 8.3 변화폭 제한

$$
d_i^{(t+1)}
=
\\operatorname{clip}
\\left(
e_i^{(t+1)},
\\max(0.2,d_i^{(t)}-0.1),
\\min(1,d_i^{(t)}+0.1)
\\right)
$$

Global Budget도 동일한 방식으로 적용한다.

기존 구현의 EMA 최초 활성화 처리 규칙을 유지한다.

### 8.4 Warm-up 동작

모든 방법에서:

- R1: 모든 Client 100% SD 전송
- R2: 기본값으로 100% SD 전송
- R3부터: 각 방법의 Budget 적용

이는 기존 D Controller와 동일한 Warm-up 프로토콜을 유지하기 위한 것이다.

D2/D3의 Threshold는 이전 라운드 관측값으로 계산하며, 현재 라운드의 미래 정보는 사용하지 않는다.

---

## 9. SD Selection

모든 방법에서 기존 Mix80 선택 방식을 그대로 사용한다.

Round $t$의 Client별 전송 비율을 $r_i^{(t)}$, Batch 크기를 $B$라 하면,

$$
m_i^{(t)}=\\lceil Br_i^{(t)}\\rceil
$$

전송 예산 내에서:

- 80%: Entropy Top-k
- 20%: 남은 샘플에서 Random Sampling

선택 이후에는 모든 SD를 동일하게 취급한다.

Server CE Loss 및 Client Backbone Gradient 처리를 변경하지 않는다.

**D Controller의 Threshold는 SD 전송 예산 결정에 사용하며, 실제 SD Selection은 기존 Entropy Top-k 정책을 사용한다.**

이 두 기능을 혼동하지 않는다.

---

## 10. 핵심 평가 지표

### 10.1 학습 성능

- Global Test Accuracy vs. Round
- Global Test Loss vs. Round
- Final Accuracy
- Best Accuracy
- Last 5 / Last 10 Rounds Average
- Auxiliary Classifier Accuracy
- Accuracy vs. Simulated Time
- Time-to-Accuracy

### 10.2 SD 전송량

- Client별 SD Transmission Ratio
- Round별 누적 SD Upload
- Gradient Download Bytes
- 전체 누적 SD 전송량
- Client별 평균 전송 비율
- Total Server-Trained Samples

### 10.3 Entropy 및 Threshold

특히 이번 실험에서 중요하다.

- Client별 Normalized Entropy Distribution
- Client별 Mean/Median Entropy
- Client별 Threshold $\\tau_i$
- Threshold 이상 샘플 비율 $p_i$
- Client별 Raw Budget
- EMA Budget
- 최종 적용 Budget
- Client별 Entropy Histogram
- Round별 Threshold 변화
- Round별 High-Entropy Ratio 변화

D2에서는 Threshold가 함께 낮아지면서 고불확실성 비율이 유지되는 현상이 발생하는지 확인한다.

D3에서는 초기 고정 Threshold가 이후 학습 상태 변화에 얼마나 민감한지 확인한다.

### 10.4 시스템 성능

- Round Completion Time
- Client별 Completion Time
- Client Completion Time Gap
- Server Queue Waiting
- Upload/Download Time
- Server Processing Time
- 누적 Simulated Training Time
- Time-to-Accuracy

C Controller가 OFF이므로 이번 실험의 주된 목적은 완료시간 균형이 아니다.

그러나 Client별 전송 비율이 달라지는 D1~D3에서 완료시간 불균형이 어떻게 변하는지 기록한다.

---

## 11. 결과 그래프

다음 그래프를 생성한다.

1. Round vs. Global Test Accuracy (4정책 비교)
2. Simulated Time vs. Global Test Accuracy
3. Round vs. SD Upload Bytes
4. Round vs. Client별 SD Transmission Ratio
5. Round vs. Client별 Mean Entropy
6. Round vs. Client별 Entropy Threshold
7. Round vs. Client별 High-Entropy Ratio
8. Round vs. Client별 Budget
9. 정책별 Final / Best / Last 10R Accuracy
10. 정책별 누적 SD 전송량과 정확도 비교

추가로 Representative Client를 Slow/Medium/Fast에서 각각 하나씩 선택해 Entropy Histogram을 시각화한다.

특히 R1, R5, R10, R20의 분포와 Threshold를 비교한다.

D2와 D3의 Threshold 위치를 같은 Entropy Histogram 위에 표시하여 해석할 수 있도록 한다.

---

## 12. 실험 실행 순서

### Step 1 — 기존 구현 조사

기존 D Controller 구현과 Entropy 통계 수집 코드를 확인한다.

기존 결과·소스는 수정하거나 덮어쓰지 않는다.

### Step 2 — D0 재현성 확인

기존 Global Fixed Threshold 결과와 동일한 동작을 재현한다.

Budget, Threshold, SD Count, Gradient, Optimizer State를 검증한다.

### Step 3 — D1/D2/D3 구현

새 Budget Controller를 추가한다.

가능한 한 기존 D Controller의 후처리 함수와 로깅을 재사용한다.

### Step 4 — CPU Unit Test

다음 사항을 검증한다.

- Otsu Threshold 계산 정확성
- 단일값 Entropy 분포 처리
- Entropy 값이 모두 낮거나 높은 경우
- NaN/Inf 처리
- Client별 Budget 독립성
- EMA 업데이트
- Budget Clip
- Round Causality
- SD Selection Count
- Gradient 경로 동일성

Otsu 구현은 히스토그램 구간 수와 동점 처리 규칙을 고정해 재현 가능하게 만든다. 분포가 거의 일정하거나 유효한 분리 기준이 없는 경우 안전한 Fallback을 제공하고, 해당 발생 횟수를 기록한다.

### Step 5 — Seed 42 / 20R

4개 방법을 동일한 Seed, Network Trace 및 Data Partition에서 비교한다.

각 실험의 학습 결과와 Entropy/Threshold 분포를 분석한다.

### Step 6 — 추가 Seed 43/44

Seed 42 검증 후 네 가지 방법을 동일하게 추가 실행한다.

3 Seed 평균 및 표준편차를 보고한다.

Seed별 데이터 분할과 초기 모델은 해당 Seed 안에서 정책 간 동일하게 유지한다.

### Step 7 — 결과 분석

다음 질문에 답한다.

1. Client별 Budget이 Global Budget보다 학습 성능을 개선하는가?
2. 자동 Otsu Threshold가 고정 0.5보다 안정적인가?
3. Dynamic Otsu와 Reference Otsu 중 어느 방식이 학습 상태 변화를 잘 반영하는가?
4. 전송량 감소에 따라 정확도가 과도하게 하락하는 방법이 있는가?
5. 동일 정확도 기준에서 가상 학습시간이 얼마나 감소하는가?

---

## 13. 중요한 통제 조건

네 가지 실험에서 변경하는 것은 D Controller의 Budget 결정 방식뿐이다.

다음 항목은 변경하지 않는다.

- Backbone/Server/Auxiliary 구조
- Loss Function
- Optimizer
- Data Partition
- Client Learning Process
- FCFS
- SD Selection (Mix80)
- Network/Compute Simulation 설정
- FedAvg
- Client–Server Gradient 전달

정책별 결과를 비교할 때 동일 Seed 및 동일 Network Trace를 사용한다.

라운드 20의 최종 정확도 하나만으로 성능을 판단하지 않는다.

학습이 충분히 수렴하지 않았으므로 장기 학습 성능에 대한 일반적인 결론을 내리지 않는다.

---

## 14. 완료 기준

다음 항목을 충족하면 실험이 완료된 것으로 판단한다.

- 네 가지 D Controller 정상 구현
- 기존 D0 동작 보존 검증
- Client별 Budget 계산 정확성 검증
- Dynamic/Reference Otsu Threshold 계산 검증
- 3 Seed × 4 Policies 학습 완료
- 학습 성능 및 전송량 비교
- Entropy 분포와 Threshold 변화 분석
- Accuracy vs. Simulated Time 및 TTA 분석
- 모든 결과 CSV/PNG/PDF 저장
- 기존 실험 및 모델 결과 보존

**최종 요청**

이번 실험은 새로운 SD Selection Algorithm을 개발하는 것이 아니라, Auxiliary Classifier가 제공하는 Entropy 분포를 이용하여 **Client별 SD 전송량을 어떻게 결정하는 것이 효과적인가**를 검증하는 실험이다.

먼저 구현을 검증한 뒤 D0/D1/D2/D3를 비교한다.

네 가지 정책에서 다른 요소는 최대한 동일하게 유지하고, Budget 결정 방식의 차이가 학습 정확도, 전송량, 가상 학습시간에 미치는 영향을 분석한다.