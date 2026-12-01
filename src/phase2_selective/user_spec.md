# NA-SFL — Phase 2 구현 명세서
## Auxiliary Network 기반 Selective SD Transmission 학습 검증

## 1. 실험 목적

Phase 1에서는 Auxiliary Network가 서버에서 어려워하는 샘플을 얼마나 정확하게 탐지할 수 있는지 검증했다.

주요 결과:

| 지표 | Linear Aux A | Residual Aux B |
|---|---:|---:|
| Local CE–Server CE Spearman | 0.6152 | **0.8062** |
| CE 기반 Hard Recall@20% | 59.54% | **72.62%** |
| Entropy 기반 Hard Recall@20% | 33.34% | 44.50% |
| Random Recall@20% | 20.34% | 20.34% |

따라서 Phase 2에서는 Residual Auxiliary Network를 사용한다.

이번 Phase의 목적은 다음 가설을 검증하는 것이다.

**H1.** Server가 어려워하는 SD를 잘 선택하는 Local CE 기반 Sampling이 Random Sampling보다 실제 학습 성능도 좋은가?

**H2.** 동일한 전송량에서 Local CE가 Entropy보다 효과적인 SD 선택 기준인가?

**H3.** 전체 SD 중 일부만 Server에서 학습하더라도 Full SD 학습에 가까운 정확도와 수렴 성능을 유지할 수 있는가?

이번 실험에서는 Client별 전송량 최적화를 수행하지 않는다.

**핵심은 SD 선택 방식의 효과를 다른 요소와 분리하여 검증하는 것이다.**

---

## 2. 실험 환경

### 2.1. Dataset 및 모델

| 항목 | 설정 |
|---|---|
| Dataset | CIFAR-10 |
| Backbone | 기존 CIFAR ResNet18 |
| Client Model | 기존 Cut2 |
| SD Shape | `[B,128,16,16]` |
| Server Model | 기존 ResNet18 Server Part |
| Auxiliary Network | Phase 1 Residual Aux B |
| Clients | 10 |
| Client별 Training Samples | 3,000 |
| Non-IID | Dirichlet α=0.1 |
| Seed | 42 |
| Batch Size | 128, 마지막 56 |
| Local Epoch | 1 |
| Global Rounds | **20R** |
| Server Model | Single Shared Server |
| Server Scheduling | 기존 FCFS |
| Client Aggregation | 기존 FedAvg |
| Optimizer | 기존 Adam 설정 유지 |

기존 Phase 1의 Dataset Partition, Augmentation, ResNet18 초기화, Client/Server Optimizer 정책을 재사용한다.

### 2.2. 비활성 기능

- Network Simulation
- Compute Simulation
- Prototype
- Gradient Estimation
- 2 In-flight Pipeline
- Server Multi-update
- Server Replay
- Adaptive SD Ratio Optimization
- Knowledge Distillation
- Auxiliary Gradient의 Client Backbone 적용

**이번 실험은 모델 학습 성능만 검증한다.**

실제 통신 시뮬레이션은 실행하지 않지만, 전송된 SD 및 Gradient의 Byte 수는 기록한다.

---

## 3. 네 가지 비교 실험

모든 실험은 동일한 Residual Auxiliary Network를 사용한다.

| 실험 | Warm-up (R1) | R2~R20 전송 비율 | SD 선택 방법 |
|---|---|---:|---|
| A. Full SD | 100% | 100% | 전체 |
| B. Random | 100% | 20% | Random |
| C. Entropy | 100% | 20% | 높은 Entropy |
| D. Local CE | 100% | 20% | 높은 Local CE |

### A. Full SD + Residual Auxiliary

기존 SplitFed 학습과 동일하게 전체 SD를 Server에 전송한다.

Auxiliary Network는 전체 SD로 독립 학습한다.

Auxiliary의 Gradient는 Client Backbone에 적용하지 않는다.

이 실험은 이번 Phase의 학습 성능 기준선이다.

### B. Random 20%

R1은 전체 SD를 전송한다.

R2부터 각 Mini-batch에서 20%의 SD를 무작위로 선택해 Server에 전송한다.

Auxiliary Network는 전체 SD로 계속 학습한다.

### C. Entropy 20%

R1은 전체 SD를 전송한다.

R2부터 전체 SD에 대한 Auxiliary Prediction Entropy를 계산하고, Entropy가 높은 상위 20%를 Server에 전송한다.

### D. Local CE 20%

R1은 전체 SD를 전송한다.

R2부터 전체 SD에 대한 Auxiliary Classification Loss를 계산하고, Local CE가 높은 상위 20%를 Server에 전송한다.

D는 Phase 1에서 가장 높은 Server Hard Sample Recall을 기록한 선택 방식이다.

**R1 Warm-up은 B/C/D 모두 동일하게 적용한다.**

이는 학습 전 Auxiliary가 Server 난이도를 잘 예측하지 못했던 Phase 1 결과를 반영한 설정이다.

이번에는 1R Warm-up으로 고정하고, Warm-up 길이 최적화는 수행하지 않는다.

---

## 4. Residual Auxiliary Network

Phase 1에서 사용한 Residual Aux B 구현을 그대로 재사용한다.

구조:

`SD → BasicBlock(128→128) → GAP → Linear(128→10)`

- Client별 별도 Auxiliary Network
- Client별 별도 Auxiliary Optimizer
- Auxiliary FedAvg 없음
- Auxiliary Model 및 Optimizer State는 라운드 간 유지
- Client Backbone은 기존과 같이 FedAvg
- Client Backbone Adam Reset 정책은 기존 구현 유지

### 4.1. Auxiliary Forward

전체 Mini-batch의 SD를 생성한다.

```python
z = client_model(images)
```

Auxiliary 입력에는 반드시 `detach()`를 적용한다.

```python
aux_logits = residual_aux(z.detach())
```

Auxiliary는 전체 Batch의 정답 Label로 학습한다.

```python
aux_loss = F.cross_entropy(aux_logits, labels)
```

**Auxiliary Gradient가 Client Backbone에 전달되지 않아야 한다.**

또한 Auxiliary가 Server Gradient 계산에 영향을 주어서는 안 된다.

### 4.2. SD 선택 점수

각 샘플의 Local CE:

```python
local_ce = F.cross_entropy(
    aux_logits,
    labels,
    reduction="none",
)
```

각 샘플의 Entropy:

```python
probs = torch.softmax(aux_logits, dim=1)

entropy = -(
    probs * probs.clamp_min(1e-12).log()
).sum(dim=1)
```

Local CE에는 학습 중 정답 Label을 사용한다.

Entropy는 정답 Label을 사용하지 않는다.

점수 계산은 현재 Mini-batch의 Auxiliary Optimizer Step 이전 Logits로 수행한다.

추가 Forward를 실행해서 BatchNorm 통계를 중복 갱신하지 않는다.

SD 선택에 사용하는 점수와 Index는 `detach()`한다.

---

## 5. Mini-batch별 SD 선택

### 5.1. 전송 개수

Batch Size를 B, 전송 비율을 q라고 하면,

\[
m=\lceil qB\rceil
\]

이번 실험에서 q=0.2다.

| 원본 Batch | Server 전송 SD |
|---:|---:|
| 128 | 26 |
| 56 | 12 |

Client별 한 라운드는 원본 24개 Mini-batch를 유지한다.

따라서 R2~R20에서는 Client당 약 610개의 SD를 서버에 전송한다.

- 기존 Full SD: Client당 3,000개
- Partial SD: Client당 610개
- 실제 샘플 수 기준 전송 비율: 약 20.33%

**원본 Mini-batch 개수 및 Server Job 개수는 변경하지 않는다.**

즉, Batch당 Server가 처리하는 샘플 수만 감소한다.

### 5.2. Random Sampling

현재 Mini-batch에서 중복 없이 m개 Index를 선택한다.

Random Sampling에 사용할 RNG는 학습·DataLoader·Auxiliary 초기화 RNG와 분리한다.

### 5.3. Entropy Sampling

Entropy가 높은 순서로 m개 Index를 선택한다.

```python
selected_idx = torch.topk(
    entropy.detach(),
    k=m,
    largest=True,
).indices
```

### 5.4. Local CE Sampling

Local CE가 높은 순서로 m개 Index를 선택한다.

```python
selected_idx = torch.topk(
    local_ce.detach(),
    k=m,
    largest=True,
).indices
```

### 5.5. 공통 처리

선택된 Index를 원래 Batch 순서대로 정렬한다.

```python
selected_idx = selected_idx.sort().values
```

Server에 전송하는 데이터:

```python
selected_sd = z.index_select(0, selected_idx)
selected_labels = labels.index_select(0, selected_idx)
```

선택되지 않은 SD는 Server에 전송하지 않는다.

이번 Phase에서는 Class-aware Quota, Random Exploration, Prototype 등 다른 선택 기법을 추가하지 않는다.

---

## 6. Client–Server 학습 방식

### 6.1. 핵심 학습 원칙

이번 Phase의 Client Backbone은 **Server Gradient로만 업데이트**한다.

Auxiliary Network의 Loss는 Auxiliary 자체를 학습하는 데만 사용한다.

모든 실험 조건에서 동일하게 적용한다.

### 6.2. Server Loss

Server는 전송된 SD에 대해서만 Classification Loss를 계산한다.

\[
L_S=
\frac{1}{m}
\sum_{j\in S}\mathrm{CE}(f_s(z_j),y_j)
\]

여기서 S는 선택한 샘플 Index 집합이다.

- Full SD: m=B
- Partial SD: m=ceil(0.2B)

Server는 각 Job에 대해 기존과 동일하게 Forward/Backward와 Optimizer Step을 1회 수행한다.

Server Model의 구조와 Optimizer 설정을 변경하지 않는다.

### 6.3. Server Gradient 반환

Server는 선택된 SD에 대한 Cut-layer Gradient만 반환한다.

\[
G_S=\frac{\partial L_S}{\partial Z_S}
\]

Client는 이 Gradient를 선택된 SD의 원래 Forward Graph에 적용한다.

미전송 SD에 대해 가상의 Server Gradient를 생성하지 않는다.

**기존 서버 Mean CE Gradient를 그대로 사용한다.**

다음 처리는 금지한다.

- `m/B` Gradient Scaling
- `B/m` Gradient Scaling
- Gradient Interpolation
- Missing Gradient 복원
- Prototype Gradient 추가

이번 실험에서 검증할 것은 **서버가 실제 처리한 샘플의 Gradient만으로 학습했을 때의 성능**이다.

따라서 Server Loss의 정규화는 Full/Partial 모두 선택된 m개에 대한 Mean CE로 통일한다.

### 6.4. Client Backbone 업데이트

선택된 SD에 대해 받은 Gradient를 원래 Client Forward Graph에 역전파한다.

선택되지 않은 SD에는 직접적인 Server Cut-gradient를 적용하지 않는다.

단, 기존 Client Model에 BatchNorm이 있다면 전체 Batch Forward 과정에서 샘플 간 통계가 결합될 수 있다. 따라서 미전송 샘플이 Client 파라미터 Gradient에 전혀 영향을 주지 않는다고 단정하지 않는다.

기존 Client Optimizer Step 수와 FedAvg 주기는 유지한다.

### 6.5. Auxiliary 업데이트

Auxiliary는 전송 여부와 관계없이 **전체 Mini-batch**의 Local CE로 업데이트한다.

\[
L_A=
\frac{1}{B}
\sum_{j=1}^{B}
\mathrm{CE}(f_A(\operatorname{detach}(z_j)),y_j)
\]

즉,

- 전송한 SD: Auxiliary 학습 + Server 학습
- 미전송 SD: Auxiliary 학습만 수행
- Client Backbone: Server Gradient만 반영

**이번 Phase에서는 Auxiliary CE가 Client Backbone을 업데이트하지 않는다.**

---

## 7. 실험 공정성 확보

### 7.1. 동일 조건

A~D는 다음을 최대한 동일하게 유지한다.

- Dataset Partition
- Model Initialization
- Seed
- 원본 Mini-batch 구성
- Augmentation 정책
- Client/Server Optimizer
- 학습 라운드 수
- Client FedAvg
- Auxiliary 구조
- Auxiliary 학습 주기
- Server Job Scheduling 정책

Auxiliary와 SD 선택에 사용할 RNG가 기존 Backbone 학습용 RNG에 영향을 주지 않도록 한다.

### 7.2. 서버 학습 순서

기존 Single Shared Server 및 FCFS 구조를 유지한다.

단, 실제 SD 수가 달라지면 실행시간과 Job 처리 순서가 달라질 수 있다.

가능하면 기존 프레임워크에서 제공하는 결정적 작업 순서 기능을 활용한다.

기존 학습 알고리즘을 바꿔야만 결정적 순서를 만들 수 있다면 억지로 변경하지 않는다.

대신 조건별 Server Job 처리 순서를 기록하고 재현성의 한계로 명시한다.

### 7.3. Full SD Baseline 검증

A 조건은 Phase 1의 Backbone 학습 방식과 동일해야 한다.

Auxiliary는 `detach()`되어 있으므로 Backbone 학습 경로에 영향을 주지 않아야 한다.

동일 초기 상태와 고정 Batch에 대해 Phase 1과 A의 Client/Server 파라미터 및 Gradient가 일치하는지 검사한다.

---

## 8. 측정 지표

### 8.1. 학습 정확도

모든 실험에서 다음을 기록한다.

- Round별 Global Test Accuracy
- Final Accuracy
- Best Accuracy
- 마지막 5R 평균 Accuracy
- 마지막 10R 평균 Accuracy
- Test Loss
- Train Server CE

공식 Global Test는 기존 SplitFed와 동일하게 전체 입력을 Client Backbone과 Server Model에 통과시켜 수행한다.

**평가 시에는 학습 단계의 SD 선택 정책을 적용하지 않는다.**

Auxiliary Accuracy는 별도 지표로 기록한다.

### 8.2. SD 전송량

- Round별 SD Upload Bytes
- Round별 Gradient Download Bytes
- Client별 전송 SD 수
- Client별 실제 전송 비율
- Full SD 대비 감소율

전송 Byte는 실제 전송된 Tensor의 Shape와 Dtype으로 계산한다.

Model/FedAvg 통신량과 SD/Gradient 통신량을 구분한다.

이번에는 Network Simulation이 없으므로 가상의 UL/DL 전송시간이나 TTA를 산출하지 않는다.

### 8.3. 샘플 선택 특성

각 Client·Round에서 다음을 기록한다.

- 선택된 SD의 평균 Local CE
- 선택되지 않은 SD의 평균 Local CE
- 선택된 SD의 평균 Entropy
- 선택되지 않은 SD의 평균 Entropy
- 전체 Batch와 선택된 SD의 클래스 분포
- 선택된 SD가 포함하는 클래스 수
- Batch별 선택된 클래스 비율
- Client별 선택 편중 정도

특히 Local CE가 높은 샘플만 선택하면서 특정 클래스가 Server 학습에서 사라지는지 확인한다.

### 8.4. Auxiliary 성능

- Client별 Local Accuracy
- Local CE
- Prediction Entropy
- 고신뢰 오답 비율

Phase 1과 비교하여 SD를 일부만 전송했을 때 Auxiliary의 분류 성능이 어떻게 변하는지 확인한다.

**주의:** Partial SD 실험에서는 미전송 SD에 대한 실제 Server CE를 계산할 수 없다.

따라서 Phase 1처럼 전체 Batch에 대한 Server Hard Sample Recall을 산출하지 않는다.

미전송 SD를 Server에 추가 전달해 진단용 Oracle을 만드는 것도 이번 실험에는 포함하지 않는다.

---

## 9. 분석 방법

### 9.1. Random vs. Entropy vs. Local CE

가장 중요한 비교:

**B vs. C vs. D**

세 조건은 같은 20% 전송 예산을 사용하므로, 실제로 어떤 SD를 선택하는지가 학습 성능에 미치는 영향을 비교할 수 있다.

Phase 1에서는 D가 Server의 어려운 샘플을 가장 잘 찾아냈다.

이번에는 D가 실제 학습에서도 좋은 결과를 보이는지 확인한다.

### 9.2. Full SD 대비 학습 성능 보존

**A vs. B/C/D**

Full SD 대비 정확도와 수렴 속도의 손실을 확인한다.

Partial SD의 서버 Batch Size와 BN 통계도 달라질 수 있으므로, 이 비교는 샘플 수 축소를 포함한 전체 정책의 효과로 해석한다.

### 9.3. Round별 변화

Local CE 기반 Sampling이 학습 초기·중기·후기 중 어느 구간에서 유리한지 확인한다.

Phase 1에서 Auxiliary의 난이도 예측 성능이 학습하면서 개선되었으므로, 실제 SD Selection도 Round에 따라 달라질 수 있다.

### 9.4. Non-IID 영향

Client별 Accuracy, Local CE 분포, 선택된 클래스 비율을 분석한다.

특히 소수 클래스 샘플이 Local CE 기준으로 많이 선택되는지, 반대로 지속적으로 누락되는지 확인한다.

단일 Seed에서 관찰한 차이를 통계적으로 유의한 성능 향상으로 표현하지 않는다.

---

## 10. 구현 및 검증 순서

### Step 1. Phase 1 코드 재사용

기존 `src/phase1_difficulty` 구현을 재사용하거나 별도 Phase 2 모드로 확장한다.

기존 Phase 1 코드 및 결과를 덮어쓰지 않는다.

Residual Aux B 구조와 Client별 Optimizer 정책을 그대로 사용한다.

Phase 1에는 Checkpoint가 없으므로 모든 A~D 조건은 동일 Seed로 새로 학습한다.

### Step 2. SD Selection Module 구현

Selection Mode:

- `full`
- `random`
- `entropy`
- `local_ce`

공통 설정:

- `sd_ratio = 0.2`
- `warmup_rounds = 1`
- `aux_type = residual`
- `aux_detach = true`
- `enable_local_backbone_loss = false`

설정명은 기존 코드 스타일에 맞게 조정한다.

### Step 3. 단위 테스트

다음 항목을 반드시 검증한다.

1. Batch 128 → 26개 SD 선택
2. Batch 56 → 12개 SD 선택
3. 중복 Index 없이 선택
4. 선택 Index와 Label 정확히 대응
5. R1은 모든 SD 전송
6. R2부터 B/C/D만 20% 선택
7. Local CE/Entropy 상위 Index 일치
8. Auxiliary Loss가 Client Backbone에 역전파되지 않음
9. 미전송 SD에 직접적인 Server Cut-gradient가 적용되지 않음
10. Server Mean CE에 추가 Gradient Scaling 없음
11. 원래 Server Job 및 Client Optimizer Step 횟수 유지
12. Client FedAvg 정상 동작
13. 기존 Dataset Partition 및 모델 보존

### Step 4. Smoke Test

각 조건에서 소수 Batch를 실행한다.

전체 Batch Forward, Auxiliary Forward, SD 선택, Server CE, Cut-gradient 반환, Client Backward가 정상적으로 작동하는지 확인한다.

서버의 실제 입력 Batch Size가 선택된 개수와 일치하는지 검사한다.

### Step 5. 20라운드 학습

A, B, C, D 네 조건을 각각 Fresh Start로 실행한다.

초기에는 Seed 42만 사용한다.

모든 조건을 **정확히 20라운드**까지 실행한다.

기존 100라운드 실험이나 다른 GPU 작업을 자동으로 실행하지 않는다.

---

## 11. 결과물

### CSV

- `training_accuracy.csv`
- `auxiliary_accuracy.csv`
- `sd_transmission_per_round.csv`
- `sd_transmission_per_client.csv`
- `sampling_metrics.csv`
- `selected_class_distribution.csv`
- `experiment_comparison.csv`

### 그래프

1. Round vs. Global Test Accuracy (A~D)
2. Round vs. Test Loss
3. Round vs. Auxiliary Accuracy
4. Round vs. SD Upload Bytes
5. Round vs. 선택된 SD의 Local CE
6. Random / Entropy / Local CE의 클래스 선택 분포
7. Client별 실제 전송 SD 수
8. Final / Best / Last-10R Accuracy 비교

### 최종 보고서

다음 질문에 답한다.

**Q1. Local CE 기반 SD 선택이 Random보다 학습 정확도를 높이는가?**

**Q2. Entropy보다 Local CE를 사용하는 것이 유리한가?**

**Q3. Full SD 대비 20% 전송에서 정확도 손실은 어느 정도인가?**

**Q4. Auxiliary Network를 독립 학습시키는 현재 구조만으로 충분한가, 아니면 Client Backbone에도 Local Loss를 적용할 필요가 있는가?**

Q4는 이번 결과를 이용해 후속 실험 필요성을 판단하며, 이번 Phase에서 Auxiliary Loss를 Backbone에 적용하지는 않는다.

---

## 12. 실행 범위 및 금지사항

이번 Phase에서는 다음 기능을 추가하지 않는다.

- Client별 전송 비율 최적화
- Round별 적응형 비율 변경
- GradEst
- Prototype
- Local CE + Server CE 결합 Backbone 업데이트
- Auxiliary–Server Knowledge Distillation
- Class-aware Sampling
- Server Queue Optimization
- Network/Compute Simulation

기존 NA-SFLv1~v7과 Phase 1의 코드, 설정, 데이터 및 실험 결과를 보존한다.

**20R 실험 완료 후 A~D의 정확도 및 전송량 비교를 먼저 보고하고, 후속 실험을 임의로 시작하지 않는다.**

최종적으로 이번 Phase 2는 다음을 검증하는 데 집중한다.

**“Local Auxiliary가 Server의 어려운 샘플을 잘 찾아낸다면, 실제로 해당 SD만 Server에 전송해도 학습 성능을 효과적으로 유지할 수 있는가?”**