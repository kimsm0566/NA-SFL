# NA-SFL | Lightweight Auxiliary Classifier Ablation 실험 명세서

**실험명:** A2-MLP128 / A2-Linear

**목적:** 기존 Residual Auxiliary를 경량 Classifier로 교체하여 Client의 추가 연산 부담을 줄이고, SD Selection 및 Local–Server 협력 모델의 학습 성능을 유지할 수 있는지 검증한다.

**실험 범위:** Auxiliary Architecture만 변경한다. 기존 A2의 Network-Aware Budget, Learning-Aware Budget, SD Selection, 학습 방식과 평가 프로토콜은 유지한다.

---

# 1. 실험 배경

현재 A2는 다음 구조를 사용한다.

- Client Backbone: ResNet-18의 Cut2까지
- Auxiliary: 기존 Residual Auxiliary
- Server Model: Cut2 이후의 Server-side Model
- C: 기존 Time-Aware Controller
- D: 정규화 Entropy가 0.5를 초과하는 비율을 이용한 Budget Controller
- 최종 Budget: MAX(C,D)
- SD Selection: Entropy Top100
- Auxiliary FedAvg: 없음

기존 Residual Auxiliary의 연산 부담은 다음과 같다.

| 지표 | Residual Auxiliary |
|---|---:|
| Forward FLOPs / Sample | 151.59 MFLOPs |
| Auxiliary Training FLOPs / Round / Client | 1.364 TFLOPs |
| Backbone Training FLOPs / Round / Client | 5.203 TFLOPs |
| Auxiliary 추가 연산 비율 | 26.2% |
| Auxiliary의 전체 Client 연산 비중 | 20.8% |

Auxiliary는 전송 예산과 관계없이 전체 Local Batch를 처리하므로, SD 전송량을 감소시키더라도 Auxiliary 연산비용은 유지된다.

본 실험에서는 Auxiliary를 단순한 Fully Connected Classifier로 변경하여 연산 효율성과 학습 성능 사이의 Trade-off를 분석한다.

---

# 2. 신규 Auxiliary Model Architecture

공통 입력 SD Shape은 다음과 같다.

\[
z\in\mathbb R^{B\times128\times16\times16}
\]

Flatten 이후 Feature Dimension은

\[
128\times16\times16=32768
\]

이다.

## 2.1 A2-MLP128

**모델 구조**

```text
Input SD
  [B, 128, 16, 16]
        │
        ▼
      Flatten
        │
        ▼
     [B, 32768]
        │
        ▼
 Linear(32768, 128)
        │
        ▼
       ReLU
        │
        ▼
 Linear(128, 10)
        │
        ▼
     [B, 10]
       Logits
```

PyTorch 구현:

```python
import torch
import torch.nn as nn

class AuxiliaryMLP128(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(32768, 128),
            nn.ReLU(inplace=False),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(x)
```

**구조 설정**

| 항목 | 설정 |
|---|---|
| Input | `[B, 128, 16, 16]` |
| Flatten Dimension | 32,768 |
| Hidden Dimension | 128 |
| Activation | ReLU |
| Output | 10 Class Logits |
| Dropout | 없음 |
| BatchNorm / LayerNorm | 없음 |
| GAP | 없음 |
| Softmax Layer | 없음 |

Softmax는 Entropy 계산 또는 평가 시 Logits에 별도로 적용한다.

### 파라미터 수

첫 번째 Linear:

\[
32768\times128+128=4,194,432
\]

두 번째 Linear:

\[
128\times10+10=1,290
\]

총 파라미터:

\[
\boxed{4,195,722}
\]

### Forward FLOPs

MAC 1회 = 2 FLOPs 기준:

\[
2(32768\times128+128\times10)
\]

\[
\boxed{8.391\ \mathrm{MFLOPs/Sample}}
\]

Activation 및 기타 연산은 제외한 값이다.

---

## 2.2 A2-Linear

**모델 구조**

```text
Input SD
  [B, 128, 16, 16]
        │
        ▼
      Flatten
        │
        ▼
     [B, 32768]
        │
        ▼
 Linear(32768, 10)
        │
        ▼
     [B, 10]
       Logits
```

PyTorch 구현:

```python
class AuxiliaryLinear(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(32768, num_classes),
        )

    def forward(self, x):
        return self.classifier(x)
```

**구조 설정**

| 항목 | 설정 |
|---|---|
| Input | `[B, 128, 16, 16]` |
| Flatten Dimension | 32,768 |
| Hidden Layer | 없음 |
| Activation | 없음 |
| Output | 10 Class Logits |
| Dropout | 없음 |
| GAP | 없음 |
| Softmax Layer | 없음 |

### 파라미터 수

\[
32768\times10+10
\]

\[
\boxed{327,690}
\]

### Forward FLOPs

\[
2(32768\times10)
\]

\[
\boxed{0.655\ \mathrm{MFLOPs/Sample}}
\]

---

# 3. 예상 연산량 비교

기존 계산과 동일하게 Forward + Backward ≈ 3 × Forward FLOPs를 사용한다.

| 항목 | Residual | MLP128 | Linear |
|---|---:|---:|---:|
| Forward / Sample | 151.59M | 8.391M | 0.655M |
| Training / 3,000 Samples | 1.364T | 약 0.0755T | 약 0.00590T |
| 기존 Aux 대비 연산량 | 100% | **5.54%** | **0.43%** |
| Backbone 대비 추가 부담 | 26.2% | **약 1.45%** | **약 0.11%** |

추정 모델 연산량은 다음과 같다.

\[
F_{\mathrm{client}}
=
F_{\mathrm{backbone}}
+
F_{\mathrm{aux}}
\]

Client당 1라운드:

| 모델 | 전체 FLOPs | 1.5 TFLOPS 기준 연산시간 |
|---|---:|---:|
| Residual | 6.567T | 4.378초 |
| MLP128 | 약 5.279T | 약 3.519초 |
| Linear | 약 5.209T | 약 3.473초 |

이는 이상적인 FLOPs 기반 연산시간이며 실제 GPU Wall-clock Time이 아니다. 기타 Elementwise 연산, 메모리 접근 및 Optimizer 비용은 별도 측정하거나 기존 가상시간 모델과 일관되게 적용한다.

**주의:** MLP128은 연산량은 작지만 파라미터가 약 420만 개이므로, 파라미터 메모리와 Adam Optimizer State는 반드시 별도로 확인한다.

---

# 4. 공통 학습 환경

기존 A2와 동일한 실험 환경을 사용한다.

| 항목 | 설정 |
|---|---|
| Dataset | CIFAR-10 |
| Client 수 | 10 |
| Client당 학습 샘플 | 3,000 |
| Non-IID | Capacity-balanced Dirichlet α=0.1 |
| Client Backbone | ResNet-18 CIFAR Stem, Cut2 |
| Server Model | 기존 A2 Server Model |
| SD Shape | `[B, 128, 16, 16]` |
| Local Epoch | 1 |
| Batch Size | 128, 마지막 Batch 56 |
| Network Tiers | 10 / 50 / 100 Mbps |
| Client 배정 | 3 / 4 / 3 |
| Bandwidth Variation | 기존 ±10% |
| Server Scheduling | FCFS |
| Client Aggregation | 기존 FedAvg |
| Auxiliary Aggregation | 없음 |
| Training Rounds | 100 |
| Seed | 42 |
| Initial Warm-up | Round 1–2 Full SD |

모든 실험은 동일한 Data Split과 Network Trace를 사용한다.

---

# 5. 기존 C/D Controller 유지

이번 실험에서는 기존 A2의 Budget Control을 수정하지 않는다.

## 5.1 C — Time-Aware Controller

기존 C 업데이트 로직을 그대로 사용한다.

- 완료시간 기반 Budget Adjustment
- 기존 감소 방식
- 기존 10% 하한
- 기존 라운드당 변경 제한

양방향 C 또는 새로운 시간 예산 계산식을 도입하지 않는다.

## 5.2 D — Learning-Aware Controller

Auxiliary에서 계산한 정규화 Entropy를 사용한다.

\[
H_{i,j}
=
-\frac{\sum_{k=1}^{10}p_{i,j,k}\log p_{i,j,k}}{\log10}
\]

원시 Budget은 다음과 같다.

\[
\boxed{
\hat d_i^{(t)}
=
\frac1{N_i^{(t)}}
\sum_j\mathbb1[H_{i,j}^{(t)}>0.5]
}
\]

- 추가 예산 `+0.2` 없음
- 고정 D 하한 20% 없음
- 기존 A2의 EMA와 갱신 시점 유지
- 기존 A2의 변경량 제한 유지

MLP/Linear의 Entropy 분포에 따라 D Budget은 다르게 결정될 수 있다.

## 5.3 Final Budget

\[
\boxed{
r_i^{(t)}
=
\max(c_i^{(t)},d_i^{(t)})
}
\]

기존 C의 10% 하한 때문에 실제 최종 Budget은 현재 실험에서 10% 이하로 내려가지 않는다.

**중요:** 기존 A2 코드의 Controller 초기화, EMA 적용 기준, Round 1–2 Warm-up 및 Budget 적용 순서를 그대로 사용한다.

---

# 6. SD Selection 및 학습 방식

## 6.1 Entropy Top100

각 Client는 전체 Local Batch에 대해 Backbone Forward를 수행한다.

Auxiliary Logits로 Entropy를 계산하고, 최종 Budget에 따라 Entropy가 높은 샘플부터 선택한다.

\[
m_{i,b}^{(t)}
=
\left\lceil
B_{i,b}r_i^{(t)}
\right\rceil
\]

\[
\mathcal S_{i,b}
=
\operatorname{TopK}(H_{i,b},m_{i,b}^{(t)})
\]

Random Sampling은 사용하지 않는다.

## 6.2 Auxiliary 학습

전체 Local Batch를 이용해 CE Loss로 Auxiliary를 업데이트한다.

\[
\mathcal L_{\mathrm{aux}}
=
CE(A_i(\operatorname{detach}(z)),y)
\]

- 전체 Batch CE 사용
- Backbone으로 Auxiliary Gradient 전달 금지
- Auxiliary 파라미터만 업데이트
- Auxiliary는 Client별 독립 유지
- FedAvg 없음

Auxiliary의 Optimizer Type, Learning Rate, Weight Decay 및 Scheduler는 기존 A2와 동일하게 유지한다. 신규 모델을 위해 임의로 변경하지 않는다.

## 6.3 Server–Client 학습

선택된 SD만 서버에 전송한다.

- Server CE Loss 사용
- 기존 Server Forward/Backward 수행
- 선택 SD의 실제 Gradient 반환
- Client Backbone을 Server Gradient로 업데이트
- 기존 FedAvg 적용

**이번 실험에서 사용하지 않을 기능**

- Auxiliary–Server KD
- Gradient Alignment Loss
- Local Proxy Gradient
- Server-side SD Replay
- Auxiliary FedAvg
- 추가적인 Local Backbone CE Loss

이번 실험의 변경점은 Auxiliary Architecture뿐이다.

---

# 7. 정확도 평가 프로토콜

기존 A2의 Early-Exit 평가 방식을 동일하게 적용한다.

## 7.1 Test Dataset

- 전체 CIFAR-10 Test Set 사용
- 각 Test Sample은 정확히 하나의 Client에 배정
- Client별 학습 클래스 분포를 반영한 고정 Test Split
- 기존 A2에서 생성한 동일 Test Split 사용
- 실험 방법 및 Round에 따라 Test Split 변경 금지

## 7.2 평가 모델

Client \(i\)에서는 다음 모델을 사용한다.

- 라운드 종료 후 Global Client Backbone
- Client \(i\)의 Local Auxiliary
- 해당 라운드의 Server Model

## 7.3 Early-Exit Accuracy

\[
\hat y_i(x)=
\begin{cases}
\arg\max A_i(f_c(x)),&H_i(x)\leq0.5\\
\arg\max f_s(f_c(x)),&H_i(x)>0.5
\end{cases}
\]

전체 정확도:

\[
\boxed{
A_{\mathrm{EE}}
=
\frac{\sum_iN_{i,\mathrm{correct}}}
{\sum_iN_{i,\mathrm{test}}}
}
\]

Client별 정확도의 단순 평균은 사용하지 않는다.

## 7.4 필수 평가 지표

1. Early-Exit Accuracy — Primary
2. Full-Server Accuracy
3. Local-Only Accuracy
4. Server Offloading Ratio
5. Accepted Local Accuracy
6. Routed Server Accuracy
7. Client별 Early-Exit Accuracy
8. Class별 Accuracy

평가 중 모든 모델은 `eval()` 상태로 설정하고 Gradient 계산과 Model Update를 수행하지 않는다.

---

# 8. 실험군

| ID | Auxiliary Architecture | 기준 |
|---|---|---|
| A2-Residual | 기존 Residual Auxiliary | 기존 결과 재사용 |
| **A2-MLP128** | Flatten → 128 → 10 | 신규 학습 |
| **A2-Linear** | Flatten → 10 | 신규 학습 |

신규 두 모델은 각각 Seed 42, 100라운드를 실행한다.

기존 A2-Residual의 학습 결과는 재사용하되 평가·시간 계산 방식이 변경되었는지 확인한다.

**A2-Residual과 신규 모델 모두 동일한 가상시간 계산 정책을 적용해야 한다.**

---

# 9. 추가 연산비용 측정

이번 실험에서는 Auxiliary의 연산 효율성이 핵심이므로 다음 지표를 기록한다.

## 9.1 Model Complexity

- Trainable Parameter Count
- Model Weight Memory
- Auxiliary Forward FLOPs
- Auxiliary Backward Estimated FLOPs
- Auxiliary Training FLOPs per Round
- Adam Optimizer State Memory
- Peak Activation Memory (가능한 경우)

## 9.2 Simulated Time

기존 A2 가상시간 모델에 포함된 Auxiliary 계산비용을 신규 Auxiliary 구조에 맞게 변경한다.

\[
T_{\mathrm{aux},i}^{(t)}
=
\frac{F_{\mathrm{aux},i}^{(t)}}{P_i}
\]

여기서 \(P_i\)는 기존 실험에서 사용하는 Client 연산 성능이다.

- Client Backbone Compute Time 유지
- Auxiliary Compute Time 신규 모델 FLOPs로 변경
- Upload/Download Delay는 실제 선택 SD 수로 계산
- Server Compute Time은 실제 선택 SD 수 기준
- FCFS Server Queue Simulation 유지
- Aggregation 및 Model Exchange 비용 유지

Auxiliary 연산비용을 중복으로 계산하지 않는다.

---

# 10. 결과 분석

## 10.1 학습 성능 비교

- Accuracy vs. Round
- Early-Exit Accuracy vs. Simulated Time
- Full-Server Accuracy vs. Round
- Local-Only Accuracy vs. Round
- Last 10R Average Accuracy
- Best Accuracy
- Final Accuracy

## 10.2 TTA

기존 A2와 동일한 정의를 사용한다.

- 70% First / Stable TTA
- 75% First / Stable TTA
- 80% First / Stable TTA
- 85% First / Stable TTA

Stable TTA는 목표 정확도 이상을 3라운드 연속 유지하는 구간의 첫 라운드에 도달한 누적시간으로 계산한다.

미도달 시 Not Reached로 표시한다.

## 10.3 Entropy 변화

Round 1, 5, 10, 25, 50, 100에서 다음을 기록한다.

- Normalized Entropy Distribution
- Median Entropy
- 90th Percentile Entropy
- Fraction of Entropy > 0.5
- 실제 Client별 D Budget
- 최종 Applied Budget
- Test Server Offloading Ratio

특히 기존 Residual Auxiliary보다 MLP/Linear의 Entropy가 높아져서 전송량이 증가하는지 확인한다.

## 10.4 시스템 성능

- Cumulative Simulated Time
- Cumulative SD Upload Bytes
- Gradient Download Bytes
- Round Completion Time
- Client별 Completion Time
- Synchronization Idle Time
- Synchronization Idle Ratio
- Network Tier별 전송 비율

## 10.5 Server 기여도

동일 Test Set에서 다음을 비교한다.

\[
\Delta A_{\mathrm{server}}
=
A_{\mathrm{EE}}-A_{\mathrm{LocalOnly}}
\]

또한 Routed Server Samples에 대해 다음을 기록한다.

- Auxiliary Correct / Server Correct
- Auxiliary Correct / Server Wrong
- Auxiliary Wrong / Server Correct
- Auxiliary Wrong / Server Wrong

이를 통해 경량 Auxiliary가 Server Model과의 역할 분담을 어떻게 변화시키는지 확인한다.

---

# 11. 필수 시각화

다음 그래프를 생성한다.

1. Early-Exit Accuracy vs. Round
2. Early-Exit Accuracy vs. Simulated Time
3. Full-Server Accuracy vs. Round
4. Local-Only Accuracy vs. Round
5. Normalized Entropy Distribution
6. Fraction of Entropy > 0.5 vs. Round
7. SD Transmission vs. Round
8. Round Completion Time vs. Round
9. Synchronization Idle Ratio vs. Round
10. Auxiliary FLOPs / Parameters 비교
11. TTA Comparison
12. Client별 Accuracy 및 Offloading Ratio

가능하면 기존 A2 Results와 동일한 출력 파일명과 그래프 Style을 사용한다.

---

# 12. 구현 검증 항목

실험 실행 전에 다음을 검증한다.

- MLP128 출력 Shape이 `[B, 10]`인지 확인
- Linear 출력 Shape이 `[B, 10]`인지 확인
- Parameter Count가 각각 4,195,722 / 327,690인지 확인
- Auxiliary CE만 Backward했을 때 Backbone Gradient가 생성되지 않는지 확인
- Server Gradient를 통해 Backbone이 정상 업데이트되는지 확인
- Auxiliary 파라미터가 Client별로 독립적인지 확인
- Auxiliary FedAvg가 수행되지 않는지 확인
- Entropy Top100 Selection이 기존과 동일하게 적용되는지 확인
- C/D Budget 및 Warm-up 동작이 기존 A2와 일치하는지 확인
- 평가 시 Client별 Auxiliary가 올바르게 사용되는지 확인
- 연산시간 추정에서 Auxiliary FLOPs가 중복 계산되지 않는지 확인
- 학습 중 저장한 Checkpoint로 동일한 평가 결과를 재현할 수 있는지 확인

기존 A2의 핵심 학습 흐름을 변경하지 않는다.

---

# 13. 실험 완료 기준

실험 완료 후 다음 질문에 답할 수 있어야 한다.

**Q1.** Residual Auxiliary를 Linear 또는 MLP128로 교체하면 Client의 연산량이 얼마나 감소하는가?

**Q2.** 경량 Auxiliary에서도 Entropy 기반 SD Selection이 유효하게 작동하는가?

**Q3.** Auxiliary 구조 변경으로 Entropy 분포와 실제 SD 전송량이 어떻게 달라지는가?

**Q4.** Early-Exit Accuracy 및 Stable TTA를 기존 Residual Auxiliary 수준으로 유지할 수 있는가?

**Q5.** 경량 Auxiliary에서도 Local–Server 협력 모델의 성능이 유지되는가?

**Q6.** Client의 연산비용 절감이 실제 시뮬레이션 TTA 감소로 연결되는가?

---

# 14. 최종 목표

이번 실험은 **NA-SFL에 필요한 Auxiliary Classifier의 최소 모델 복잡도**를 확인하기 위한 Architecture Ablation이다.

최종적으로 다음 조건을 만족하는 Auxiliary 구조를 선정한다.

- Client의 추가 연산 부담 최소화
- 적절한 Entropy 기반 SD Selection 유지
- Local Classification 성능 보존
- Server-assisted Learning 유지
- Early-Exit Accuracy 및 TTA 경쟁력 확보

**우선 실행: A2-MLP128, A2-Linear / Seed 42 / 100R**

선정된 구조는 이후 다중 Seed 실험과 Auxiliary–Server Alignment 연구에서 활용한다.