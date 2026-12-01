# NA-SFL — Phase 1: Auxiliary Network 기반 SD 난이도 예측 검증

## 1. 실험 목적

본 실험의 목적은 Split Federated Learning(SFL)에서 Client의 Auxiliary Network가 예측한 샘플 난이도가 실제 Server Model의 샘플 난이도와 얼마나 일치하는지 검증하는 것이다.

향후 연구에서는 각 Client가 전체 Mini-batch 중 서버로 전송할 SD 개수를 최적화하고, 정해진 예산 안에서 학습에 유용한 SD를 선택할 계획이다.

이를 위해 먼저 아래 가정을 검증한다.

**가설 H1:** Auxiliary Network의 Classification Loss가 높은 샘플일수록 Server Model의 Classification Loss도 높을 것이다.

**가설 H2:** Auxiliary Network의 Entropy 또는 Classification Loss를 이용하면 무작위 선택보다 Server가 어려워하는 샘플을 효과적으로 식별할 수 있다.

**가설 H3:** GAP+Linear보다 표현력이 높은 Residual Auxiliary Network가 Server 난이도를 더 정확하게 예측할 것이다.

이번 실험은 위 가설들을 분석하기 위한 진단 실험이다. 실제 SD 선택이나 전송량 최적화는 수행하지 않는다.

---

## 2. 실험 환경

### Dataset 및 Model

| 항목 | 설정 |
|---|---|
| Dataset | CIFAR-10 |
| Backbone | ResNet18 |
| Stem | CIFAR-10용 기존 3×3 Stem |
| Cut Layer | 기존 Cut2 |
| Cut-layer SD | `[B, 128, 16, 16]` |
| Data Distribution | Non-IID Dirichlet α=0.1 |
| Random Seed | 42 |
| 학습 라운드 | 20R |
| Mini-batch | 128 |
| Client 수 | 기존 10 Client 설정 유지 |
| Base Optimizer | 기존 SplitFed 설정 유지 |

Data Split, Model Initialization, Optimizer, Learning Rate, Weight Decay, FedAvg 등은 기존 ResNet18 기반 SplitFed 구현을 재사용한다.

새로운 데이터 분할이나 데이터 전처리를 임의로 추가하지 않는다.

### 시스템 설정

이번 Phase 1에서는 다음 기능을 모두 비활성화한다.

- Network Simulation
- Compute Simulation
- SD Partial Transmission
- Prototype
- Gradient Estimation
- 2 In-flight Pipeline
- Server Multi-update
- Adaptive Scheduling

기본적인 SplitFedV2 학습 구조를 사용한다.

**모든 Client는 SD 100%를 Server에 전송한다.**

서버는 기존과 동일하게 Server CE를 계산하고 실제 Cut-layer Gradient를 Client에 반환한다.

---

## 3. Auxiliary Network 구조

기존 ResNet18 Client Model의 Cut Layer에 서로 다른 두 개의 Auxiliary Network를 연결한다.

두 모델 모두 동일한 SD를 입력받지만, 별도 파라미터와 별도 Optimizer로 학습한다.

### Auxiliary A — GAP + Linear

가장 단순한 기준선이다.

```python
class LinearAux(nn.Module):
    def __init__(self, channels=128, num_classes=10):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(channels, num_classes)

    def forward(self, z):
        z = self.pool(z).flatten(1)
        return self.fc(z)
```

구조:

`SD → Global Average Pooling → Linear(128, 10)`

### Auxiliary B — Residual Auxiliary Network

GAP+Linear보다 표현력이 높은 Auxiliary Network다.

```python
class ResidualAux(nn.Module):
    def __init__(self, channels=128, num_classes=10):
        super().__init__()
        self.block = BasicBlock(
            in_planes=channels,
            planes=channels,
            stride=1,
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(channels, num_classes)

    def forward(self, z):
        z = self.block(z)
        z = self.pool(z).flatten(1)
        return self.fc(z)
```

구조:

`SD → ResNet BasicBlock(128→128) → GAP → Linear(128,10)`

기존 ResNet18 구현의 BasicBlock 인터페이스에 맞게 생성자 인자를 조정한다.

- BasicBlock은 3×3 Convolution 2개로 구성한다.
- Channel 수와 Spatial Resolution을 유지한다.
- Residual Shortcut은 Identity다.
- Auxiliary Network의 BatchNorm은 해당 Auxiliary Network에서만 관리한다.
- 추가 분류 Head 이외의 Server Model 구조를 변경하지 않는다.

두 Auxiliary Network는 각 Client에 개별적으로 존재한다.

**Auxiliary Network끼리 FedAvg하지 않는다.** Client별 Non-IID 데이터에 따른 난이도 판단 차이를 분석하기 위해 Client별 모델을 유지한다.

기존 Client Backbone의 FedAvg는 정상적으로 수행한다.

---

## 4. 학습 방식

### 핵심 원칙

**Auxiliary Network의 Loss가 Client Backbone을 업데이트해서는 안 된다.**

즉, 이번에는 두 Auxiliary Network를 난이도 측정용으로만 학습한다.

### Forward

Client가 Mini-batch를 입력받아 SD를 생성한다.

\[
Z=f_c(X;\theta_c)
\]

Server에는 기존과 동일하게 전체 SD를 전송한다.

Auxiliary Network에는 `Z.detach()`를 전달한다.

\[
P_A=f_A(\operatorname{detach}(Z))
\]

\[
P_B=f_B(\operatorname{detach}(Z))
\]

### Loss

각 Auxiliary의 Loss:

\[
L_A=\mathrm{CE}(P_A,Y)
\]

\[
L_B=\mathrm{CE}(P_B,Y)
\]

Server의 Loss:

\[
L_S=\mathrm{CE}(f_s(Z),Y)
\]

### Parameter Update

| 모델 | 업데이트에 사용하는 Gradient |
|---|---|
| Client Backbone | Server CE Gradient만 |
| Server Model | Server CE Gradient |
| Auxiliary A | Auxiliary A의 Local CE |
| Auxiliary B | Auxiliary B의 Local CE |

Auxiliary A와 B의 Optimizer는 Client 및 Server Optimizer와 분리한다.

Auxiliary Optimizer는 우선 기존 Adam 설정과 동일한 Learning Rate 및 Weight Decay를 사용한다.

두 Auxiliary는 동일한 SD와 Label로 학습한다.

Auxiliary 학습에서 생성된 Gradient가 Client Backbone이나 Server Model의 Gradient에 합산되지 않도록 한다.

Server의 Job별 업데이트 순서와 기존 Client 업데이트 주기를 변경하지 않는다.

### 기존 SplitFed 학습과의 일치성

Auxiliary Network를 추가해도 Backbone과 Server Model은 원래 SplitFed와 동일한 Loss 및 업데이트 경로를 사용해야 한다.

실험 시 Random Number Generator의 상태나 초기화 순서 변화 때문에 기존 학습 경로가 달라지지 않도록 주의한다.

Auxiliary 초기화와 학습 과정은 가능하면 별도 RNG Stream을 사용한다.

---

## 5. Phase 1 진단 데이터 수집

가장 중요한 부분이다.

각 샘플에 대해 Auxiliary A, Auxiliary B, Server의 출력 정보를 수집한다.

세 모델의 결과는 **동일한 SD, 동일한 Label, 동일한 학습 시점**에서 측정해야 한다.

모든 Logits와 Loss는 해당 Mini-batch의 Optimizer Step 이전 값으로 기록한다.

### 5.1. 샘플별 기록 항목

각 샘플 \(j\)에 대해 다음을 기록한다.

| 항목 | 설명 |
|---|---|
| Round | Global Round |
| Client ID | 해당 Client |
| Sample ID | 원본 Dataset의 고유 Index |
| Label | 실제 클래스 |
| Aux A Prediction | Aux A의 예측 클래스 |
| Aux B Prediction | Aux B의 예측 클래스 |
| Server Prediction | Server 예측 클래스 |
| Aux A CE | 샘플별 Local CE |
| Aux B CE | 샘플별 Local CE |
| Server CE | 샘플별 Server CE |
| Aux A Entropy | Softmax Entropy |
| Aux B Entropy | Softmax Entropy |
| Server Entropy | Softmax Entropy |
| Aux A Confidence | 최대 Softmax 확률 |
| Aux B Confidence | 최대 Softmax 확률 |
| Server Confidence | 최대 Softmax 확률 |

CE는 `reduction="none"`으로 얻은 샘플별 값을 사용한다.

Optimizer 업데이트에는 기존 Mean CE를 유지한다.

진단 파일은 CPU로 이동한 값만 저장하고 계산 그래프를 보존하지 않는다.

### 5.2. Gradient 진단

진단용 Round:

`[1, 5, 10, 15, 20]`

해당 Round의 일부 고정 Mini-batch에서 다음 Gradient를 계산한다.

\[
g_A=\frac{\partial L_A}{\partial Z}
\]

\[
g_B=\frac{\partial L_B}{\partial Z}
\]

\[
g_S=\frac{\partial L_S}{\partial Z}
\]

측정 지표:

- Aux A Gradient vs. Server Gradient Cosine Similarity
- Aux B Gradient vs. Server Gradient Cosine Similarity
- Gradient Norm Ratio
- 음의 Gradient Cosine 비율

이때 Auxiliary Gradient는 `detach()`된 별도의 Cut-layer 입력 Tensor에 대한 Gradient로 계산한다.

**실제 Client Backbone에는 적용하지 않는다.**

Gradient 진단 때문에 Server Optimizer Step이 추가되거나 BatchNorm 통계가 추가로 갱신되어서는 안 된다.

Server의 BatchNorm이 Batch 내 샘플들을 결합할 수 있으므로, Mean CE에서 얻은 샘플별 Cut-gradient Slice를 독립적인 단일 샘플 Gradient라고 해석하지 않는다.

Gradient 계산 오버헤드가 크면 해당 Round의 소수 고정 Batch에서만 수행한다.

---

## 6. 분석 지표

### 6.1. Local CE vs. Server CE 상관관계

각 Auxiliary의 CE Loss와 Server CE Loss 사이 Spearman Correlation을 계산한다.

\[
\rho_A
=
\operatorname{Spearman}(L_A,L_S)
\]

\[
\rho_B
=
\operatorname{Spearman}(L_B,L_S)
\]

측정 단위:

- 전체 Client를 통합한 상관계수
- Client별 상관계수
- Round별 상관계수

전체 데이터만 합쳐 계산하면 Client 간 난이도 차이가 상관관계를 왜곡할 수 있으므로 Client별 결과를 반드시 별도로 보고한다.

### 6.2. 어려운 샘플 탐지 성능

실제 Server CE 기준으로 어려운 샘플 상위 20%를 정의한다.

\[
\mathcal H_S
=
\operatorname{Top}_{20\%}(L_S)
\]

Auxiliary CE 기준 상위 20%:

\[
\mathcal H_A
=
\operatorname{Top}_{20\%}(L_A)
\]

서버가 어려워하는 샘플을 얼마나 잘 찾는지 측정한다.

\[
\mathrm{Recall@20\%}
=
\frac{|\mathcal H_A\cap\mathcal H_S|}
{|\mathcal H_S|}
\]

Auxiliary B와 Entropy 기준도 동일하게 계산한다.

비교 대상:

- Random Selection
- Aux A CE
- Aux A Entropy
- Aux B CE
- Aux B Entropy

동일한 전송 예산을 가정하므로 Top-k는 각 Client의 Mini-batch 내에서 계산한다.

서로 다른 Client의 점수를 하나의 Global Ranking으로 섞어 선택하지 않는다.

Random Selection은 여러 번 반복해 평균과 표준편차를 기록한다.

참고로 상위 20% 집합을 독립적으로 무작위 선택한다면 Recall의 기대값은 약 20%다.

### 6.3. Auxiliary의 과신 문제

Entropy만으로 선택하면 Confidence가 높지만 오답인 샘플을 놓칠 수 있다.

다음 지표를 측정한다.

- Local Accuracy
- Server Accuracy
- 낮은 Entropy 구간에서 Local 오답 비율
- Local은 정답이지만 Server가 오답인 비율
- Local은 오답이지만 Server는 정답인 비율
- Client별/클래스별 과신 비율

특히 Non-IID 환경에서 특정 Client의 Auxiliary Network가 소수 클래스에 대해 과신하는지 확인한다.

### 6.4. Auxiliary 구조 비교

Auxiliary A와 B에 대해 다음을 비교한다.

- Local Accuracy
- Local CE
- Server CE와의 Spearman Correlation
- Server Hard Sample Recall@20%
- Entropy 기반 Hard Sample Recall@20%
- Cut-gradient Cosine
- 추가 파라미터 수
- Auxiliary Forward/Backward 실제 실행시간
- 추가 Peak GPU Memory

**Local Accuracy가 높다고 무조건 더 좋은 Auxiliary라고 판단하지 않는다.**

이번 실험의 가장 중요한 평가 기준은 Server 난이도 예측 성능이다.

---

## 7. 실험 실행

### Phase 1-A: 구현 및 검증

다음 항목을 우선 확인한다.

1. Aux A 및 Aux B의 Forward Shape 테스트
2. Client Backbone으로 Local CE Gradient가 전달되지 않는지 확인
3. 두 Auxiliary의 Optimizer State가 독립적인지 확인
4. 모든 SD가 Server로 전송되는지 확인
5. 기존 Server CE 학습 및 Client FedAvg가 정상 작동하는지 확인
6. Auxiliary 추가 전후 동일 조건에서 Base Model의 업데이트 경로가 유지되는지 확인

가능하면 동일 초기 상태와 Batch로 Auxiliary OFF/ON을 1 Step 실행한 뒤 Client 및 Server 파라미터 차이를 비교한다.

Auxiliary의 RNG 사용으로 인해 데이터 순서 등이 달라지지 않도록 한다.

### Phase 1-B: 실제 학습

20라운드를 실행한다.

동일 학습 실행에서 다음 모델을 유지한다.

- Client Backbone
- Shared Server Model
- Client별 Aux A
- Client별 Aux B

각 Auxiliary는 개별적으로 학습하지만 원래 SplitFed 학습에는 영향을 주지 않는다.

Network 및 Compute Simulation을 호출하지 않는다.

실제 GPU 학습시간을 기록할 수는 있으나 이번 Phase의 TTA 평가에는 사용하지 않는다.

### Phase 1-C: 결과 분석

Round별 난이도 예측 능력의 변화를 확인한다.

특히 다음 질문에 답해야 한다.

1. 학습 초기에는 Auxiliary가 Server 난이도를 거의 예측하지 못하는가?
2. 학습이 진행되면서 상관관계가 높아지는가?
3. Aux B가 Aux A보다 Server Hard Sample을 더 잘 탐지하는가?
4. Entropy보다 Local CE가 더 좋은 선택 기준인가?
5. Non-IID로 인해 일부 Client에서 예측 성능이 크게 나빠지는가?
6. Local CE Gradient와 Server CE Gradient 사이에 충돌이 관찰되는가?

---

## 8. 결과물

### CSV

- `training_accuracy.csv`
- `auxiliary_metrics_per_round.csv`
- `auxiliary_metrics_per_client.csv`
- `sample_difficulty_probe.csv`
- `hard_sample_recall.csv`
- `gradient_alignment.csv`

파일에는 Seed, Round, Client ID, Auxiliary Type을 명확히 포함한다.

### 그래프

1. Round vs. Server Accuracy / Aux A Accuracy / Aux B Accuracy
2. Round vs. Local–Server CE Spearman Correlation
3. Round vs. Hard Sample Recall@20%
4. Local CE vs. Server CE Scatter Plot (Aux A/B 별도)
5. Entropy vs. Server CE Scatter Plot
6. Gradient Cosine Distribution (Aux A/B 비교)
7. Client별 Hard Sample Recall@20%

### 최종 보고서

다음 질문에 대한 명확한 결론을 작성한다.

**Q1. Auxiliary Network를 이용해 Server가 어려워하는 샘플을 효과적으로 탐지할 수 있는가?**

**Q2. GAP+Linear와 Residual Auxiliary Network 중 어떤 구조가 적절한가?**

**Q3. 이후 SD 선택에 Entropy와 Local CE 중 어떤 점수를 사용하는 것이 타당한가?**

결과에서 상관관계가 낮거나 Random Selection 대비 개선이 없다면, 해당 가정이 지지되지 않는다고 명시한다.

---

## 9. 실험 범위 및 금지사항

이번 작업은 **Phase 1 진단에 한정**한다.

다음 기능은 구현하거나 실행하지 않는다.

- 실제 Entropy 기반 SD 선택
- 전송 비율 최적화
- SD Upload 생략
- Server Gradient Estimation
- Prototype
- Client–Server Knowledge Distillation
- Auxiliary Loss를 이용한 Client Backbone 업데이트
- 새로운 네트워크·연산 시뮬레이션
- 100라운드 자동 실행

기존 NA-SFLv1~v7 코드와 실험 결과를 보존한다.

별도의 Phase 1 실행 옵션과 결과 디렉터리를 생성한다.

**최종 목표는 Auxiliary Network의 분류 정확도를 높이는 것이 아니라, Auxiliary가 Server에서 학습해야 할 샘플을 얼마나 정확하게 식별하는지 검증하는 것이다.**