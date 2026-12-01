# NA-SFL Phase 2.5 실험 명세서
## Entropy-Based SD Selection의 효과 및 Selection Bias 검증

### 1. 실험 배경

Phase 2에서는 전체 SD를 전송하는 Full 방식과 SD 약 20%를 선택하는 Random, Entropy, Local CE 방식을 비교하였다.

| Selection Method | Final Accuracy | Last 10R Average |
|---|---:|---:|
| Full SD | 48.02% | 46.652% |
| Random 20% | 36.90% | 35.920% |
| Entropy 20% | **44.30%** | **40.427%** |
| Local CE 20% | 23.07% | 21.090% |

Entropy Selection은 Random보다 높은 정확도를 달성한 반면, Local CE Selection은 정확도가 크게 감소하였다.

추가 분석에서는 Local CE Selection이 원본 데이터의 클래스 분포를 크게 왜곡하는 현상이 관찰되었다.

- Random: TV Distance 0.0221
- Entropy: TV Distance 0.1734
- Local CE: TV Distance 0.3811

그러나 클래스 분포 왜곡이 정확도 감소의 직접적인 원인인지는 확인되지 않았다.

따라서 Phase 3의 Client별 SD 전송 비율 최적화에 앞서, Entropy 기반 SD Selection의 효과와 Random Sampling을 혼합할 필요성을 검증한다.

### 2. 실험 목적

**목적 1 — Entropy Selection의 효과 재검증**

동일한 SD 전송 예산에서 Entropy Selection이 Random보다 우수한 학습 성능을 제공하는지 확인한다.

**목적 2 — Random Mixing의 효과 검증**

Entropy가 높은 샘플만 선택하는 것보다 일부 샘플을 Random으로 선택하는 것이 학습 성능과 데이터 분포 유지에 유리한지 확인한다.

**목적 3 — Selection Bias와 학습 성능의 관계 분석**

Selection Method에 따라 발생하는 클래스 분포 왜곡, 선택된 샘플의 특성 및 최종 정확도 사이의 관계를 분석한다.

### 3. 실험 환경

기존 Phase 2 실험 환경을 유지한다.

| 항목 | 설정 |
|---|---|
| Framework | NA-SFL v6 + Phase 2 Selective SD |
| Dataset | CIFAR-10 |
| Model | 기존 CIFAR 3×3 stem ResNet18 |
| Cut Layer | 2 |
| SD Shape | [B, 128, 16, 16] |
| Client 수 | 10 |
| Client별 Dataset | 3,000 samples |
| Non-IID | Dirichlet α = 0.1, capacity-balanced |
| Local Epoch | 1 |
| Batch Size | 128 (마지막 56) |
| Training Rounds | 20 |
| Optimizer | 기존 Adam 설정 유지 |
| Auxiliary Classifier | Phase 1 Residual B |
| Auxiliary Update | 전체 Batch의 Local CE, 독립 Optimizer |
| Client Backbone Update | 선택된 SD의 Server Gradient만 사용 |
| Server Update | 선택된 SD의 Mean CE |
| Seed | 기존 42 및 추가 Seed |

Auxiliary Classifier의 Gradient는 Client Backbone에 전달하지 않는다.

기존 Phase 2와 동일하게 Auxiliary Classifier는 독립적으로 학습하고, 선택된 SD에 대해서만 Server Model과 Client Backbone을 업데이트한다.

### 4. 실험 조건

모든 Partial 조건에서 SD 전송 비율을 약 20%로 고정한다.

| 실험 | Selection Policy | Entropy | Random |
|---|---|---:|---:|
| A | Full SD | - | - |
| B | Random 20% | 0% | 100% |
| C | Entropy 20% | 100% | 0% |
| E | Entropy 80% + Random 20% | 80% | 20% |
| F | Entropy 50% + Random 50% | 50% | 50% |

Entropy와 Random 비율은 **서버로 전송하는 20% SD 예산 내부의 구성 비율**을 의미한다.

예를 들어 원본 Batch가 128이고 선택 예산이 26개인 경우:

- E: Entropy Top-21개 + 나머지 미선택 샘플에서 Random 5개
- F: Entropy Top-13개 + 나머지 미선택 샘플에서 Random 13개

Batch가 56인 경우에도 기존 Phase 2와 동일한 총 12개를 선택한다.

각 비율의 정수 변환은 사전에 정의한 동일한 반올림 규칙을 사용한다.

**중요:** Random Sampling은 Entropy로 이미 선택한 샘플을 제외한 나머지에서 중복 없이 수행한다.

Phase 2의 Local CE 20% 결과는 기존 결과를 참고하며 이번 추가 학습 조건에는 포함하지 않는다.

### 5. 실험 구현 요구사항

기존 Phase 2 구현을 재사용하고 Selection Policy만 추가한다.

1. 모든 샘플을 Client Model 및 Auxiliary Classifier에 통과시킨다.
2. Auxiliary Classifier의 Pre-step Logits으로 샘플별 Entropy를 계산한다.
3. 설정된 비율에 따라 Entropy Top-k 샘플을 선택한다.
4. 남은 전송 예산을 미선택 샘플 중 Random Sampling으로 채운다.
5. 선택된 SD만 Server Model에 전송한다.
6. Server는 선택된 SD에 대해 Forward/Backward를 수행한다.
7. 반환된 Server Gradient로 Client Backbone을 업데이트한다.
8. Auxiliary Classifier는 전체 Batch의 Local CE를 이용해 독립적으로 업데이트한다.

기존의 FCFS Scheduling, Optimizer, FedAvg, Batch 순서, 데이터 증강 및 서버 업데이트 방식을 변경하지 않는다.

Random Sampling에는 기존 Phase 2와 같이 독립적인 난수 생성기를 사용하여 학습 및 데이터 증강 RNG에 영향을 주지 않도록 한다.

### 6. 평가 지표

#### 6.1 학습 성능

- Global Test Accuracy vs. Round
- Final Test Accuracy
- Best Test Accuracy 및 해당 Round
- Last 5 / Last 10 Rounds 평균 정확도
- Test Loss vs. Round
- Auxiliary Classifier Accuracy vs. Round

Global Test는 기존과 동일하게 전체 Client + Server 경로로 수행한다.

#### 6.2 Selection Bias

- 선택된 SD의 클래스 분포
- 원본 데이터와 선택된 데이터 사이의 Total Variation Distance
- Client별 Class Selection Rate
- Minority/Majority Class Selection Rate
- Client–Class Coverage
- 선택된 샘플과 미선택 샘플의 평균 Local CE 및 Entropy

특히 Random Mixing 비율을 증가시킬수록 TV Distance가 감소하는지 확인한다.

#### 6.3 통신 및 연산량

- Client별 SD 전송 개수
- Round별 총 SD 전송 개수
- 누적 SD Upload Bytes
- 누적 Gradient Download Bytes
- Server가 학습한 총 샘플 수
- 실제 학습 시간(참고용)

실제 학습 시간은 기록하되, 네트워크 시뮬레이션을 수행하지 않으므로 이를 최종 TTA 개선 결과로 해석하지 않는다.

### 7. 재현성 검증

기존 Phase 2가 단일 Seed 42로 수행되었으므로, 추가 Seed를 이용하여 주요 결과의 재현성을 확인한다.

실험 부담을 줄이기 위해 두 단계로 진행한다.

**Step 1 — Selection Policy 비교**

기존 Seed 42에서 E, F를 추가 실행한다.

기존 A/B/C 결과는 재사용한다.

이 단계에서는 Random Mixing에 따른 성능 변화의 방향을 확인한다.

**Step 2 — 주요 결과 재현**

추가 Seed 2개에서 A, B, C 및 Step 1에서 성능이 가장 좋았던 Mixing Policy를 실행한다.

권장 추가 Seed: 43, 44

총 3개 Seed에서 각 조건의 Final Accuracy, Last 10R 평균 및 TV Distance의 평균과 표준편차를 보고한다.

단, FCFS 실행 순서 차이가 결과에 영향을 줄 수 있으므로 이를 기록하고 Seed 간 변동과 함께 해석한다.

### 8. 결과 분석 및 판단 기준

| 관측 결과 | 해석 |
|---|---|
| Entropy가 Random보다 지속적으로 우수 | Entropy 기반 SD Selection의 유효성 강화 |
| Mixing이 Entropy보다 우수 | Importance와 Random Exploration의 결합 필요성 |
| Mixing이 Entropy보다 낮음 | 현재 조건에서는 순수 Entropy Selection이 유리할 가능성 |
| Mixing으로 TV는 감소하지만 Accuracy 변화가 없음 | 클래스 분포 유사도만으로 성능을 설명하기 어려움 |
| Seed별 성능 순위가 크게 달라짐 | Selection Policy의 안정성 및 재현성 추가 검증 필요 |

TV Distance와 Accuracy 사이의 상관관계만으로 Selection Bias가 정확도 변화의 원인이라고 단정하지 않는다.

### 9. 최종 산출물

**비교 결과**

- 정책별 Accuracy Summary CSV
- Seed별 Accuracy Summary CSV
- Selection Bias Summary CSV
- SD Transmission Summary CSV

**그래프**

1. Round vs. Global Test Accuracy
2. Selection Policy별 Final / Best / Last 10R Accuracy
3. Round vs. Auxiliary Accuracy
4. Policy별 TV Distance
5. Minority / Majority Class Selection Rate
6. Entropy Mixing Ratio vs. Test Accuracy
7. Entropy Mixing Ratio vs. TV Distance

모든 실험의 설정, Random Seed, 선택된 Index, 학습 로그 및 평가 결과를 별도 디렉터리에 저장한다.

기존 Phase 1/2 결과와 구현 파일은 변경하거나 덮어쓰지 않는다.

### 10. Phase 2.5 완료 기준

다음 사항이 확인되면 Phase 2.5를 완료한다.

- Entropy와 Random Mixing 비율에 따른 성능 비교 완료
- Entropy Selection의 Random 대비 성능 개선 재현 여부 확인
- Selection Bias와 성능 변화의 관계 분석 완료
- 후속 Phase 3에서 사용할 기본 Selection Policy 결정

Phase 2.5에서는 SD 전송 비율을 최적화하거나 Network-Aware Allocation을 구현하지 않는다.

**최종 목표는 Phase 3에서 사용할 SD Selection Policy를 실험적으로 결정하는 것이다.**