# HASFL 논문 기반 구현 준비 명세

최초 작성: **2026-11-19 (Asia/Seoul)**. 대상은 사용자 첨부 **HASFL.pdf**, Zheng Lin 등의 *HASFL: Heterogeneity-aware Split Federated Learning over Edge Computing Systems*, arXiv:2506.08426v1이다.

**구현 준비 완료, 학습기·최적화기 구현 및 GPU 실행은 아직 하지 않았다.** 기존 코드 재사용 범위, 학습 상태와 수식의 계약, 미명시 항목, 구현 순서·검증 기준을 정리했다. 현재 완료된 Phase D와 VGG5/PipeSFL 환경은 보존한다. [준비 상태](../../../src/results/20261119_hasfl_paper_preparation/status.json).

## 1. 원문과 이번 작업의 범위

- 첨부 원본: [보관 PDF](../../../research/20261119_hasfl_paper/HASFL.pdf), **16쪽 / 2,029,412bytes**, SHA256 `d2f9a9d4f388ae63e645ff9377b0f912c42e472749d6c50824adf6f7870d5b88`.
- PDF metadata의 arXivID는 `2506.08426v1`이다. [manifest](../../../src/results/20261119_hasfl_paper_preparation/paper_manifest.json) · [페이지별 추출문](../../../src/results/20261119_hasfl_paper_preparation/paper_layout.txt). pypdf layout 추출에 회전된 도표 텍스트 경고가 있어, 수식과 표는 같은 버전의 [공식 HTML](https://arxiv.org/html/2506.08426v1)·[공식 PDF](https://arxiv.org/pdf/2506.08426v1)도 대조했다. 그림의 픽셀에서 성능 수치를 역추출하지 않았다.
- 아래 쪽수·수식 번호는 **첨부 PDF 기준**이다. HTML 자동 번호 일부가 PDF와 다르므로 PDF 식(49)/(50)과 HTML의 같은 식 번호를 혼동하지 않는다.
- [이전 저장소 검토](../02-hasfl-baseline-review/README.md)의 `amoayedikia/hasfl`은 다른 일반 FL 연구다. 그 코드를 HASFL 학습기에 가져오지 않는다.
- 이번 결과는 논문과 코드의 읽기·설계·스칼라 제어 확인이다. 알고리즘 수치 동등성·수렴·속도·GPU 메모리 검증 결과는 없다.

기계 판독 자료: [paper_contract.json](../../../src/results/20261119_hasfl_paper_preparation/paper_contract.json) · [수식 위치](../../../src/results/20261119_hasfl_paper_preparation/equation_map.json) · [모듈·의존 순서](../../../src/results/20261119_hasfl_paper_preparation/implementation_plan.json). 이 JSON들은 실행 가능한 학습 config가 아니다.

## 2. 반드시 보존할 알고리즘 동작

### 2.1 round·집계·샘플 수

PDF p4–5, 식(4)–(7), Algorithm 1에 따라 **한 training round는 Client마다 한 미니배치를 사용하는 한 번의 split update**다. 현재 코드의 한 round는 Client마다3,000장을 방문하는 epoch이므로 단위가 다르다.

모든 Client가 round 시작의 동일한 서버 공통 파라미터에서 자신의 mean-CE gradient를 구한다. 서버 공통 부분은

`g_common = (1/N) × Σ_i grad(mean_CE_i)`

로 **round당 한 번** 갱신한다. `Σ_i sum_CE_i / Σ_i b_i`로 단순 concat하면 batch가 큰 Client에 가중치가 실려 식(4)와 달라진다. 예를 들어 batch2/6, local mean-gradient2/6이면 논문식은4, sample 가중평균은5다.

Client prefix와 Client별 server middle의 gradient는 각자의 local mean 기준이다. common gradient만1/N로 평균한다. 전체 loss를1/N로 나눈 뒤 private gradient까지 같은 크기로 적용하면 식(5)/(6)의 local update와 달라진다. 현재 `SFLV2Server.process()`처럼 각 SD 직후 공유 서버의 optimizer를 step하지 않는다.

Client 전용 부분 전체는 **I micro-round마다 동등 Client 가중치1/N로 평균**한다. 논문 Table I의 I는15다. b_i나 해당 구간의 방문 수를 가중치로 쓰는 기존 FedAvg를 그대로 호출하지 않는다. SGD 형태의 식을 기준으로 구현하며, Adam 적용은 별도 변형으로 표기한다.

### 2.2 hetero-cut에서의 모델 소유

Client i의 cut을 l_i, 전체 cut의 최댓값을 L_c=max_i(l_i)라 둔다.

| canonical 구간 | 소유·동기화 |
|---|---|
| 시작~l_i | Client i의 실제 prefix |
| l_i 다음~L_c | edge server에 있는 Client i 전용 middle |
| L_c 다음~모델 끝 | 전 Client가 공유하는 common suffix |

Client별 `prefix + middle`을 합치면 언제나 같은 모양의 canonical prefix(~L_c)가 된다. 이를 식(7)처럼 평균한다. 서로 다른 길이의 Client state만 직접 평균하면 안 된다. shallow Client에 더 긴 server middle이 생기는 실제 구간 분할을 기준으로 구현한다.

common suffix의 파라미터는 하나를 공유할 수 있지만, 각 Client의 forward/backward가 끝날 때까지 같은 버전을 유지해야 한다. 순차 실행으로 메모리를 줄여도 common step은 마지막 gradient가 모인 뒤 한 번이다. cut gradient 역시 그 갱신 전 버전에서 구한다.

### 2.3 cut 변경과 평가

cut 변경은 미처리 graph·SD·gradient가 없는 집계 경계에서만 적용한다. **이전 ownership으로 상태를 assemble→평균→다음 cut으로 분배**한다. solver가 next plan을 미리 계산해도 새 cut을 먼저 적용하여 기존 graph/state를 잃어버리면 안 된다.

I 경계 사이의 Test는 `mean_i(private_prefix_i) + common_suffix`로 만든 **평가용 복사본**으로 수행하는 방안을 제안한다. 이는 논문의 가상 평균 모델과 대응시키기 위한 구현 선택이며 원문에 구체적인 Test 조립 절차가 명시된 것은 아니다. 평가 때문에 학습 Client를 동기화하거나 optimizer를 reset하지 않는다.

BN running mean/variance와 counter는 gradient 평균 식에서 정하지 않는다. Client별 임시 running buffer를 분리하고 경계에서 어떻게 commit/평균할지 명시해야 한다. 기존 floating-buffer 평균·정수counter max를 재사용하는 방안은 프로젝트 선택으로 기록한다. BN까지 합친 단일 concat forward와 Client별 forward가 수치적으로 같다고 주장하지 않는다.

## 3. 구현할 수식과 solver

### 3.1 cost table

각 안전한 cut j마다 다음을 실제 선택 모델 기준으로 준비한다. 단위는 FLOPs, FLOPs/s, **bits**, bits/s로 고정한다.

| 기호 | 의미·주의점 |
|---|---|
| ρ_j, ω_j | 첫 j구간의 누적 forward/backward FLOPs/sample |
| ψ_j, χ_j | cut 경계의 activation/gradient bits/sample |
| δ_j | Client prefix 모델 bits; parameter와 BN buffer 포함 범위를 기록 |
| ψ̃_j, χ̃_j | 첫 j구간의 모든 보존 activation/gradient 크기의 누적 합; 경계 tensor 하나와 다름 |
| ϑ̃_j | 누적 optimizer-state bits; loss gap ϑ와 다른 변수 |
| υ_c,i | Client별 memory limit bits |
| G²_j, σ²_j | canonical 구간별 gradient second moment/variance 계수 |

ρ_L−ρ_j 및 ω_L−ω_j가 서버 suffix 비용이다. 이전 cut2 하나의 profile을 다른 cut에 복사하지 않는다. 기존 FX/meta FLOPs 계산 관례는 재사용할 수 있지만 backward=2×forward는 프로젝트 근사이며 논문이 측정한 정확한 backward 값은 아니다. SGD 비용도 Adam14 FLOPs/parameter를 승계하지 않는다.

논문 식(29)는 activation만 다룬다. 실제 labels·buffer·모델 이동·프레이밍의 논리 bytes는 별도로 기록하고, 우리 실행 시간에서 포함한 추가 비용과 논문식 근사를 구분한다.

### 3.2 시간 모델

PDF p8–10, 식(28)–(40):

`T_S = max_i(ClientF_i + SDUpload_i) + Σ_i ServerFB_i + max_i(GradientDL_i + ClientB_i)`

`Λ_middle = N × max_i(prefix_model_bits_i) − Σ_i(prefix_model_bits_i)`

`T_A = max(ClientModelUL_i, MiddleUL) + max(ClientModelDL_i, MiddleDL)`

정적 plan의 누적 시간은 `R×T_S + floor(R/I)×T_A`다. 동적 plan은 각 실제 round의 비용과 실제 I 경계의 이동 비용을 더한다. solver에서만 사용하는 `T_A/I` 근사를 실행 로그의 실제 집계 횟수로 바꾸어 쓰지 않는다.

논문 시간식은 **모든 SD가 도착한 뒤 서버 연산을 수행하는 stage barrier**를 사용한다. 현재 FCFS는 도착 즉시 서비스를 시작해 겹침이 다르다. 첫 구현은 `paper_barrier`를 명시한 스케줄로 수식을 대조하는 것이 적절하다. 향후 FCFS를 적용하면 `HASFL adapted / FCFS`로 표시하고 controller의 예측 cost와 실행 cost의 차이를 검증해야 한다. 기존 FCFS 엔진에 solver만 연결한 결과를 논문 시간식 재현이라고 부르지 않는다.

원문은 edge server와 fed server가 분리되어 있고 middle 전송 링크가 있다. 우리 단일 서버 실험에서는 inter-server 전송을0으로 처리하되, Client model UL/DL·실제 FedAvg 연산은 포함하는 별도 adapted cost를 쓴다. 이 선택을 paper reference profile에 소급 적용하지 않는다.

### 3.3 convergence surrogate

식(27)/(43)을 다음으로 구현한다.

`V(b,cut) = ε_target − (βγ/N²)×Σ_iΣ_j(σ²_j/b_i) − 1[I>1]×4β²γ²I²×Σ_(j≤L_c)G²_j`

`Θ = (2ϑ/γ) × (T_S + T_A/I) / V`

**V>0**가 아니면 후보는 infeasible이다. 분모를 작은 양수로 바꾸거나 음수 objective를 좋은 해로 선택하지 않는다. ϑ=f(w0)−f*는 같은 의사결정에서 양의 공통 배율이므로 argmin 비교에서 제외할 수 있다. 실제 ϑ가 없으면 절대 예측 수렴 round/초는 null로 둔다.

Theorem 1의 stepsize 조건인 `γ>0, γβ≤1`과 모든 통계의 finite/nonnegative 조건도 진입 시 검사한다. variance가0이거나 서버 suffix 비용이0인 퇴화 사례는 일반적인 양수 내부해 root와 분리하여 처리한다.

이 목적식은 convergence bound를 등식으로 놓고 floor를 근사한 **결정용 surrogate**다. Test 정확도 TTA와 동일한 물리량이 아니며, solver 목적값만으로 정확도나 실제 수렴시간 개선을 확정하지 않는다. `target_gradient_epsilon`과 BCD 종료 허용오차 `bcd_objective_tolerance`를 별도 필드로 둔다.

### 3.4 BS → MS의 BCD

| 단계 | 구현 내용 | 확인할 조건 |
|---|---|---|
| 초기화 | feasible b, cut, T1~T6 및 초기 통계 준비 | 양의 분모, C4, 실제 candidate cut·정수 batch |
| BS, 식(46)–(52) | cut·epigraph T 고정, Newton 계열로 연속 정지점 → 정수 후보 검사 | root residual·실패 이유·floor/ceil·상한·원래 C4 재확인 |
| MS, 식(53) | b 고정, Dinkelbach로 fractional 목적을 반복 MILP로 변환 | binary one-hot cut, C4/R1~R8, 분모 margin, MILP status/gap |
| 갱신 | 실제 cost로 epigraph와 목적값 재계산 | 개선·잔차·iteration cap·동점 규칙 |
| 종료 | 새 계획을 다음 허용 경계에 적용 | 인과성, 이전 계획 보존, fallback 기록 |

T1은 선택 prefix의 누적 G² 최대, T2는 prefix 모델 bits 최대, T3/T4는 uplink 전·후 stage 최대, T5/T6는 집계 UL/DL 최대다. 고정 b에서는 원문 제약 R1~R8을 선형으로 구성할 수 있다. 현재 컨테이너 **SciPy1.13.1의 `root`, `least_squares`, `milp`**가 존재한다. 새 패키지 설치나 상용 solver는 준비 단계에 필요하지 않았다. 실제 HASFL P2를 compile/solve한 것은 아니다.

P1 검증용으로는 양수 A,B,C_i,D인 내부해의 독립 scalar oracle을 사용할 수 있다. `S=Σsqrt(C_i)`, `k=(BS+sqrt(B²S²+ABD))/A`, `b_i=k/sqrt(C_i)`로 계산한 정지점과 root를 대조했다. 이는 경계·정수 문제나 C_i=0 퇴화 사례의 해가 아니며 Newton 방식을 대체한 HASFL 구현도 아니다.

BS 후보의 작은 완전탐색으로 rounding을 확인한다. 논문이 설명한 후보 조합도 N=20이면3^20≈34.9억개다. 전역 최적성은 작은 oracle에서만 확인하고, 큰 문제의 한 번 rounding/BCD 전체를 전역 최적해라고 보고하지 않는다.

## 4. 원문만으로 확정되지 않는 항목과 처리

| 항목 | 확인한 문제 | 준비 명세에서의 처리 |
|---|---|---|
| 통계·bootstrap | β/G²/σ² 추정을 참고문헌[24]로 넘기지만 구간별 계산·초기값·ε 수치가 없음 | causal estimator/probe 계약을 별도 작성하고 값이 없으면 runtime 거절 |
| 참고문헌[24] | [Wang 등의 2019 논문](https://arxiv.org/pdf/1804.05271), §VI-B/Algorithm3은 local/global gradient 차이로 β를 추정하고 §VI-C는 같은 mini-batch를 써 sampling noise를 줄임 | β 추정의 근거로 사용. HASFL의 구간별 σ²/G² estimator까지 완성됐다고 간주하지 않음 |
| memory | Table I에 υ_c,i 수치가 없고 C4는 **누적** activation/gradient를 사용 | 실제 메모리 한도와 cut별 누적 table을 명시; 실제 GPU free-memory로 Client RAM을 대체하지 않음 |
| κ_i 표기 | p11 κ_i 식은 C4와 달리 ψ/χ/ϑ에 누적 표기가 빠져 있음 | C4를 그대로 최종 feasibility 판정에 사용하고 불일치 경고를 남김 |
| strict inequality | C4는 `<`인데 단순 floor(κ)에서 equality 허용 가능 | 정수화 후 C4 재확인; 예:200+100b<1000이면 b≤7, b=8은 거절 |
| optimized BS 상한 | RBS benchmark는1~64지만 최적 b의 명시 전역 상한은 아님 |64를 논문 HASFL의 상한이라고 쓰지 않음; 메모리·데이터·실행한도를 별도 기록 |
| 통계 probe | minibatch gradient를 per-sample variance로 바꾸는 배율·반복 수·관측지점 불명 | 같은 parameter/BN 상태에서 반복 probe하는 방안과 비용을 명시; Test labels/미래 통계 사용 금지 |
| optimizer·BN | γ=5e-4와 SGD 형태의 식, momentum/wd/schedule/BN-buffer 처리 미명시 | literal SGD core 제안, 추가 기본값과 BN 정책은 프로젝트 선택으로 표시 |
| Algorithm1 indexing | τ=0인데 τ−1 참조, 집계 후 결정한 b의 적용 round·비집계 BS update 근거가 모호 |0은 초기화, 실제 step1부터, 완료 통계로 다음 plan 결정; cut은 I 경계에서만 변경 |
| cut grid | 논문은 layer별 선택, 우리 ResNet은 whole-stage cut1/2/3 | 제한된 후보를 쓴 adapted 구현임을 명시; skip connection 중간을 임의 절단하지 않음 |
| sampling/E | random minibatch 표본의 중복·교체·E 마지막 잔여 처리 불명 | sample ID·방문 수·cursor·말단 round 처리를 기록, E가 넘는 round를 조용히 시작하지 않음 |
| empirical stop | p13의 5회 연속 정확도 증가<.02% 표현은 best 대비/직전 대비 등 세부 불명 | 기존 patience30과 별도 정의; 본학습 전에 명확한 stop contract 필요 |
| solver 세부 | 초기 plan, ε tolerance, max-iter, tie, infeasible fallback 미명시 | deterministic 설정과 모든 residual/reason을 저장, 실패 시 새 잘못된 계획을 적용하지 않음 |

경험적 β와 moment 관측값은 수학적 global upper bound의 증명이 아니다. 보수 계수·안정화·bootstrap을 추가하면 출처와 검증 범위를 기록한다. 통계 관측에 추가 forward/backward가 필요하면 학습 관련 overhead로 별도 기록하며 무료 연산으로 취급하지 않는다.

## 5. 우리 환경에 연결하는 기준

우선 제안은 **최근 ResNet18/CIFAR10·10×3000·α=.1** 조건에 연결하는 adapted profile이다. 준비 JSON에만 기록했으며 기존 환경 JSON/실행 기본값을 바꾸지 않았다.

| 항목 | 논문 reference | 우리 환경 adapted 제안 |
|---|---|---|
| 모델/데이터 | VGG16/CIFAR10, ResNet18/CIFAR100 | 기존 CIFAR-stem ResNet18/CIFAR10 |
| Client/분할 |20명, IID 또는40shards를2개씩 |10명×3000, 기존 α=.1 IDs 재사용 |
| cut | layer별 최적화 | 기존 안전한 cut1/2/3, 고정cut2 대조 가능 |
| compute | Client U[1,2], Server20TFLOPS | Client1.5, Server20TFLOPS |
| 링크 | Client UL75–80/DL360–380, 별도 fed server 링크 | 최근9–11/45–55/90–110Mbps 3/4/3그룹 trace, 단일 서버 |
| 모델 update | vanilla SGD 형태, I15 | 먼저 동일한 HASFL 동작을 구현; 기존 Adam을 쓰면 별도 변형 |
| 선택·보조 | 미니배치 전체 SD | Aux/entropy 선택/Mix80/Otsu/Proto/W2 모두 제외 |
| 시간 | 식(38)–(40), aggregation arithmetic 무시 | paper analytic cost와 학습+FedAvg+모델이동 cost를 나란히 기록, 실제wall 별도 |

기존 모델 layout을 정적으로 읽어 확인한 경계는 다음과 같다. 이 작업에서 model forward를 실행한 shape 결과는 아니다.

| cut | 경계 shape/sample | FP32 SD bytes/sample |
|---|---|---:|
|1, layer1 뒤 |[64,32,32]|262144|
|2, layer2 뒤 |[128,16,16]|131072|
|3, layer3 뒤 |[256,8,8]|65536|

기존 [Phase D system.json](../../../src/results/20261119_phase_d_budget/inputs/system.json)은 **30k 방문 macro-round20개**의 trace다. 새 HASFL micro-round20개에 그대로 대응시키지 않는다. E=600k 기준으로도 N10/B128 고정이면 약469 micro-round가 필요하다. trace20개를 끝값으로 고정하거나 순환하는 암묵 fallback은 금지한다. 예를 들어 방문30k마다 기존 trace index를 바꾸는 매핑은 가능한 프로젝트 선택이지만, 확정 실행 config에 별도 명시해야 한다.

비교 축은 macro-round보다 **실제 누적 visits·effective epoch·가상 학습+FedAvg 시간**을 우선한다. 기존20R 결과를 HASFL20 micro-round와 직접 비교하지 않는다. 배치 크기는 데이터 방문·BN·gradient 평균 자체를 바꾸므로 순수 스케줄링 실험이라고 해석하지 않는다.

새 controller의 유효성을 분리하려면 같은 HASFL trainer에서 고정batch/고정cut → batch만 → cut만 → joint를 비교하는 설계를 권한다. 이는 후속 실험 제안이며 어떤 학습도 등록하거나 자동 시작하지 않았다.

## 6. 소스 연결과 구현 순서

현재 활성 소스의 최소 함수와 인터페이스를 재사용하고, 새 구현은 향후 `src/results/YYYYMMDD_hasfl_implementation/source/` 사본에서 동결한다. 기존 결과 snapshot은 읽기 전용이다. 아래 `hasfl/*`는 **새로 구현할 모듈명 제안**이며 현재 존재하는 실행기가 아니다.

| 순서 | 모듈 | 재사용·변경 범위 | 완료 기준 |
|---|---|---|---|
|0|spec/prepare|기존 데이터 IDs·GPU admission 패턴·source/input hash|필수 입력·단위·출처가 모두 explicit, 자동학습 없음|
|1|ownership|`models/resnet18.py`, `models/model.py`의 canonical keys/layout|prefix/middle/common의 중복·누락0, 전체 모델 재조립·recut 보존|
|2|client/server/train|`utils/sflv2.py`의 CUDA/graph 검증 패턴|같은 common 버전의 gradient 평균1회, I 경계 집계, local gradient 배율 보존|
|3|costs/estimator/solver|기존 meta FLOPs 관례와 SciPy|cut별 table·C4·positive denominator·BS 정수·MS one-hot·작은 완전탐색 oracle|
|4|virtual/telemetry|기존 이벤트·queue 적분 helper만|barrier/FCFS 구분, 논문식과 별도 adapted cost, 인과적 plan|
|5|audit/report/CLI|단일 `run_exp_main.py` 역할과 `render_standard_four`|원시 audit·합본·각4그림·TTA 도달수|

기존 `SFLV2Server.process`, `NASFLTrainer._aggregate/_client_batches`, `adaptive_sd.virtual.run_virtual_round`는 각각 per-job server step·epoch별 FedAvg/방문·fixed-cut2/Aux/FCFS를 가정한다. 위 함수를 그대로 학습 루프로 호출하지 않고 공용 동작만 가져온다. `average_states`는 canonical private prefix로 조립한 뒤 동등 weights를 줄 때 산술 재사용이 가능하다.

### 구현 후 검증 기준

1. 모델 없는 제어: 각 cost·bits/Mbps·분모·C4·경계·tie·통계 인과성·trace horizon·작은 batch/cut 완전탐색.
2. CUDA 수치 확인은 후속 실행 범위가 정해진 뒤 수행: 고정cut/동일batch SGD → hetero-cut·서로 다른batch → common gradient 평균/local 배율 → I15 집계 → cut 이동 → BN 정책. CPU 모델 계산으로 대체하지 않는다.
3. 실제 bounded 기능 실행에서도 최소 한 I 경계와 다음 cut의 복원을 확인하고 sample IDs·logits·cut gradient·전체state·optimizer version을 감사한다. 현재 금지된 GPU 회귀 suite를 다른 이름으로 실행하지 않는다.
4. 그 후에만 별도 확정한 fresh 본학습을 논의한다. checkpoint 재개나 완료 후 자동 후속 실험을 추가하지 않는다.

표준4그림은 micro-round/accuracy, 학습+FedAvg 시간/accuracy, 실제 SD receipt→서비스 timeline, 전체 최대대기 queue다. barrier 때문에 생기는 준비 대기와 서버 FCFS 대기를 분리한다. 내부 FIFO가 없는 경우 collective preparation 대기라고 표시하며 가짜 FIFO 서비스 순서·가짜 peak를 만들지 않는다. raw timestamp와 실제 멤버를 보존한 뒤 renderer의 queue 단위·표기를 확장해야 한다.

## 7. 이번에 확인한 결과와 남은 일

기존 `hsfl-keepalive`에서 CUDA를 숨긴 채 **스칼라·제어 준비 검사14건 PASS**다. [원시 값·허용범위·fixture 한계](../../../src/results/20261119_hasfl_paper_preparation/control_readiness_verification.json).

- 논문식 barrier 시간, middle 모델 크기, aggregation 시간, floor(R/I), 동일cut의 middle0, bits/Mbps, 동등 Client 평균 차이를 확인했다.
- strict C4의 정수 경계, 양의 분모, P1 derivative의 유한차분·독립 정지점/root·작은 정수grid를 확인했다.
- 일반적인4개 선택지 fractional binary fixture에서 Dinkelbach+SciPy MILP가 완전탐색과 일치했다. **실제 HASFL P2 전체 제약 solver를 검증한 것은 아니다.**
- 기존 학습 source/config/Phase D frozen input 및 registry의 보존을 확인한다. [보존·문서 검증](../../../src/results/20261119_hasfl_paper_preparation/final_verification.json).

이 준비로 **모델 소유·학습 루프·비용/최적화 모듈의 구현을 시작할 수 있다.** runtime을 활성화하려면 메모리/통계·bootstrap/target ε, BN·sampling, trace 매핑과 solver 종료 설정을 구체화해야 한다. 미지 값을 임의 논문 기본값으로 채워 exact reproduction을 선언하지 않는다.

이번 작업에서 학습·평가·GPU smoke·모델 checkpoint·결과 곡선 생성·패키지 설치는 없다. 기존 Phase D `status.completed`는 유지되며 후속 자동실험도 없다.
