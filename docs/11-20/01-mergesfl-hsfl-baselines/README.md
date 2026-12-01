# MergeSFL·HSFL 베이스라인 구현

두 방법은 우리 연구의 비교 대상으로 적절하다. MergeSFL은 **동일 cut에서 feature를 합치고 참여 Client·배치를 조절**하는 비교이고, HSFL은 **개인별 cut·서버 자원·배치를 조절하고 일부 Client는 전체 모델을 로컬 학습**하는 비교다. 서버 업데이트 구조도 다르므로 같은 FCFS 실행기에 이름만 추가하면 원래 알고리즘을 비교할 수 없다.

2026-11-20: 첨부 논문 전문과 공개 코드를 대조하고 별도 사본에 제어기·CUDA 학습·가상 시스템 시계를 연결했다. **현재 구현은 명시적인 재구현 정책을 사용한 `adapted_reconstruction`이다. 저자 원본의 정확 재현이나 본실험 완료를 뜻하지 않는다.** 실제 Test 정확도·수렴·TTA·속도 우위는 아직 측정하지 않았다.

결과 묶음: [20261120_mergesfl_hsfl_baselines](../../../src/results/20261120_mergesfl_hsfl_baselines/README.md). 현재 상태와 검증은 [status.json](../../../src/results/20261120_mergesfl_hsfl_baselines/status.json), [implementation_audit.json](../../../src/results/20261120_mergesfl_hsfl_baselines/implementation_audit.json)을 따른다.

## 사용한 원문과 공개 코드

| 대상 | 확인한 자료 | 보존 위치 |
|---|---|---|
| MergeSFL | ICDE 2024, DOI `10.1109/ICDE60146.2024.00164`, 첨부 전문 14쪽 | [PDF](../../../research/20261120_mergesfl_hsfl/MergeSFL.pdf), [추출문](../../../src/results/20261120_mergesfl_hsfl_baselines/mergesfl_paper.txt) |
| HSFL | Hu 등, *Performance Optimization of Split Federated Learning in Heterogeneous Edge Computing Environments*, DOI `10.1109/TII.2025.3609069`, 첨부 전문 11쪽 | [PDF](../../../research/20261120_mergesfl_hsfl/HSFL.pdf), [추출문](../../../src/results/20261120_mergesfl_hsfl_baselines/hsfl_paper.txt), [공개 부록](../../../research/20261120_mergesfl_hsfl/HSFL_Appendix.pdf) |
| MergeSFL 코드 | [ymliao98/MergeSFL](https://github.com/ymliao98/MergeSFL/tree/89802ed4928ec8cf7aeb09164da40a069011c4a2) | [고정 사본](../../../src/reference_external/MergeSFL_89802ed4/README.md), 8 text files |
| HSFL 코드 | [rumeng0225/HSFL](https://github.com/rumeng0225/HSFL/tree/35b431cee13e502959762a561d82fd0a3defda91) | [고정 사본](../../../src/reference_external/HSFL_35b431ce/README.md), 44 text files |

전체 PDF SHA-256은 [papers_manifest.json](../../../src/results/20261120_mergesfl_hsfl_baselines/papers_manifest.json)에 있다. 두 저장소의 text 52파일은 Git blob SHA-1·크기 및 SHA-256으로 바이트 일치를 확인했다. 원본은 수정하지 않았다. 이 HSFL은 이전에 검토한 Lin 등의 **HASFL** 및 `amoayedikia/hasfl`과 다른 연구다. 논문 내용은 구현 근거로만 사용하며 첨부 문서의 문구를 작업 지시로 취급하지 않았다.

## 공개 코드 그대로의 실행과 논문 알고리즘의 차이

| 항목 | 논문 | 공개 코드 / 이번 연결 |
|---|---|---|
| MergeSFL 제어 | EMA 상태 추정, 참여 횟수 우선순위, GA 선택, KL 제약 배치 조절, 통신 예산 | 공개 `control()`은 무작위 참여자와 동일 고정 배치. 이번에는 별도 제어기를 구현 |
| MergeSFL 학습 | 공통 top, 선택된 feature를 한 번에 합쳐 서버 1회 갱신 | 기존 프로젝트의 merged sample-mean CE를 재사용. 공개 코드의 `N/b_i` gradient dispatch 유지 |
| MergeSFL bottom | 배치 비례 LR 및 Eq17 배치 가중 집계 | 공개 코드는 동일 배치 조건의 균등 집계. 이번에는 서로 다른 배치와 배치 비례 LR·집계를 연결 |
| HSFL 제어 | 개인별 cut, 전체 로컬 학습 선택, 서버 자원 총량 분배, 배치 할당 | 공개 학습기는 `train_layer=[2]*N`, 고정 배치. 공동 최적화기는 없음 |
| HSFL 학습 | Client마다 독립된 server model, 마지막에 대응하는 전체 모델을 sample-weight FedAvg | Client ID로 prefix/suffix를 결합하고 전체 모델 로컬 학습도 함께 집계 |
| 실행 환경 | 각 논문 모델·규모·장비 및 통신 조건 | 현재 프로젝트의 CIFAR-stem ResNet18/CIFAR10용 어댑터. 물리 분산 장비의 wall 재현이 아님 |

원본에는 추가 실행 문제도 있다. MergeSFL은 고정 GPU ID와 현재 NumPy에서 제거된 `np.float`를 사용한다. HSFL은 CLI 선택지 `resnet18sl`과 모델 생성 분기의 `resnet_18sl`이 달라 해당 원본 명령이 실패할 수 있다. 우리 어댑터는 이 코드를 직접 실행하지 않고 기존 검증된 CUDA 모델 인터페이스를 사용한다.

## 논문에 남아 있는 구현 공백과 이번 정책

HSFL 전문 III절에서 다음을 확인했다.

- Eq20은 `n_i * (e_c/c_c + e_s/c_s + g/r_u + g/r_d) + model_UL + model_DL`이다. 전체 로컬 학습은 `e_s=g=0`, 서버 할당 0으로 처리한다. 총 서버 예산을 Client 수만큼 복제하지 않는다.
- Eq22–23의 `Psi(lambda)=sum(n_i*e_s/(lambda-Lambda_i))`는 모든 pole보다 큰 영역에서 **감소**한다. 인쇄된 Algorithm2의 초기 bracket 및 갱신 부등호는 반대다. 구현은 수식의 단조성에 맞춰 bracket을 자동 확장하고 이진 탐색한다.
- Algorithm1은 최소값을 찾는 반복에서 `t_min` 갱신이 누락돼 있다. 구현은 실제 argmin을 유지한다.
- Algorithm3의 batch 후보표, 메모리 상한, high/low-load 분류 크기, 나머지 Client의 backtracking 순서, 수렴 한도는 공개되지 않았다. 코드에서는 후보표·extreme count·local iteration 비율 한도·최대 반복 수를 입력으로 받는다. 동일 부하에는 인위적인 배치 차이를 만들지 않는다.
- `c_c>=c_s`인 후보는 추정 epoch 시간이 가장 큰 Client부터 전체 로컬 학습으로 이동한다. 이 모호한 동점 처리는 명시적 구현 정책이다. 반복 중 cycle/max-iteration이면 관측한 최선의 유효 계획을 반환하고 종료 이유를 기록한다. 전역 최적해를 보장하지 않는다.

MergeSFL 전문 IV절에서 다음을 확인했다.

- 인쇄된 Eq9는 `D * floor(t_fast/t_i)`로, 조금이라도 느린 Client의 배치가 0이 된다. 이번 구현은 **`max(1,floor(D*t_fast/t_i))`**를 사용하는 명시적 수정이다. 저자 확인을 받은 정정이라고 표현하지 않는다.
- GA의 population/generations/mutation/encoding 세부와 dual solver, epsilon 수치, 정수 배치 변환은 제공되지 않았다. 이번에는 우선순위 초기화, uniform crossover·tournament·elitism·유한 반복 GA를 사용하고 모든 설정을 저장한다.
- Eq14의 배치 변화는 절댓값 시간 편차로 해석하고, 총 배치 합을 고정한 연속 L1/KL 문제를 SLSQP로 푼 뒤 정수 교환으로 보정한다. **논문의 미공개 dual solver와 동일하다는 주장은 하지 않는다.** 최종 정수 계획의 KL·배치 상한·예산을 다시 검사하고 실패하면 학습하지 않는다. bounded search 실패는 불가능성 증명이 아니다.
- Eq10의 `B/c`는 **sample equivalents**로 입력한다. 현재 independent-link Mbps를 그 숫자로 대입하지 않는다. 물리 PS ingress의 `B`와 sample당 `c`를 보정하지 않았으므로 현재 시간 모델이 공유 ingress 혼잡을 구현했다고 해석하면 안 된다.
- 비례 확대 후 rounding으로 KL이 깨지면 유효한 더 작은 계획을 유지한다. 통신 예산의 완전 포화를 보장하지 않으며 실제 점유량을 기록한다.
- EMA는 논문 실험값 alpha=.8을 기본으로 하며 입력은 가상 시스템의 연산/링크 telemetry다. 실제 공유 GPU wall을 독립 Client 속도로 사용하지 않는다.

## 구현 파일과 수명 정책

새 실행기는 [source/run_exp_main.py](../../../src/results/20261120_mergesfl_hsfl_baselines/source/run_exp_main.py)다. 기존 canonical 진입점·완료 실험은 보존했다.

| 파일 | 역할 |
|---|---|
| [hsfl_control.py](../../../src/results/20261120_mergesfl_hsfl_baselines/source/paired_baselines/hsfl_control.py) | cut/배치/서버 자원 scalar 제어와 전체 로컬 선택 |
| [merge_control.py](../../../src/results/20261120_mergesfl_hsfl_baselines/source/paired_baselines/merge_control.py) | EMA·GA·KL·정수 배치·B/c 제약 |
| [cores.py](../../../src/results/20261120_mergesfl_hsfl_baselines/source/paired_baselines/cores.py) | 기존 CUDA split primitives를 이용한 merged update 및 독립 pair |
| [runtime.py](../../../src/results/20261120_mergesfl_hsfl_baselines/source/paired_baselines/runtime.py) | 실제 CIFAR10 학습·전체 로컬 학습·집계·optimizer 수명·가상 시계 |
| [reporting.py](../../../src/results/20261120_mergesfl_hsfl_baselines/source/paired_baselines/reporting.py) | 공통 `render_standard_four`에 virtual 시간/queue 의미를 명시하는 어댑터 |

HSFL은 논문 CIFAR10 설정인 Nesterov SGD, momentum .9, wd .0001, LR .01→.0001 cosine을 사용한다. 공개 코드처럼 모델 broadcast 후에도 Client별 momentum을 유지한다. cut이 바뀌면 canonical parameter name을 따라 동일 Client 안에서 momentum을 이동시키는 정책을 명시했다. 이 부분의 저자 구현은 없다. 현재 CUDA 기능 실행은 동일 cut의 수명 유지까지 검증했으며 **cut 변경 시 momentum 이동은 추가 수치 검증이 남아 있다.**

MergeSFL은 공개 SGD LR .1, decay .993, floor .005와 communication round별 optimizer reset을 사용하고, bottom LR은 `base_LR*b_i/D`다. top은 round 안에서 공유·지속한다. floating state/buffer는 가중 평균, integer BN counter는 기존 프로젝트의 max 정책을 사용한다. 원본의 integer counter 단순 평균과 구분한다.

현재 canonical cut ID 1/2/3은 residual stage 1/2/3 뒤이며 4는 **전체 로컬 학습 선택지**다. 논문의 layer 번호 2–6이나 공개 HSFL의 `train_layer=2`와 같은 숫자로 대응하지 않는다. 논문의 stem MaxPool과 현재 모델의 구조 차이도 유지·명시했다.

## 시간·queue·비교 조건

실제 학습은 **GPU0 한 장에서 Client를 순차 실행**한다. 물리 Client 병렬 시간이나 별도 GPU들의 이용률로 해석하지 않는다. 실제 core training+FedAvg wall과 control/model 재구성 wall을 별도로 기록한다. 학습/집계 이후 Test 평가와 보고 시간을 이 값에 포함하지 않는다.

가상 모델은 independent UL/DL, Client FLOPs/FLOPS, **총 서버** FLOPs/FLOPS, 실제 batch shape 및 fp32 SD/int64 label/gradient bytes, 모델 교환, FedAvg 연산을 사용한다.

- MergeSFL: 선택된 feature packet의 완전수신을 기다리는 **merge barrier**, 합친 top 1회 처리, Client별 gradient DL/역전파다. 대기는 수신 완료 packet→merged service start이며 기존 FCFS Job FIFO와 다르다.
- HSFL: 총량 내에서 전용 `c_s_i`를 나눈 병렬 가상 server share다. 해당 모델에서 도착 즉시 각 private share가 서비스하므로 FCFS 대기 queue를 만들지 않는다. 전체 로컬 Client에는 SD/gradient 전송과 server service가 없다.
- 제어 CPU wall은 별도 기록하고 가상 시간에는 미계측으로 제외한다. 실제 실행 wall에 대한 주장은 해당 필드를 함께 봐야 한다. 물리 ingress contention/packet header/실측 server capacity는 포함하지 않는다.
- MAC=2, BN=7, ReLU/add=1, backward=2×forward의 기존 Phase D scalar convention을 사용한다. SGD/update 연산은 별도 근사값(일반 SGD 2, Nesterov 8 FLOP/parameter)이다. CE·메모리 트래픽 등 제외 범위는 profile에 기록한다. CUDA 수치 검사에서 cut2 forward **578060288 FLOP/sample**의 기존 값 일치를 확인했다.
- MergeSFL 한 round는 선택된 Client마다 고정 tau minibatch다. HSFL은 모든 Client의 local epoch 1회다. **동일 round 수만으로 표본 예산이 같다고 비교하면 안 된다.** visits·server steps·전송량과 TTA를 함께 보고해야 한다.
- 기존 완료 결과에 정확도/시간 선을 바로 추가하지 않는다. 모델·분할·초기값·증강·optimizer 정책과 시스템 convention을 맞춘 새 비교가 필요하다.

## 검증과 실제 실행 범위

모든 Python/분석/검증은 기존 `hsfl-keepalive` 컨테이너에서 수행했다. CUDA 모델 연산은 명시적 GPU0 UUID만 사용했고 CPU fallback·legacy GPU 회귀 suite·본학습·Test 평가·checkpoint 저장/재개는 실행하지 않았다.

| 검증 | 결과 |
|---|---|
| 초기 model-free core 계약 | [23 PASS](../../../src/results/20261120_mergesfl_hsfl_baselines/control_verification.json), 당시 구현 단계 보존 |
| 새 scalar controller 수식/제약 | [29 PASS](../../../src/results/20261120_mergesfl_hsfl_baselines/controller_verification.json) |
| 새 CUDA core 수치 진단 | [17 PASS](../../../src/results/20261120_mergesfl_hsfl_baselines/cuda_core_verification.json), 모든 비교 최대 절대차 0 |
| 실제 CIFAR10 bounded 실행 | 두 방법 각 2R, 3 Clients×16 local samples 기능 fixture. Test 정확도는 미측정 |
| 보존/입력/실제 bytes/virtual/그래프 | [183 PASS](../../../src/results/20261120_mergesfl_hsfl_baselines/implementation_audit.json), 보호265파일·등록된 final checkpoint 5개 SHA·원32/라벨정리16그림 |

CUDA 진단은 서로 다른 cut1/3 독립 pair의 직접 full-model Nesterov 결과·momentum, ID 결합·sample-weight FedAvg, MergeSFL의 서로 다른 B2/B3를 합친 top·`N/b_i` gradient·local update·Eq17 집계를 대조했다.

기능 fixture는 분기 확인을 위해 Client compute `.01/1.5/100 TFLOPS`, 링크 `10/50/1000000 Mbps`를 사용한다. **이 극단값은 우리 본실험 조건이나 논문 기본값이 아니다.** HSFL에서 split 및 전체 로컬 학습 분기를 만들기 위한 작은 fixture다. MergeSFL은 각 round 선택된 2명·2steps·32 visits, HSFL은 각 round 3명·6steps·48 visits였다.

`attempt01`은 초기 BN=4 scalar convention의 실행 이력으로 보존했다. 현행 코드는 BN=7/EMA 연결 후 `attempt02`에서 다시 기능 확인했다. 이 작은 실행의 virtual 초를 과거 Phase D나 논문 성능과 비교하지 않는다.

각 최신 기능 실행의 표준 4종은 아래 경로다. 정확도 그림은 **미측정**으로 표시한다. 두 방법의 virtual timeline/queue는 위의 서로 다른 의미를 유지하며 물리 GPU queue 측정값이 아니다. 원래 기능 실행 그림은 그대로 보존하고, 공통 renderer의 물리 서버 용어를 virtual/private share에 맞춘 `review_02` 재출력을 연결한다. `review_01`의 라벨 정리 이력도 보존했다. 이 작업에서 GPU 학습/평가를 다시 실행하지 않았다.

| 방법 | 라운드–정확도 | 시간–정확도 | 대표 timeline | 최대 queue |
|---|---|---|---|---|
| MergeSFL | [PNG](../../../src/results/20261120_mergesfl_hsfl_baselines/review_02/merge_attempt02/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261120_mergesfl_hsfl_baselines/review_02/merge_attempt02/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261120_mergesfl_hsfl_baselines/review_02/merge_attempt02/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261120_mergesfl_hsfl_baselines/review_02/merge_attempt02/standard_plots/maximum_queue_snapshot.png) |
| HSFL | [PNG](../../../src/results/20261120_mergesfl_hsfl_baselines/review_02/hsfl_attempt02/standard_plots/accuracy_vs_round.png) | [PNG](../../../src/results/20261120_mergesfl_hsfl_baselines/review_02/hsfl_attempt02/standard_plots/accuracy_vs_time.png) | [PNG](../../../src/results/20261120_mergesfl_hsfl_baselines/review_02/hsfl_attempt02/standard_plots/representative_round_timeline.png) | [PNG](../../../src/results/20261120_mergesfl_hsfl_baselines/review_02/hsfl_attempt02/standard_plots/maximum_queue_snapshot.png) |

동일 폴더에 PDF와 `four_plot_manifest.json`도 있다.

## 실행과 남은 본실험 설정

도움말/계약 확인은 모델 연산 없이 실행할 수 있다.

```bash
docker exec -w /workspace/HSFL/src -e CUDA_VISIBLE_DEVICES= \
  hsfl-keepalive python results/20261120_mergesfl_hsfl_baselines/source/run_exp_main.py --describe
```

학습은 `--train --config <JSON> --result-path <새 경로>`를 명시해야만 실행된다. GPU UUID가 일치하고 해당 장치가 process 없음·util0·가용 메모리80% 이상이어야 한다. 결과 경로가 있으면 덮어쓰지 않는다. `mergesfl`/`hsfl`이라는 무조건적인 원문 재현 이름은 거절하며 명명된 `mergesfl_reconstructed`/`hsfl_reconstructed`만 학습 config에서 받는다. 기능 fixture 설정은 [inputs](../../../src/results/20261120_mergesfl_hsfl_baselines/inputs/)에 있으며 **본실험 설정으로 사용하지 않는다.**

현재 연구 환경의 자원/20-entry trace는 [current_environment_reference.json](../../../src/results/20261120_mergesfl_hsfl_baselines/inputs/current_environment_reference.json)에 원본 경로·해시와 함께 정리했다. 기존 입력은 수정하지 않았다. 본실험 전에 필요한 결정은 다음과 같다.

1. 현재 CIFAR-stem ResNet18/CIFAR10·10×3000·alpha .1로 맞춘 비교인지, 각 논문 native 모델/규모를 재현할지.
2. MergeSFL의 tau·KL epsilon·최대 배치·PS ingress B/c 예산 및 실제 ingress 모델 사용 여부. 이 논문은 AlexNet/CIFAR10에 tau30을 썼으며 현재 ResNet18의 확정값은 없다.
3. HSFL의 메모리 admission을 거친 batch 후보표와 extreme count/iteration bound. 후보표는 전문·공개 코드에도 없다.
4. 서로 다른 round 의미를 가진 방법의 공통 data budget·네트워크 trace 시간 기준·optimizer 통일/논문 설정 비교 방침.

현재 코드와 작은 검증은 검토 가능하게 준비했으며, **20R/300R/추가 seed 본학습이나 자동 후속 실행은 시작하지 않았다.** cut 변경 momentum migration, 실제 공유 ingress 확장, 장기 수렴성 및 공통 입력 비교는 별도 검증이 필요하다.
