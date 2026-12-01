# HAS-FL 공개 코드의 베이스라인 적합성·실행 가능성 검토

작성일: **2026-11-19 (Asia/Seoul)**. 사용자 제공 저장소: [amoayedikia/hasfl](https://github.com/amoayedikia/hasfl).

후속: 사용자 첨부 Lin 등의 실제 SFL 논문을 기준으로 [구현 준비 명세](../03-hasfl-paper-preparation/README.md)를 별도 작성했다. 아래는 이름이 다른 FL 저장소에 대한 검토 기록이다.

**판정: 현재 환경의 의존성은 충족하지만, 우리 SFL의 직접 비교 베이스라인으로는 권하지 않는다. 서로 다른 HASFL 연구다.** 이 작업은 고정 원본의 코드·환경·데이터 검토까지 완료했다. 실제 학습·평가·GPU smoke·모델 생성·forward/backward는 실행하지 않았으며, 학습 어댑터 구현 완료를 뜻하지 않는다.

## 1. 이름이 같은 두 연구

| 구분 | 사용자 제공 저장소 | 우리가 네트워크 수치를 참고했던 HASFL |
|---|---|---|
| 방법 | Heterogeneity-Aware Adaptive Sub-model Federated Learning, HAS-FL | Heterogeneity-aware Split Federated Learning over Edge Computing Systems, HASFL |
| 저자 근거 | [Alireza Moayedikia 등의 논문 v3](https://arxiv.org/html/2608.07157v3), §1·Code availability에서 이 저장소를 직접 연결 | [Zheng Lin, Zhe Chen, Xianhao Chen, Wei Ni, Yue Gao의 논문 v1](https://arxiv.org/html/2506.08426v1) |
| 학습 구조 | Client가 폭을 줄인 모델 전체를 로컬 학습하고 모델 update를 집계 | Client/Server로 레이어를 분할하고 activation과 그 gradient를 교환 |
| 조절 대상 | 각 Client의 채널 폭 p_i | 각 Client의 batch size와 model split |
| 우리 연구와의 관계 | 별도 FL 대조군으로 검토 가능 | hetero-cut·SFL 학습시간 연구와 직접 관련 |

논문 v3의 공개 코드 링크는 저장소의 정체를 확인하는 근거다. 이 commit이 논문 v3의 모든 실험을 재현한다고 검증한 것은 아니다. 예를 들어 현재 저장소의 dataset 선택은 CIFAR10/EMNIST/synthetic뿐이며 v3에 등장하는 Shakespeare 경로는 없다.

우리 과거 [네트워크 문헌 검토](../../11-14/09-network-heterogeneity-review/README.md)의 UL75–80/DL360–380Mbps 출처는 **Lin 등의 SFL 논문**이다. 이 FL 저장소를 그 논문의 공개 구현으로 인용하면 안 된다. 확인한 SFL 논문 HTML과 두 공저자 공개 publication 페이지에는 해당 논문의 구현 링크를 찾지 못했다. 이는 공개 코드가 존재하지 않는다는 판정은 아니다.

## 2. 검토 버전과 코드 근거

- 고정 commit: [`a5032461d9e72f1e09a0278b71a1ea10560a57f2`](https://github.com/amoayedikia/hasfl/commit/a5032461d9e72f1e09a0278b71a1ea10560a57f2), commit timestamp 2026-07-13T08:16:51Z. 이후 upstream 변경은 이 검토에 포함하지 않는다.
- 원본 **15파일**은 [외부 참조 디렉터리](../../../src/reference_external/amoayedikia_hasfl_a5032461/)에 별도 보관했다. 학습 패키지의 import 경로에는 연결하지 않았다.
- Git blob SHA1·원본 바이트 수 **15/15 일치**, Python AST **9/9 통과**. [원본 manifest](../../../src/results/20261119_hasfl_baseline_review/upstream_manifest.json) · [각 SHA256·검증](../../../src/results/20261119_hasfl_baseline_review/source_verification.json).

[models.py](https://github.com/amoayedikia/hasfl/blob/a5032461d9e72f1e09a0278b71a1ea10560a57f2/hasfl/models.py)는 6 convolution·GroupNorm·Dropout·2 Linear의 `ScalableCNN`과 각 tensor의 앞부분을 취하는 width slicing을 구현한다. 실제 폭은 `max(8, round(C*p))`로 정한다. p는 SD 표본 전송 비율이나 레이어 cut이 아니며, 파라미터/FLOPs 비율도 p와 선형으로 같지 않다.

[client.py](https://github.com/amoayedikia/hasfl/blob/a5032461d9e72f1e09a0278b71a1ea10560a57f2/hasfl/client.py)의 `local_train`은 각 Client에서 전체 sub-model의 CE forward/backward와 SGD를 수행한다. [train.py](https://github.com/amoayedikia/hasfl/blob/a5032461d9e72f1e09a0278b71a1ea10560a57f2/hasfl/train.py)는 참여 Client를 Python loop로 순차 실행한다. [server.py](https://github.com/amoayedikia/hasfl/blob/a5032461d9e72f1e09a0278b71a1ea10560a57f2/hasfl/server.py)의 Server는 로컬 update를 좌표별로 집계하고 update divergence 기반 EMA로 다음 폭을 조정한다. Server-side 신경망 학습·SD 수신·cut-gradient 반환·FCFS 서비스는 구현되어 있지 않다.

## 3. 우리 조건과의 차이

현재 연구의 우선 대조 조건은 [Phase D](../01-phase-d-budget/README.md)의 ResNet18/CIFAR10 환경이다. 기존 VGG5 네트워크 이질성 환경과 PipeSFL 기준 환경도 각각 별개로 유지한다.

| 항목 | upstream CIFAR10 기본값 | 현재 Phase D 조건 | 필요한 처리 |
|---|---|---|---|
| 모델 | width-scalable CNN, GroupNorm | CIFAR-stem ResNet18/cut2, 기존 BN | 동일 모델 비교에는 ResNet의 잔차 연결·채널·state slicing을 별도 구현·검증해야 함 |
| 데이터 | CIFAR10 전체50k, 일반 Dirichlet α=.3 | 선택30k, capacity-balanced α=.1, 10×3000 | 우리 분할의 실제 sample IDs를 재사용해야 함 |
| 참여 | 20명 중10명/round | 10명 전원/round | 설정 변경 가능 |
| 로컬 학습 | 5epoch, B32, 잔여 batch drop | 1epoch, B128/마지막56 유지 | 방문 수·batch·데이터 순서를 맞춰야 함 |
| optimizer | SGD .01/momentum .9/wd .0001, decay·clip | Adam .001/wd .0005, Client reset/Server persist | 전체 모델 FL과 공유 Server SFL의 optimizer 구조 차이를 명시해야 함 |
| 전달 대상 | sub-model update; 내부 표현은 full-size padded delta/mask | 매 Job SD·labels·반환 gradient, round별 Client state | 같은 전송식 사용 불가 |
| 연산·네트워크 | p_max 자원 등급만 존재, TFLOPS/Mbps/trace 없음 | Client1.5/Server20TFLOPS, 독립 UL/DL 공통20R trace | FL 전용 full local compute·모델 전송/집계의 시간 모델 필요 |
| 시간·큐 | 순차 시뮬레이션 wall, 평가 포함 | 학습+FedAvg 가상시간과 실제wall 분리, SD 대기큐 계측 | 그대로 TTA·Server idle·Queue 비교 불가 |
| 예산 | Client의 모델 채널 폭 | 모든 원본을 방문하고 선택한 m개의 SD만 전송 | 같은 p/r 수치를 같은 예산으로 해석하면 안 됨 |

분할만 실제 데이터로 확인했다. `num_clients=10, alpha=.1, seed42`를 원본 allocator에 넣으면 표본 수는 **6071/18484/175/465/2762/5745/1705/3411/6484/4698**이며 총50k다. α와 Client 수만 수정해서는 우리10×3000 분할이 되지 않는다. 이 검사는 모델 연산 없는 데이터 준비 확인이다.

모델·참여·optimizer·총 방문 수를 바꾼 실험은 `HAS-FL adapted to our environment`로 구분해야 한다. 원본 CNN의 정확도를 우리 ResNet18/VGG5의 기존 결과와 같은 비교 곡선에 바로 추가하지 않는다.

## 4. 현재 컨테이너에서 확인한 실행 기반

기존 **hsfl-keepalive**를 재사용했다. 설치·업그레이드·컨테이너 교체는 하지 않았다.

| 의존성 | 요구 버전 | 설치 버전 | 확인 |
|---|---|---|---|
| Python | 별도 pin 없음 | 3.10.12 | CLI 성공 |
| PyTorch | ≥2.0 | 2.4.0+cu121 | 충족 |
| torchvision | ≥.15 | .19.0+cu121 | 충족 |
| NumPy | ≥1.24 | 1.26.4 | 충족 |
| PyYAML | ≥6.0 | 6.0.2 | 충족 |

- `nvidia-smi`에서 GPU0 RTX A5000/GPU1 Quadro RTX5000을 읽었고, 컨테이너 `torch.cuda.is_available()`은 True였다. 모델/tensor 할당은 실행하지 않아 HAS-FL CUDA 학습 성공 판정은 보류한다.
- 이후 관리 검사는 `CUDA_VISIBLE_DEVICES=`·`PYTHONDONTWRITEBYTECODE=1`로 수행했다. 종료 시 `torch.cuda.is_initialized()`는 False다.
- 원본 `run.py --help` exit0, YAML3종 parse 성공. [CLI 출력](../../../src/results/20261119_hasfl_baseline_review/upstream_cli_help.txt).
- 기존 `datasets/cifar10`을 `download=False`로 읽어 train50k/test10k와 분할의 중복 없는 전체 coverage를 확인했다. 새 데이터 다운로드는 없다.
- [환경·분할 검증 JSON](../../../src/results/20261119_hasfl_baseline_review/environment_verification.json). 실제 GPU 학습·평가·속도·메모리 적합성은 이 검사의 범위 밖이다.

검토를 반복하는 안전한 CLI 명령은 다음과 같다. 학습 명령이 아니다.

```bash
docker exec -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 \
  -w /workspace/HSFL/src/reference_external/amoayedikia_hasfl_a5032461 \
  hsfl-keepalive python run.py --help
```

## 5. 별도 FL 대조군으로 실행하려면 필요한 변경

원본은 그대로 보관하며, 실제 채택 시 기존 `src/run_exp_main.py` 역할을 따르는 새 실험 사본에 연결한다. 현재 학습 source/config/완료 결과를 수정하지 않는다.

1. **실행 진입 보호:** 자동 CPU fallback을 CUDA 필수 오류로 교체하고 명시 GPU/기존 점유 보호를 연결한다. README의 CPU smoke와 `scripts/run_all.sh`는 실행하지 않는다.
2. **동일 입력:** 기존 CIFAR10 경로를 사용하고 `download=False`를 강제한다. 우리 실제 분할 IDs·seed별 모델 초기화·증강/배치 seed를 연결하고 마지막 batch를 유지한다. 원본 CLI에는 data-dir override가 없어 config 또는 adapter가 필요하다.
3. **비교 범위:** 원본 CNN 독립 재현인지, ResNet18 기반 FL 대조인지 먼저 실험 명세에서 구분한다. 후자는 residual projection·GroupNorm/BN·부분좌표 집계까지 별도 설계가 필요하다. 기존 모델 생성 함수는 ResNet 선택 옵션을 제공하지 않는다.
4. **시간과 전송 계측:** 병렬 Client의 논리 완료를 모델링하고 full local-model FLOPs·실제 sub-model 전송 bytes·aggregation을 계측한다. 현재 full-size padded delta/mask를 전송했다고 가정할지 실제 slice를 보냈다고 가정할지도 명시한다. 우리 Server SD 처리시간 식을 그대로 사용할 수 없다. 주 시간에서 평가·보고를 분리한다.
5. **저장·완료:** 새 날짜 결과 경로, overwrite 거절, 원시 단계별 기록, 중단 이유·NaN/Inf fail-fast를 연결한다. 원본 `save_checkpoints=False`도 마지막 `model_final.pt` 저장을 막지 않으므로 프로젝트 checkpoint 정책에 연결해야 한다.
6. **보고:** round/time 정확도와 TTA 도달 수를 기록한다. FL에는 SD 도착·Server FP/BP 대기큐가 없어 해당 두 표준 그림에 미측정/해당 없음과 이유를 표시하고, 존재하지 않는 SFL 큐를 만들지 않는다. width·coverage·전송량과 같은 실제 FL 지표를 추가한다.

학습 실행이나 GPU 검증 suite는 이번 요청에서 수행하지 않았다. 장시간 예산도 측정 전이므로 upstream README의 소요시간 추정을 우리 장치의 예상 실행시간으로 사용하지 않는다.

추가로 확인한 비교상의 주의점:

- `random_budget`은 uniform 난수에 각 p_max를 씌우며 HAS-FL의 실제 round별 예산을 받아 정합하지 않는다. 기본 p_min=.25/target=.5/상한분포를 대입한 **모집단 기대 폭은 .415625**다. 단일 실행의 실측 예산이 아니며, 이 값 자체가 HAS-FL과의 예산 차이를 측정한 것은 아니다. 코드의 “same average capacity budget” 주장을 정밀한 matched-budget 보장으로 취급하지 않는다.
- 샘플링·모델 생성·증강·dropout에 전역 RNG가 사용되므로 seed 동일성만으로 모든 방법의 batch·증강 입력 동일성을 보장하지 않는다. 재현을 위한 입력 hash 확인이 필요하다.
- zero-padded update와 coverage mask의 올바른 집계는 코드 검토 범위다. 수치적 동일성·수렴·알고리즘 우월성 검증을 완료한 것은 아니다.

## 6. 연구상 권고와 완료 범위

**주 SFL 베이스라인은 Lin 등의 실제 HASFL을 대상으로 검토하는 편이 맞다.** 그 방법을 선택한다면 joint batch-size/model-split 제어, Client/Server common·non-common 부분, 집계 주기와 시스템 가정을 논문에 맞춰 연결해야 한다. 우리 고정cut·FCFS에 단순 width 제어만 추가하는 것은 그 방법의 구현이 아니다. 저자 공개 구현 링크는 이번에 확인한 1차 자료에서 확보하지 못했으므로 원문 구현/미공개 선택을 구분한 별도 검토가 필요하다.

제공된 저장소는 자원에 따른 모델 폭 조절을 다루는 **보조 FL 비교**를 별도 연구 질문으로 둘 때 의미가 있다. 다만 Client가 전체 모델을 학습하는 조건을 우리 split compute 예산에서 감당할 수 있는지도 먼저 확인해야 한다.

현재 완료된 것은 저장소 정체 대조·고정 원본 보관·의존성·CLI·구문·데이터 분할 확인·필요 변경점 정리다. 학습 어댑터·CUDA 실행·성능 비교는 미구현/미실행이다. [최종 상태](../../../src/results/20261119_hasfl_baseline_review/status.json) · [보존 확인](../../../src/results/20261119_hasfl_baseline_review/preservation_verification.json).

Phase D는 기존 `status.completed`를 유지한다. 새 학습·평가·재개·후속 자동실험을 등록하지 않았다. 이 작업에서 생성한 정확도/시간/큐 측정은 없으므로 실험 표준4그림을 새로 만들지 않았다.
