# HASFL 기반 FLOPs/FLOPS 시간 시뮬레이션 — 구현·검증 보고서

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


2026-11-06 완료. 기존 학습 경로와 결과를 보존하고 `run_exp_main.py simulate`에 **CPU timing-only 이산사건 시뮬레이터**를 추가했다. 실제 모델 가중치 학습, CUDA 실행, Mininet 실행, Accuracy/TTA 산출은 하지 않았다.

[사용자 명세](spec.txt) · [구현 계획·결정 기록](PLAN.md) · [보존한 HASFL 논문 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1017) · [최종 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1018)

## 1. 구현 범위와 가정

- 시간은 `FLOPs / (TFLOPS × 10^12)`다. 논문 Eq.(28), Eq.(31)(PDF8·9쪽)의 연산량/성능 방식을 적용하고 TableI(PDF12쪽)의 **Client Uniform[1,2] TFLOPS / Server20 TFLOPS**를 기본 가정으로 사용한다. Server5/10 TFLOPS는 이 연구의 추가 민감도 조건이다.
- 논문의 전체 네트워크·알고리즘을 재현한 결과가 아니다. 기존 NA-SFL의 독립 링크, Fast100/100·Slow20/50 Mbps UL/DL, RTT10ms, UL/DL 독립 round별 ±10%를 사용한다. Slow ID는0,5,10,…이며 네트워크 등급과 Client 연산 성능 추첨은 독립이다.
- `1 MAC=2 FLOPs`. 실제 PyTorch 구조를 meta tensor/FX로 분석한다. 네 모델의 미지원 FX 연산은0개다. BN7/element, ReLU1/element, MaxPool 비교 연산, residual add, prototype 평균/gradient merge를 명시적으로 포함한다.
- Backward는 모델 Forward의2배 추정(1.5/2/3 지원), Adam은 parameter당14 scalar operations/step 추정이다. **Loss/softmax/MSE·Global Prototype bank·BN통계 갱신·RNG/unique/sort·메모리 복사/할당·autograd bookkeeping·정확한 Adam 세부 연산은 제외**한다. 전체 연산량의 엄밀한 실측이 아니며 [계산 관례와 제외 항목 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1019)에 모두 남겼다.
- 기존 0.3/0.6초 pacing, GPU 성능 배수·Jetson 환산값, 실제 대기 sleep을 더하지 않는다. 실제 Xavier NX latency나 실측 GPU 처리량으로 해석하지 않는다.
- 한 Round의 학습 구간만 모델링한다. 모델 배포·FedAvg·평가·실제 TCP framing/packet/header/retransmission·공유 무선 경쟁·GPU간 자원 경쟁은 제외한다. `execution_wall_seconds`는 시뮬레이터/출력/그래프를 만드는 실제 CPU 실행 시간이며 `round_train_time`과 다르다.

## 2. 모델과 FLOPs

B128 float32 기준이다. Client/Server Forward 열은 원본 SD128개를 각 모델에 넣는 구조 FLOPs이고, 실제 Job의 Server 비용은 SD branch + 해당 배치의 실제 클래스 수 C인 Proto branch + 평균/merge + Adam을 합산한다. B1/56/128 meta shape를 검증했다.

| 모델 | Cut | 전체 Params | Client Params | Server Params | 샘플당 Cut shape | B128 SD MiB | Client F GFLOPs | Server F GFLOPs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vgg5 | conv2_pool | 189,130 | 19,584 | 169,546 | [64, 8, 8] | 2 | 1.495794 | 0.643008 |
| vgg9 | conv4_pool | 2,230,218 | 260,928 | 1,969,290 | [128, 8, 8] | 4 | 24.848105 | 14.812088 |
| resnet20_cifar | basicblock5 | 269,722 | 46,992 | 222,730 | [32, 16, 16] | 4 | 6.010438 | 4.575102 |
| resnet18_cifar | cut2 | 11,173,962 | 675,392 | 10,498,570 | [128, 16, 16] | 16 | 73.991717 | 68.850812 |

VGG5/VGG9는 명세의 명시적 구조다. ResNet20은 CIFAR 원래 **Option A shortcut(공간 stride slicing+channel zero padding)**를 채택해269,722 parameters이며, block5의 residual 합산 후에 분할한다. ResNet18은 기존 `models.model`의 Full/Client/Server와 cut2를 그대로 사용한다. Server BN은 기존 Dual BN wrapper와 호환되며 SD/Proto가 learned affine을 공유한다.

[모델 Profile CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1020)에는 B1/56/128·Client1/1.5/2 TFLOPS의 F/B 시간, Server20 TFLOPS Fast/Slow 기준 service time과 byte를 기록했다. 이 표의 reference class 수는 min(B,10)이며 **실제 시뮬레이션은 매 Job의 C를 사용**한다.

## 3. 전송·이벤트·idle 정의

Fast는 SD+labels만 업로드하고 **Server가 Proto를 생성**한다. Slow는 전체 배치 Proto/classes/counts + Random SD10%/labels/indices를 한 Job으로 보낸다. K는 기존 half-up 규칙으로 B128→13, B56→6이다. D를 샘플당 feature element 수라 하면 tensor bytes는 다음과 같다.

| 그룹 | UL bytes | DL bytes |
| --- | --- | --- |
| Fast | 4BD+8B | 4BD |
| Slow | 4(C+K)D+16C+12K | 4(C+K)D+8C+4K |

- Client별 UL Sender와 DL은 독립 자원이고 같은 방향은 직렬화한다. 전송 시간은 bytes×8/(Mbps×10^6), 편도 전파는RTT/2다. `*_serialization_end`에서 Sender가 비고, `upload_end/download_end`는 전파까지 포함한 **완전 수신**이다.
- Server는 완전 수신 FCFS이며 동일 도착 시각은 `(client_id,batch_id)` 순서다. 처리 중 Job은 큐에서 제외한다. Server는 Job마다 F/B/Adam1회이고 DL 전송 완료를 기다리지 않고 다음 Job을 처리한다. Concat은 없다.
- v5는 한 Forward/응답/Backward/Step 후 다음 배치다. v6는 같은 Client 버전에서 두 Forward를 진행하며 첫 UL과 두 번째 Forward가 겹친다. 두 Forward 완료 후 도착한 gradient 순으로 Backward하고 각각1/group_size를 누적한 뒤 한 번 Step한다. 홀수 마지막 그룹은 singleton이다. 모델 버전은 실제 weight가 아닌 round 내부 카운터다.
- 학습 종료는 모든 Client의 최종 optimizer 완료와 이벤트 drain이다. B24 기준 N10은240 Jobs / v5 Client240 Steps / v6 Client120 Steps, N50은1200/1200/600이다. Server Steps는 양쪽 동일하다.
- `queue_mean_depth=∫Qdt/T`, `total_queue_wait=∫Qdt`; 큐가 비어 있어도 Server는 처리 중일 수 있다. Max depth는 유한 지속시간이 있는 settled queue의 최대다.
- Server idle=(T−합산 Server compute)/T. Client idle은 `(T−F/B/Adam busy)/T`이며, compute와 겹치는 구간을 제거한 UL wait → gradient wait → round-end wait로 분할한다. v6의 raw wait 합계를 idle로 더하지 않는다.
- 여러 round의 빈 큐/Server/Client 비율은 **누적 시간으로 가중**, Queue wait는 총 wait/총 Jobs, 최대치는 모든 round의 최대다. time·byte·completion 등의 나머지 summary 열은 round 산술평균이며 `*_all_rounds` 열은 합계다. 소수 표기의 `job_count/client_updates`도 round당 평균이다.

## 4. 워크로드·재현성

`capacity_stress`와 `dataset_fixed`는 별도 결과다.

- 기본 capacity는24개의 **완전한 B128 = Client당3072 가상 방문**, N50은153,600이다. 이는 CIFAR 실제 데이터 확장이 아니라 부하 실험이다. 마지막 B56의 기존3000방문 형태는 `--last-batch-size 56`으로 설정한다.
- 가상 label은 Client별 Dirichletα.1 class 확률과 `(seed,round,client,batch)` 전용 RNG로 생성하며 그 배치에서 등장한 class/count를 쓴다. 기존 실제 CIFAR 분할과 동일한 label 추적이라고 주장하지 않는다.
- dataset-fixed는 로컬 CIFAR10 labels와 기존 disjoint balanced Dirichlet allocator를 사용한다. 30,000/50,000개 전체 ID를 중복 없이 분배하고 나머지quota는 Client ID 순으로1개씩 배정한다. Client당 샘플·batch 수와 마지막 partial batch가 감소/변경된다. 데이터 다운로드나 실제 이미지 학습은 없다.
- compute/network/workload RNG가 독립이고 Client ID 기반이므로 N10의 compute·network prefix는 N50과 같다. N10 network trace는 활성 `round_link_rates`와 일치한다. v5/v6 및 model/Server capacity는 동일 workload/compute/network hash를 공유한다.
- `--seed`는 compute/workload seed이며, 네트워크 seed는 YAML의 `network.rate_seed`로 별도 설정한다. 입력 trace·해시·resolved YAML·환경 버전·동결 source/dependency snapshot·artifact manifest를 각 결과에 저장한다.

## 5. 기본 비교 결과

N50 / Server20 TFLOPS / 3개 simulated rounds. Round time은 평균, 최대 Queue는3round 중 최대다. Queue wait 단위는ms/Job이다.

| 모델 | 방법 | Round s | Server idle % | 평균 Queue Jobs | Queue wait ms | 최대 Queue | Fast idle % | Slow idle % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vgg5 | v5 | 9.095 | 98.907 | 0.000112 | 0.001 | 1 | 99.209 | 99.209 |
| vgg5 | v6 | 6.767 | 98.531 | 0.000204 | 0.001 | 2 | 98.937 | 98.937 |
| vgg9 | v5 | 19.160 | 88.067 | 0.053632 | 0.856 | 14 | 93.764 | 93.765 |
| vgg9 | v6 | 14.005 | 83.675 | 0.074069 | 0.864 | 14 | 91.469 | 91.471 |
| resnet20_cifar | v5 | 18.100 | 96.099 | 0.001450 | 0.022 | 3 | 98.403 | 98.403 |
| resnet20_cifar | v6 | 13.488 | 94.766 | 0.002272 | 0.026 | 2 | 97.857 | 97.858 |
| resnet18_cifar | v5 | 74.648 | 85.761 | 0.079746 | 4.961 | 17 | 95.234 | 95.235 |
| resnet18_cifar | v6 | 55.053 | 80.693 | 0.123282 | 5.656 | 17 | 93.538 | 93.539 |

ResNet18의 N10 / Server20 조건은 v5 **72.204초 → v6 53.719초**로 약25.60% 짧다. 이 값은 새로운 연산 가정의 시뮬레이션이며 기존 GPU 학습82/102초와 직접 실측 비교하지 않는다. 작은 모델은 compute도 줄지만 SD 송수신이 남으므로 Client/Server compute idle이 높다. Server20 / N50에서 큰 순간 큐가 있어도 평균 대기는 작아 지속 포화와 구분해야 한다.

[전체 비교 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1021) · [라운드별 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1022) · [Client 분해 CSV.gz — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1023)

[Server idle 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1024)

## 6. 낮은 Server 성능과 확장 조건

ResNet18 / Server5 TFLOPS. N50은 기본3round 집계, N80은 별도1round 확장 확인이다.

| N | 방법 | Rounds | Round s | Server 사용률 % | 평균 Queue | 평균 wait s | 최대 Queue | 빈 큐 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50 | v5 | 3 | 77.261 | 55.028 | 1.117 | 0.072 | 33 | 65.135 |
| 50 | v6 | 3 | 58.175 | 73.081 | 3.073 | 0.149 | 47 | 47.332 |
| 80 | v5 | 1 | 81.007 | 83.849 | 4.130 | 0.174 | 57 | 24.853 |
| 80 | v6 | 1 | 73.906 | 91.905 | 34.295 | 1.320 | 103 | 9.524 |

N50 / Server5에서 v6는 서버를 약73.08% 사용하고 큐 대기가 증가하지만 아직 학습 전 구간의 완전 포화는 아니다. 확장 확인 N80 / Server5 / v6에서는 사용률91.90%, 평균 Queue34.29 Jobs, 빈 큐9.52%로 서버 대기 병목이 뚜렷하다. 이는 검사한 모델/가정/round의 관찰이며 **일반적인 최대 Client 수나 물리 GPU 수용량을 뜻하지 않는다**. v6의 더 많은 in-flight가 서비스율을 높이지는 않으므로 낮은 Server 용량에서는 queue를 더 크게 만들 수 있다.

다음 그림은 N10~80 모두 **round1**만 사용해 동일 시나리오로 비교한다.

[확장 Queue 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1025)

## 7. 연산 추정 민감도와 dataset-fixed

ResNet18 / v6 / N50 / Server20 / round1. 각 설정을 독립 실행했으며 전체 조합의 교차 실험은 하지 않았다.

| 가정 | Round s | Server idle % | 평균 Queue |
| --- | --- | --- | --- |
| Client 모두1 TFLOPS | 56.212 | 81.090 | 0.107943 |
| Client 모두1.5 TFLOPS | 55.330 | 80.789 | 0.114127 |
| Client 모두2 TFLOPS | 54.901 | 80.639 | 0.111304 |
| Uniform1–2 / BW2 (기준) | 55.555961 | 80.866702 | 0.114509 |
| Uniform1–2 / BW1.5 | 55.043 | 83.904 | 0.067121 |
| Uniform1–2 / BW3 | 56.634 | 74.980 | 0.230057 |

dataset-fixed30,000의 ResNet18 / Server20은 N10 v5/v6 **70.895/52.962초**, N50 **14.925/11.536초**다. N이 커질 때 Client당 방문 수가 감소하므로 capacity-stress 시간과 섞어 scaling 효과로 설명하지 않는다. 50,000개/N30·50에서는 불균등quota·partial batch·50,000 unique IDs까지 확인했다.

[고정30k 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1026) · [고정50k 확인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1027)

## 8. 검증과 보존

- 변경 전 CPU505개 → 최종 **590개 통과**, 기존 Matplotlib dependency deprecation warning14개. CUDA를 숨긴 현재 컨테이너에서 실행했다. [최종 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1028)
- 신규85개: 모델31, 이벤트엔진35, scenario13, CLI/artifact6. 독립 literal의 shape/parameter/MAC/byte/timeline/queue-area 검증, v5/v6 counts·FCFS ties·propagation·odd/zero-duration·determinism·idle 분해를 포함한다.
- 이벤트 엔진 담당자가300개 합성 불변식을, 별도 검토자가400개 독립 합성 사례를 추가 검사했다. 독립 검토의 summary 시간가중 문제는 RED2개를 확인하고 수정했다. [실패 재현 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1029)
- 최종272조건·512 simulated rounds·**356,800 Jobs**의 FCFS, Server/UL/DL 비중첩, 비용/FLOPS 시간·실제 tensor byte, group gradient scale·step/version, busy/idle 분해, queue integral, trace 동등성, dataset unique IDs, source/artifact hash를 CPU로 감사했다. 선택3round를 새로 계산해 원시 지표와 대조했다. [감사 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1030)
- 기존121 소스 중 의도한 `run_exp_main.py` dispatch만 바뀌었다. 나머지120개, 기존 결과 manifest179개, 실제 최종 checkpoint5개 및 registry 해시가 보존됐다. 학습 optimizer/model/config/기존 실험 로그를 변경하지 않았다.
- `initial_verification/`은 검토 전 집계의 보존본이다. 현재 비교는 이 폴더를 사용하지 않는다. 예전 기본 결과의 라운드 이벤트는 같지만 일부 전체 비율의 가중 방식이 수정됐다.

| 최종 실행 묶음 | 조건 | Sim rounds | Jobs |
| --- | --- | --- | --- |
| [capacity_stress — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1031) | 120 | 360 | 259,200 |
| [dataset_fixed_30000 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1032) | 40 | 40 | 9,680 |
| [dataset_fixed_50000 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1033) | 8 | 8 | 3,280 |
| [extension_60_80 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1034) | 16 | 16 | 26,880 |
| [sensitivity_backward_1p5 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1035) | 16 | 16 | 11,520 |
| [sensitivity_backward_3 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1036) | 16 | 16 | 11,520 |
| [sensitivity_client_1 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1037) | 16 | 16 | 11,520 |
| [sensitivity_client_1p5 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1038) | 16 | 16 | 11,520 |
| [sensitivity_client_2 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1039) | 16 | 16 | 11,520 |
| [smoke — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1040) | 8 | 8 | 160 |

## 9. 결과 파일과 그림

각 실행에 `config.yaml`, `environment.json`, `model_profiles.json/csv`, `compute_trace.csv`, `network_trace.csv`, `workload_trace.csv.gz`, `round_metrics.csv`, `system_summary.json/csv`, `client_metrics.csv.gz`, **`job_events.csv.gz`**, `queue_segments.csv.gz`, `status.json`, `source_snapshot/`, `manifest.json`을 저장했다. Job CSV에는 F/UL/full-receipt/Queue/Server/DL/B/Optimizer 시각, 비용, bytes, group/version/scale/step owner가 있다. gzip은 표준 CSV 압축이다.

기본 capacity와 fixed30k에는 필수8종 PNG/PDF가 있다.

1. [Queue wait vs Client 수 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1041)
2. [Server idle — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1042)
3. [Round train time — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1043)
4. [Fast/Slow Client idle — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1044)
5. [Maximum Queue — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1045)
6. [v5/v6 Queue·idle 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1046)
7. [모델별 Queue 발생 패턴 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1047)
8. [대표 Round arrival/service/Queue timeline — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1048)

모든 그림에 HASFL-style / Assumed compute capability / Timing-only 문구와 연산·통신 가정을 표시했다.

## 10. 재실행 명령

기존 컨테이너 `hsfl-keepalive`의 `/workspace/HSFL/src`에서 실행한다. 기본 output은 이미 존재하므로 새 경로를 지정해야 한다. 기존 폴더를 덮어쓰려 하면 거절한다.

```bash
# 도움말 / CPU 단위 테스트
CUDA_VISIBLE_DEVICES= python run_exp_main.py simulate --help
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests

# 네 모델 × v5/v6 × N10 × 2 batches의 가상 Smoke
CUDA_VISIBLE_DEVICES= python run_exp_main.py simulate \
  --config configs/na_sfl_simulation.yaml --smoke-test \
  --result-path results/20261106_hasfl_flops_smoke_run02

# 기본120조건 / 360 simulated rounds (4 models × 2 methods × 5 counts × 3 Server TFLOPS)
CUDA_VISIBLE_DEVICES= python run_exp_main.py simulate \
  --config configs/na_sfl_simulation.yaml \
  --result-path results/20261106_hasfl_capacity_run02

# 실제30k label/ID 고정; 실제 학습은 없음
CUDA_VISIBLE_DEVICES= python run_exp_main.py simulate \
  --config configs/na_sfl_simulation.yaml --dataset-mode dataset_fixed \
  --total-samples 30000 --server-tflops 20 --rounds 1 \
  --result-path results/20261106_hasfl_dataset_fixed_run02

# 선택 민감도: Client 모두1.5 TFLOPS, BW1.5; 별도 새 실행
CUDA_VISIBLE_DEVICES= python run_exp_main.py simulate \
  --models vgg5 resnet18_cifar --client-counts 10 50 --server-tflops 5 20 \
  --client-tflops 1.5 --backward-multiplier 1.5 --rounds 1 --no-plots \
  --result-path results/20261106_hasfl_sensitivity_run02
```

`--client-mode heterogeneous`는Uniform 설정, `--client-tflops`는 homogeneous 설정이다. `--smoke-test`는 capacity-stress 전용이며 fixed는 명시적으로 Client/round를 제한한다. B56은 `--last-batch-size 56`, 확장은 `--client-counts 60 80`, fixed50k는 `--total-samples 50000`이다. 임의 양의5배수 Client 수를 지원하지만 이는 물리 GPU 메모리 상한이 아니다.

## 11. 변경 파일

- 신규 [`simulation/models.py`](../../../src/simulation/models.py), [`profiles.py`](../../../src/simulation/profiles.py): 네 split graph, meta/FX FLOPs와 typed Job cost.
- 신규 [`engine.py`](../../../src/simulation/engine.py): 표준 라이브러리 heap event engine과 시간/큐/idle 지표.
- 신규 [`scenario.py`](../../../src/simulation/scenario.py), [`cli.py`](../../../src/simulation/cli.py), [`artifacts.py`](../../../src/simulation/artifacts.py), `__init__.py`: 설정/RNG/workload, 단일 CLI, 표/그림/snapshot.
- 신규 [`na_sfl_simulation.yaml`](../../../src/configs/na_sfl_simulation.yaml), `tests/test_na_sfl_sim_{models,engine,scenario,cli}_cpu.py`4개.
- 수정 [`run_exp_main.py`](../../../src/run_exp_main.py): `simulate` 분기를 training parser 전에 lazy dispatch. 기존 인자를 그대로 사용하면 원래 학습 경로다.
- 현재 소스 안내/AGENTS와 이 문서·계획·첨부 명세 복사본을 추가했다. Python 패키지/컨테이너/시스템 네트워크 설정은 바꾸지 않았다.
