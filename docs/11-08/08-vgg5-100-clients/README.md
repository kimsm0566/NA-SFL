# VGG5·100 Client Mininet 확장

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


GPU0(RTX A5000 24GB)에서 **100명×500장, 배치128, 기존 v6 Hybrid의 실제 Mininet 2round Smoke를 완료**했다. CIFAR-10 학습 50,000장을 중복 없이 모두 사용한다. 100round 본학습은 시작하지 않았다. 작업 시작일을 보존하여 결과 경로는 `20261108_…`이다.

## 실행 조건과 결과

| 항목 | 값 |
| --- | --- |
| 모델 / cut | 프로젝트 VGG5 / 두 번째 Conv-BN-ReLU-MaxPool 뒤 |
| 전체 / Client / Server 파라미터 | 189,130 / 19,584 / 169,546 |
| 경계 SD | 샘플당 64×8×8 FP32 |
| Client / 데이터 | 100명×500장, Dirichlet α=0.1, seed42 |
| 배치 | 128,128,128,116; drop_last 없음 |
| Fast / Slow | 80명 / 20명(ID 0,5,…,95) |
| Fast UL/DL / Slow UL/DL | 100/100 / 20/50 Mbps, RTT10ms |
| 변동 | Client별 UL/DL 독립 ±10%, round 내 고정 |
| 학습 | Adam0.001·wd0.0005, FP32, Shared Server FCFS |
| 기존 v6 유지 | W2 / 두 배치 gradient 평균 후 Client Step1회 |
| Slow 전송 | 전체배치 Prototype + Random SD10%; 13,13,13,12개 |
| Fast 전송 | 전체 SD, 기존 서버 내 Proto 분류 경로 유지 |
| 서버 Loss / BN | 기존0.8 SD +0.2(ProtoCE+0.1MSE) / Dual BN |
| 연산시간 | VGG5 FLOPs, Client1~2 / Server20 TFLOPS; 실제 실행시간이 하한 |

| Round | 정확도 | 학습구간 | 기록된 round 시간(FedAvg·평가 포함) | 초기 배포부터 평가까지 누적 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 11.22% | 26.272초 | 31.751초 | 37.564초 |
| 2 | 14.17% | 25.581초 | 31.062초 | 70.342초 |

관리 프로세스 전체 wall은 **103.787초**다. 이는 모델/데이터 준비·Mininet 생성/정리·그림 저장까지 포함한다. 정확도–시간 그래프는 초기 모델 배포부터 각 평가 완료까지의 실제 elapsed이며, FedAvg/평가/라운드별 rate 적용을 포함하고 Mininet 최초 생성과 마지막 그림 저장은 제외한다. 2round 정확도는 작동 확인 값이며 수렴 성능을 나타내지 않는다.

실제 학습의 PyTorch peak allocated는 **3.19GiB**, peak reserved는 **11.14GiB**였다. 별도의 synthetic CUDA 메모리 검사에서 100명의 두 그래프와 응답을 동시에 보관했을 때 GPU 전체 사용량은 **16.55GiB**였다. 전자는 실제 도착 순서와 서버 처리 속도에 따른 값이고, 후자는 동시 보관량을 크게 만든 메모리 확인 값이다. GPU1에서는 실행하지 않았다. 100명 실행 가능성은 확인했지만 절대 최대 인원이나 장기 안정성을 측정한 것은 아니다.

## 변경 파일

- `src/utils/na_sfl_network.py`: 기본10명을 유지하면서 명시적 `n_clients`를 topology, IP, 링크, round별 rate, TCP backlog, model transfer, 메타데이터에 전달한다. 현재 허용 범위1~100명, CID99까지 검증했다. 1~5명 사용 시 기본 Slow IDs `[0,5]`를 유효한 목록으로 직접 바꿔야 한다. 자원 정리는 실행이 소유한 namespace에만 적용한다.
- `src/models/model.py`: Conv3개+Linear2개의 VGG5, Full/Client/Server 공통 state key와 cut2 경계를 추가했다. 기존 ResNet18 분기는 보존했다. 다른 논문의 모든 VGG5 변형과 같은 모델이라는 뜻은 아니다.
- `src/utils/na_sfl_config.py`: VGG5 opt-in과 데이터/모델 경계 검증, Mininet Client 수 전달을 추가했다. VGG5는 SplitFedV2와 W2 Pipeline 경로만 허용한다.
- `src/utils/na_sfl_compute.py`: VGG5 실제 구조의 meta FLOPs/파라미터 수와 시간 설정을 대조한다. ResNet18용 수치를 VGG5에 사용하는 설정은 거절한다.
- `src/utils/na_sfl_run.py`: 실행 Client 수를 Mininet에 전달한다.
- `src/utils/na_sfl_standard_plots.py`: 100명 timeline의 모든 행을 읽을 수 있도록 높이를 늘린다. 기본10명 높이는 동일하다.
- `src/configs/na_sfl_v6_vgg5_100.yaml`: 실제 실행한 Hybrid2R 설정.
- `src/configs/na_sfl_v6_vgg5_100_sd_only.yaml`: 동일 규모 SD-only 설정. **준비만 했으며 실제100명 Smoke는 실행하지 않았다.**
- `src/tests/test_na_sfl_100_clients_control.py`: count/IP/rate/model frame, meta layout/state/profile 및 설정 검증.
- `src/tests/test_na_sfl_network_cpu.py`: 모델 없는 coordinator fixture에 기존 `ratio_controller=None` 필드를 명시.
- `src/README.md`, `AGENTS.md`: 현재 지원 범위와 완료 기록을 갱신했다.

Mininet100개 가상 Host와 실제 독립 링크/TCP 연결을 사용하지만, 모델 연산은 기존처럼 한 GPU 프로세스의 Client별 thread/CUDA stream과 단일 Server thread/stream에서 실행한다. 독립 물리 GPU100대를 배치한 실험은 아니다. Client별 데이터 축소는 라운드의 배치 수를 줄이며, 유지 중인 두 Forward graph의 메모리는 주로 배치/모델 구조에 좌우된다.

## 검증 및 보존

모델 없는 제어·socket·meta 구조·그림 검사 **70개 통과**. 기존 Matplotlib/Pyparsing 경고14개를 보존했다. GPU0의 실제 VGG5 Full/split 출력 및 Client/Server 파라미터 gradient를 B116/B128에서 비교했고 최대 절대 gradient 오차는0이었다. 이 검사는 eval 모드이며 학습모드 BN의 등가성 증명은 아니다. 학습모드 실행은 실제2R Smoke로 별도 확인했다. 독립 읽기 전용 검토에서 차단할 문제는 발견하지 않았다.

[완료 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1295)는 CPU 원시기록/해시 대조1,027항목을 통과했다. 두 round 모두50,000방문/400Server Jobs·Steps/200Client Steps, 총100,000방문/800Jobs/400Client Steps/82,040개 개별SD 전송을 확인했다. 전원 실제 kernel rate 적용, 초기 배포와 각 FedAvg의100명 model traffic, W2 두 배치 평균/동일 Client version, 전체배치 Global Prototype count(클래스당5,000)를 확인했다. 두 round의 수신→서비스 최대 대기 Queue는 각각4개였다. 큐는 처리 중 작업과 전송 중 payload를 제외한다.

미완료 Future·대기 graph·활성 worker가0이며 TCP가 drain/closed되고 실행 소유 namespace가 제거됐다. 실행 소스184개, 원시 산출물56개의 해시를 검증했다. 기존7개 checkpoint 및 registry는 동일한 해시로 보존했다. Smoke 자체 checkpoint만 유한값을 확인한 뒤 폐기했다. 조회 시 GPU0 compute 작업은 종료됐고 GPU1은 사용하지 않았다.

검증 과정에서 기존 파일의 CPU 모델4사례를 잘못 포함한 실행은 GPU-only 정책에 따라 검증 근거에서 제외했다. 해당 실행의 기존 fake fixture 실패2개와 경위를 [작업 기록 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1296)과 [검증 범위 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1297)에 남겼다. 이후 모델 검사는 GPU0만 사용했고 전체 CPU/GPU 회귀 suite는 실행하지 않았다.

Mininet 시작 시 기존 resource limit/bridge netfilter 경고가 있었으나100명 학습/전송/정리를 완료했다. 로그를 보존했고 호스트 sysctl을 변경하지 않았다. Prototype-only/RatioOpt 보류 상태도 유지한다.

## 재현 명령

기존 `hsfl-keepalive` 컨테이너만 사용한다. 결과의 frozen snapshot을 수정하지 않는다. 아래 명령은 실행 요청이 있을 때 대상 GPU가 비었는지 확인한 뒤 사용한다.

```bash
docker exec -w /workspace/HSFL/src \
  -e CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5 \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 \
  hsfl-keepalive python run_exp_main.py \
  --config configs/na_sfl_v6_vgg5_100.yaml --device 0 --smoke-test --rounds 2
```

기본 설정도2round Smoke이며100round를 자동 실행하지 않는다. 동일 config를 반복하면 고유 run ID를 만든다. 이번에 완료된 frozen 실행은 아래 원시 결과 경로다. `launch_smoke.py`는 이번1회 관리 실행용이며 기존 launch bundle이 있으면 재실행을 거절한다.

```text
src/results/20261108_vgg5_100_clients_preparation/smoke_hybrid/
  na_na_sfl_trainer_sender_pipeline_seed42_k0_f0d4df355c_20261108T151116Z_fffb3dd8/
```

완료 후 원시기록을 다시 확인하는 명령은 모델 연산 없이 실행한다.

```bash
docker exec -w /workspace/HSFL/src -e CUDA_VISIBLE_DEVICES= \
  -e PYTHONDONTWRITEBYTECODE=1 hsfl-keepalive python \
  results/20261108_vgg5_100_clients_preparation/audit_completion.py
```

## 표준 그래프 네 종류

모두 PNG/PDF와 해시 manifest를 저장했다. 대표 round는 실제 학습시간 중앙값에 가장 가까운 Round1이며, 정확도 그래프는2round Smoke의 범위다. 최대 스냅샷은 실제 FIFO 멤버를 표시하고 수신→서비스와 enqueue→dequeue를 구분해 함께 그린다.

- [라운드–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1298)
- [시간–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1299)
- [대표 라운드100 Client 도착·Server·Queue — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1300)
- [최대 Queue 스냅샷 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1301)
