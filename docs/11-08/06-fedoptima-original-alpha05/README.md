# FedOptima 원본 실행과 α=0.5 비교

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-08 (Asia/Seoul).

사용자 요청은 GPU1에서 FedOptima 원본 코드 실행, GPU0에서 기존 FedOptima의 Dirichlet α=0.5 실행이다. 기존 실행과 결과는 보존한다. 두 GPU의 사전 조회에서 compute process가 없었으며, 각 실제 시작 직전 다시 검사한다. 다른 작업이 있으면 대기 등록하지 않고 중지한다.

GPU0은 검증된 IID 실행의 격리 사본을 재사용한다. ResNet18 CIFAR/cut2, 10명×3000장, seed42, B128/마지막56, Adam .001, 새로운 FLOPs 시간 조건, Fast100/100·Slow20/50Mbps·RTT10ms·±10%를 유지한다. α는 .5, 분포는 기존 용량 제한 Dirichlet이다. 학습 최대7200초로 준비한다. 30k local visit는 비동기 관측 단위이며 동기 round가 아니다.

GPU1의 원본은 공개 HEAD `3eba341c7f4ca4fafc450ec2714a05484a14fdb8`에서 추출한다. 알고리즘 파일은 수정하지 않는다. 기본 config는 VGG5·2명×10000장·B100·SGD .01·IID·50/50Mbps이며 원래 종료 규칙도 유지한다. 이는 논문 Non-IID 조건 전체 재현이나 GPU0과 통제된 α 비교가 아니다. 사용자에게 원본 기본 설정과 기존 ResNet 설정 중 범위를 질의했으며 답변 전까지 원본 기본값을 준비한다. 이전 요청의 시간 예산을 따라 최대7200초 외부 상한을 둔다.

## 접근과 실행 계획

기존 실행기 전체를 수정하는 대신 결과 묶음의 사본만 사용한다. GPU0의 α 상수 변경만 하는 접근보다, 기본값 .1을 보존하고 .5를 명시적으로 전달하는 최소 변경을 선택한다. GPU1은 어댑터 실행 대신 원본 run.py의 server/client 프로세스를 사용한다. 원본 의존성·현재 PyTorch 호환성과 출력 경로를 먼저 확인한다. 모든 코드 실행은 기존 hsfl-keepalive 내부에서 한다.

- [x] GPU0 α 전달/분할/메타데이터 검사: 같은30k ID·각3000·disjoint·실제 .5 분할·원래 .1 기본값 보존.
- [x] 원본 commit와 모든 추출 파일 SHA 확인, 기존 로컬 CIFAR 경로 연결, 의존성 확인.
- [x] 대상 GPU별 busy 검사 후 실제 학습 시작 및 첫 측정 확인.
- [ ] 각 실행 종료 시 정확도/시간 곡선·대표 관측 구간·최대 큐 그림을 생성한다. 원본에 내부 큐 계측이 없으면 미측정으로 표시한다. 기존 지표로 존재하지 않는 큐를 추정하지 않는다.
- [ ] 종료/실패 상태·로그·명령·환경·소스 hash를 남긴다. 원본이 현재 환경에서 실패하면 실패를 보존하고 원본을 몰래 패치하거나 다른 구현으로 대체하지 않는다.

## 실제 실행 상태

### 두 실험 완료 결과 — 2026-11-08

두실험모두정상종료했다. GPU0은20:13:37KST 부모확인까지완료했고GPU1은18:36:29KST 원본early-stop으로완료했다. [통합JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1263) · [비교CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1264) · [완료감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1265). 아래진행중문단은당시시작기록이다.

| 조건 | 마지막 평가 | 최고 평가 | 마지막10평균 | 평가횟수 | 학습clock | 전체실행clock |
|---|---:|---:|---:|---:|---:|---:|
| GPU0·ResNet18/cut2·10×3000·α=.5 | 83.37% | 84.23%(279회) | 83.278% | 280 | 7200.010초 | 7244.866초 |
| GPU1·원본VGG5·8×6250·α=.5 | 66.67% | 68.12%(280회) | 63.621% | 310 | 928.210초 | 959.246초 |

GPU0은wall7200초상한으로종료했고, GPU1은최고평가280회이후30회연속최고갱신없음으로310회에종료했다. 원본최대1000000평가상한이나외부2시간상한이종료이유가아니다. native `best step=279`는0기반이므로280번째평가다. Server/Client8개모두exit0이며원본48파일·변경config4/관리6은불변이다. GPU1 `test_accuracy=0.0`은별도test비활성placeholder이며표의정확도는공식test10k를사용하는원본validation이다. Test와독립적인validation을분리한재현이아니다.

GPU0은8,414,960 local visits·26,120 Server steps·3,343,360 Server SD samples를처리했다. 마지막평가는중단전7190.943초에서기록됐고그뒤별도GPU재평가는없다. 70/75/80%최초도달은1293.440/1671.798/2626.509초(21분33초/27분52초/43분47초),85%는미도달이다. GPU1은60%최초452.583초(시작준비포함보정clock),70%는미도달이다.

관측정의가다르다. GPU0의280은30k local visits마다평가하는비동기관측이며동기FedAvg round가아니다. GPU1의310은원본validation관측이다. GPU0학습clock은초기모델배포~stop요청이고GPU1원본trainingclock은서버학습시작~종료다. 전체실행clock은각실행기가보고한준비/정리/그래프포함시간이다. 모델·Client수·표본수·seed·optimizer·네트워크/pacing·물리GPU가달라두새실험의속도나정확도를직접순위화하지않는다. 논문의82.4%결과를GPU1에서재현하지못했으며논문CPU Testbed 전체환경을재현한실험으로표현하지않는다.

**같은GPU0·같은100관측지점의과거대조**: 이전α=.1은36.19%, 새α=.5는75.26%다. 초기모델·같은전체30k pool·연산/네트워크/Adam/모델/배치설정일치를확인했다. 두실행의비동기처리순서·동시호스트부하및단일seed한계가있으므로모든Non-IID조건의인과기여량이나일반적성능차이로확정하지않는다.

Idle은정의별로분리했다. GPU0은training-start~stop-request의7200.107초에서pacing포함학습compute phase합집합외비율로Fast한명평균82.9675%,Slow한명평균85.4013%,Server84.1936%다. 평가/집계/모델전송도분모에포함하며통신대기만이나물리GPUidle이아니다. GPU1원본은Server수신대기76.65초/928.21초=8.2578%,Client의별도집계대기는평균85.2897초/9.1896%다. `client_idle=0`은그원본Gradient-wait계측항일뿐전체Client idle0을뜻하지않는다. 이두계측을같은idle로직접비교하지않는다. 상세client별초/비율은통합JSON에있다.

| 표준 그림 | GPU0 | GPU1 |
|---|---|---|
| 라운드/정확도(각자의관측단위) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1266) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1267) |
| 시간/정확도 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1268) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1269) |
| 대표관측타임라인 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1270) | [PNG: 미계측표시 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1271) |
| 최대Queue스냅샷 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1272) | [PNG: 미계측표시 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1273) |

각각PDF도같은폴더에있다. GPU0은실제counter-scheduler의SD sample buffer이며Job FIFO로변환하지않는다. GPU1원본은내부Queue/수신/서비스계측이없어해당두그림에자료없음을표시했다.

완료후CPU읽기감사에서GPU0 source/관리913·native119artifact·GPU1 원본48/관리6·두실험4종PNG/PDF16개및GPU0 final checkpoint SHA를확인했다. 통합보고만추가했고새학습/추가평가/기존학습source수정은없다. 현재장치사용가능상태는이번결과판정과별개이며재평가로검증하지않았다.

### 사용자 후속 수정 — 논문 Client 수

사용자가 원본기본2명이아닌논문Client수를요청했다. 논문 [§5.2/Table3](https://arxiv.org/html/2504.13850v2#S5.SS2)는CIFAR10/VGG5 TestbedA **8명**, TinyImageNet/MobileNetV3 TestbedB **16명**이다. 따라서GPU1에서별도 `src/results/20261108_fedoptima_paper8_gpu1/`를준비하고 **18:20:30 KST supervisor580554/server580567/Client580586~580593**으로fresh실행했다. 현재상태는 [8명실험status — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1274)를우선한다. 앞선2명실행은완료된동작확인이력이며이후실험을대체하지않는다.

새GPU1원본48파일은바이트동일하며 config만4개변경했다: client_num8, data_size6250(전체50k), dataset_split balance_non_iid(원본내부α=.5), max_val_step1000000(기본10평가상한제거·외부최대7200초유지). 원본30평가연속개선없음종료는유지한다. 원본분할함수로8×6250 disjoint·전체50k ID/클래스별수/분할pickle SHA를미리확인해동시캐시작성경쟁을피했다. B100/drop_last=True라각Client local epoch당6200방문/50미사용이며매epoch셔플한다. [데이터/관리제어검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1275) · [원본출처/변경config — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1276).

실제GPU1 Server+8Client 모두CUDA할당/첫8평가28.69%를확인했다. 8명시작을2시간완료로표현하지않는다. 기존30무개선early-stop이먼저만족하면2시간전에끝날수있다. 원본실행은Mininet/±10%/새FLOPs로교체하지않았으며50Mbps소프트웨어pacing/원본seed1994/SGD.01이다. 논문의8대RaspberryPi CPU환경/4그룹연산속도나2.95시간82.4%를완전재현한다고주장하지않는다. GPU0과모델·표본수·실행환경이달라직접적인α효과비교가아니다.

활성 `20261108_fedoptima_paper8_gpu1/pristine`48파일·관리해시6개·config/분할은수정하지않는다. 종료시원본CSV 또는시간상한부분종료시실제progress-log의평가를집계해4그림을생성한다. 원본Queue미계측은그대로표시한다. UTC로그파싱과부분progress복구를수정한관리사본을사용하며원래2명소스/관리/오류파생물은모두보존했다.

실행은기존컨테이너 `/workspace/HSFL/src`에서 `CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u results/20261108_fedoptima_paper8_gpu1/supervisor.py`다. 실제원본server1/client8이같은물리GPU1을공유한다.

### 최초 실행 이력

GPU0은 **18:12:41 KST** supervisor578015/child578021로 본학습을 시작했다. 분할/메타데이터 제어2개를 RED→GREEN으로 확인했다. 실제 같은30k ID·각3000장·.5 분할 및 .1 기본값 보존을 검사했다. launch_source의 기존 실행 대비 변경은 α 전달/메타데이터/그림 제목 세 파일뿐이며 canonical 및 이전915사본은 수정하지 않았다. 초기 실제8회 관측은39.94%였고 본학습은 계속 진행한다. 시작은2시간 실험 완료를 뜻하지 않는다. 현재 상태는 [GPU0 status — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1277)를 따른다. 활성 source/관리913개 해시 대상 파일을 수정하지 않는다.

GPU1은 **18:14:06~18:14:58 KST** 원본 기본 실행을 정상 종료했다. server/client0/client1 모두 exit0이고 원본48파일 및 기본config의 바이트 동일성을 확인했다. 기본 최대10회 평가라 학습38.39초·실행부터보고완료52.43초에 종료했으며, 마지막/최고 평가44.44%다. 원본 `val_rate=1`이므로 공식test10k가 native validation으로 사용되고 별도 test는 비활성이다. CSV의 `test_accuracy=0.0`은 test 비활성 placeholder이며 정확도로 해석하지 않는다. 원본seed1994/IID/SGD.01/기본VGG5/Client2·50/50Mbps 소프트웨어 sleep 전송률 제한이고, GPU0의Mininet·±10%·새FLOPs와 조건이 다르다. 원본 학습소스는 수정하지 않았으며 환경은 기존PyTorch2.4/CUDA12.1·기존vendored 의존성을 재사용했다. 원본 requirements의 Torch1.4 환경 또는 논문 모든 조건을 재현했다는 의미는 아니다.

최초 관리 보고가 원본UTC 로그 시각을KST로 해석한 시간축 오류를 발견했다. 음수elapsed 검사를 재현하고 기존 파생2JSON/4그림을 `clock_parse_error/`에 보존한 뒤 **학습 재실행 없이** UTC로 바로잡았다. 현재 root의 시간축은 시작/배포 약10.05초를 포함하며 원본정수초 time_line에 따른±0.5초 반올림 오차가 있다. 원본 내부Queue/SD도착/서비스 계측이 없어 해당 두 그림은 미측정으로 표시한다. 물리GPU idle이나 Client별 통신 대기를 만들어내지 않는다. [완료감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1278)와 [측정 범위 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1279)를 우선한다.

GPU1 표준 네 그래프: [관측/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1280), [실제누적시간/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1281), [대표관측 타임라인: 미측정 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1282), [최대Queue: 미측정 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1283). 각PDF와four_plot_manifest도같은폴더에있다. GPU0은종료시자동4그림을생성한다.

실행 명령은 기존컨테이너 `/workspace/HSFL/src`에서 다음과 같다. **현재 폴더는이미실행했으므로재실행하면중복거부하며, 재현할때는새결과사본경로를준비한다.**

```bash
CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u results/20261108_fedoptima_alpha05_gpu0/supervisor.py
CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u results/20261108_fedoptima_original_gpu1/supervisor.py
```

GPU1이 실행한 실제 원본 명령은 `python -u ../pristine/run.py -s`와 `python -u ../pristine/run.py -i 0`, `python -u ../pristine/run.py -i 1`이며 cwd는원본묶음 `native_run/`, PYTHONPATH는같은묶음 `vendor_deps/`다. 실제관리자가절대경로로실행하고기존CIFAR를data/train·test링크로연결했다. 원본출력CSV·로그·소스48·실행config·기존7모델은보존했다. GPU1은정상해제했고후속장기실험을자동실행하지않는다.

GPU0 결과: `src/results/20261108_fedoptima_alpha05_gpu0/`
GPU1 결과: `src/results/20261108_fedoptima_original_gpu1/`
