# FedOptima 원본 실행과 baseline 코드 조사

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-04 (Asia/Seoul).

사용자가 지정한 [blessonvar/FedOptima](https://github.com/blessonvar/FedOptima)를 내려받아 기존 `hsfl-keepalive`의 GPU0 A5000에서 기본 설정 학습을 완료했다. 서버와 Client0/1 모두 exit0이다. 논문의 여섯 baseline에 대응하는 구현 경로를 조사했으며, baseline 자체 학습은 실행하지 않았다.

## 다운로드와 환경

- 위치: [`src/reference_external/FedOptima/`](../../../src/reference_external/FedOptima/). 고정 commit: `3eba341c7f4ca4fafc450ec2714a05484a14fdb8`.
- 원본 Git 추적 파일48개는 변경하지 않았다. [당시 소스 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0902)와 [SHA-256 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0903)을 보존한다.
- 기존 Python3.10.12 / PyTorch2.4.0+cu121 / torchvision0.19.0+cu121를 사용했다. 저자의 `requirements.txt`는 PyTorch1.4 및 존재하지 않는 로컬 `file://` 패키지 경로를 포함하므로 전체 설치하지 않았다.
- CLI의 최초 오류는 `ModuleNotFoundError: nltk`였다. 소스 import 조사로 누락된 `nltk`, `memory_profiler`, `tqdm`을 확인하고 `.hsfl_deps/` 전용 경로에 설치했다. 기존 전역 패키지는 바꾸지 않았다.
- 설치 명령은 컨테이너 안의 `python -m pip install --target /workspace/HSFL/src/reference_external/FedOptima/.hsfl_deps --only-binary=:all: --report /workspace/HSFL/src/results/20261104_fedoptima/dependency_install.json nltk memory-profiler tqdm`이다. 설치된 버전과 의존성은 [설치 보고서 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0904), [로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0905)를 따른다.
- 설치 및 실행에 새 컨테이너·이미지·데이터·초기 가중치 다운로드는 없었다. `data/CIFAR-10/train`과 `test`를 기존 `src/datasets/cifar10/`에 연결했다.

## 실제 학습 결과

2026-11-04 17:25 KST 실행. 원본 `config.json`의 CIFAR-10 / VGG5 / Client2명×10,000장 / IID / B100 / cut1 / SGD0.01 / validation10회 / UL·DL50 설정을 유지했다. 충돌 방지를 위해 TCP 포트를35257로 바꾸고 실험명과 CPU thread 수2만 설정했다. 원본 내부 seed1994를 사용하며 NA의 seed42 실험과 동일 조건 비교가 아니다.

| 항목 | 결과 |
|---|---:|
| Validation 횟수 | 10 |
| 첫 → 마지막 Validation 정확도 | 23.26 → 45.00% |
| 마지막 Validation loss | 1.55 |
| 원본의 반올림된 training time | 34.9초 |
| 서버·Client 기동/종료 포함 wall | 42.077초 |
| 서버 / Client0 / Client1 종료 코드 | 0 / 0 / 0 |

기본 `val_rate=1`은 CIFAR-10 공식 test10,000장을 모두 validation으로 사용하고 별도 Test 단계를 비활성화한다. 따라서 CSV의 `test_accuracy=0.0`은 비활성화된 항목의 기본값이다. **45.00%는 Validation 정확도이며 독립 Test 정확도로 보고하지 않는다.** Validation 요청은 Client들의 비동기 epoch 진행에서 모이므로10회 검증을 동기식10round와 동일시하지 않는다.

서버1개와 Client2개 프로세스가 GPU0 한 장을 공유했다. 원본 loopback TCP와 sleep 기반 bandwidth limiter를 사용했으며 Mininet·독립 장치·커널 링크 대역폭 측정이 아니다. 원본 시간 지표는 저자의 계측 정의를 그대로 보존한다. 실제 처리량·idle 개선 또는 NA 대비 속도/정확도 우열은 이 실행으로 판정하지 않는다.

원본 `MODEL_SAVE=False`를 유지해 새 checkpoint는0개다. 기존 최종5개 모델과 보관 대장은 유지했다. GPU 검사·회귀 suite는 실행하지 않았다.

[실행 설정 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0906) · [역할별 정확한 명령·환경 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0907) · [원본 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0908) · [원시 결과 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0909) · [서버 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0910) · [Client0 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0911) · [Client1 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0912).

## 논문의 baseline이 모두 구현되어 있는가

[논문 §V-B](https://arxiv.org/html/2504.13850v1#S5.SS2)는 FL, SplitFed, PiPar, FedAsync, FedBuff, OAFL 여섯 비교군을 명시한다. 공개 저장소에는 **여섯 방법에 대응하는 구성 요소와 설정 분기가 있다. 다만 이름별 공식 preset·실험 manifest·일괄 비교 실행기는 없으며, 여섯 방법의 완전한 재현과 현재 환경의 학습 성공은 아직 검증하지 않았다.**

`asynchronisation`은 Shared AsyncServer/AsyncClient 사용 여부이고, `async_agg`는 모델 집계의 비동기 여부다. 서로 다른 설정이므로 OAFL은 `asynchronisation=false`, `async_agg=true` 조합으로 대응한다.

| Baseline | 확인한 코드 | 대응 설정·판정 |
|---|---|---|
| FL / FedAvg 방식 | `ServerModel.train_on_client`, `Aggregator.aggregate` | 전체 모델을 Client에서 학습(`layer_num_on_client=-1`), `asynchronisation=false`, `async_agg=false`, `auxiliary=null`. 동기 평균 경로로 판단. |
| SplitFed | `Client.train_split`, `ServerModel.train_split`, `Aggregator` | 양쪽 모델을 학습·merge/평균/split, `asynchronisation=false`, `async_agg=false`, `auxiliary=null`, `pipe_batch_num=1`. 대응 경로로 판단하며 우리 SplitFedV2와 동일 구현이라는 뜻은 아니다. |
| PiPar | 위 split 루프의 `PIPE_BATCH_NUM`, `Server.run_a_process`, `recommend_parameter` | microbatch pipeline·분할/배치 추천 코드가 있음. `asynchronisation=false`, `async_agg=false`, `auxiliary=null`, `pipe_batch_num>1`, `async_comm=true`. PiPar 이름으로 지정된 preset은 없어 논문 방법과의 상세 동등성은 추가 대조 필요. |
| FedAsync | `AsyncServerModel.fedasync_aggregation`, `AsyncClient.fedasync_aggregation` | 명시적으로 구현. 전체 Client 모델, `asynchronisation=true`, `buffer_agg=1`; staleness에 따른 가중 집계. |
| FedBuff | `AsyncServerModel.fedbuff_aggregation`, `AsyncClient.fedbuff_aggregation` | 명시적으로 구현. 전체 Client 모델, `asynchronisation=true`, `buffer_agg>1`; buffer에 모인 model difference 집계. |
| OAFL | `ServerModel.train_split`, `AsyncAggregator.aggregate` | Client별 Server 모델의 split 학습과 전체 모델 비동기 집계 결합. `asynchronisation=false`, `async_agg=true`, `auxiliary=null`. 논문의 SplitFed+FedAsync 설명에 대응하는 경로로 판단. |

여섯 설정의 `Config` 생성과 `server_init()`을 모델 연산 없이 확인했다. [기계 판독 조사표 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0913)에 후보 설정, 실제 함수 위치와 판정 근거를 저장했다. 후보 설정은 저자가 제공한 확정 preset이 아니다.

추가로 CSE-FSL을 가리키는 주석과 `async_agg=false`의 Shared Server+Aux 경로도 있다. CSE-FSL은 위 논문의 여섯 실험 baseline 목록에는 포함되지 않는다.

공개 코드의 주의점:

- `agg_all_models=true` 분기는 step counter를 포함한 payload를 기대하지만 활성 `AsyncClient.train_split`은 일반 `fedasync_aggregation`을 호출한다. 주석의 `Ours` 표시만 보고 이 flag를 켜면 호환되지 않으므로 기본값을 유지했다.
- `AsyncServerModel.train_on_server`는 `NotImplementedError`다. 위 후보 baseline은 이 cut0 경로를 사용하지 않는다.
- 기본 별도 Test 비활성화, 원본 시간 계측 정의 및 baseline별 hyperparameter도 본격 비교 전에 명시해야 한다.

## 종료와 기존 학습 보존

[완료 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-0914)에서 원본48개·진행 중 Hybrid의 frozen source57개 해시 불변, 세 역할 CUDA preflight와 exit0, TCP listener 및 scheduler thread 종료, 새 checkpoint0개·기존 모델5개와 hash를 확인했다. GPU0은 다시 idle이고 GPU1 Hybrid 학습은 계속 실행 중이었다.

활성 NA Python/YAML이나 기존 로그·지표·모델은 변경하지 않았다. 별도 학습 프레임워크나 보조 실행기 파일을 추가하지 않고 관리 명령은 inline으로 실행했다. 결과·config·snapshot은 `src/results/20261104_fedoptima/`에 보존하며 일회성 실행용 `.py`/`.sh` 파일은 남기지 않았다.
