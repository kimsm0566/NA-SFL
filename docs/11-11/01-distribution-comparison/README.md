# VGG5·100명 데이터 분포 비교 실행 계획

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-11

**2026-11-12 재개 후 상태:** α=.5 FedOptima는 15회 평가/Early Stopping 뒤 기존 모델 보존 검사 `KeyError: 'bytes'`로 종료 처리가 실패했다. 마지막11.01%/최고19.86%/last10평균15.167%이며 IID 세 방법은 미실행이다. 현재 학습 프로세스는 없다. 최신 상태는 [재개 보고](../../11-12/01-distribution-resume/README.md)와 `20261112_vgg5_100_distribution_resume_gpu0/status.json`을 따른다. 아래 `skipped_busy`는 보존된 이전 종료 이력이다.

## 최신 확인: 2개 완료, 후속 4개 미실행

전체 실행기는 2026-11-11 02:57:00 KST에 `skipped_busy`로 종료했다. α=.5의 v6와 SplitFedV2만 완료했고, α=.5 FedOptima와 IID 세 방법은 시작하지 않았다. 중단 당시 GPU guard는 compute process 없음/사용률1%를 기록했다. 따라서 실제 외부 작업으로 막혔다고 단정하지 않는다. 후속 조회에서는 GPU0에 CUDA process PID471269가 확인되어 재개하지 않았다. 자동 대기 큐는 없다.

| 분포 | 방법 | 완료 round | 마지막 정확도 | 최고 정확도 | 마지막10 평균 | 초기 배포~마지막 평가 elapsed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| α=.5 | NA-SFLv6 | 82 | 67.96% | 71.86% (R72) | 70.244% | 4,222.647초 (70분23초) |
| α=.5 | SplitFedV2 | 64 | 72.17% | 73.43% (R54) | 72.166% | 2,511.825초 (41분52초) |

두 방법 모두 최고 정확도 갱신 없이 10회 평가가 이어져 Early Stopping됐다. 최근10회 평균75% 초과에는 도달하지 못했다. 완료된 두 방법의 표준 PNG/PDF 총16개를 manifest hash와 대조했다.

| 표준 그래프 | NA-SFLv6 | SplitFedV2 |
| --- | --- | --- |
| 라운드/정확도 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1377) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1378) |
| 시간/정확도 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1379) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1380) |
| 대표 라운드 타임라인 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1381) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1382) |
| 최대 큐 스냅샷 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1383) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1384) |

[두 방법 라운드 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1385) · [시간 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1386) · [중단 당시 GPU guard — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1387). 아래의 시작/진행 문단은 당시 이력이다.

사용자 요청: 직전 세 방법의 설정을 유지하고 데이터 분포만 Dirichlet α=0.5와 IID로 바꿔 실행한다.

**Goal:** GPU0에서 NA-SFLv6 → SplitFedV2 → FedOptima를 α=0.5, IID 순서로 총 여섯 번 fresh 학습한다.

**Architecture:** 완료된 `20261110_vgg5_100_early_stopping_gpu0`의 동결 소스·실행기를 별도 결과 묶음으로 복제한다. 모델/학습 알고리즘은 보존하고 설정과 결과 경로만 변경한다. FedOptima의 config 기록에 남아 있는 고정 α=0.1 표기는 실제 settings를 기록하도록 새 사본에서만 수정한다.

**Tech Stack:** 기존 hsfl-keepalive, PyTorch/CUDA, Mininet TCP, 기존 표준 4종 그래프 생성기.

**Spec:** 이 대화의 동일 설정·분포만 변경 지시와 프로젝트 AGENTS.md.

## 공통 조건

- CIFAR10 50,000장, VGG5/cut2, 100명×500장, B128/마지막116, seed42, Adam0.001/weight_decay0.0005.
- Fast80/Slow20, 100/100 대 20/50Mbps, RTT10ms, 독립 라운드별 ±10%, 동일 FLOPs/FLOPS·초기값.
- 원래 v6의 Slow SD10%+전체배치 Prototype, DualBN/MSE, W2/두 batch 평균 업데이트 유지.
- 방법별 최근 공식 10회 평균 정확도 strict >75%, 최고 정확도 strict 갱신 없는 10회 연속, 36,000초 중 먼저 충족하는 조건으로 종료.
- FedOptima의 공식 평가는 완료 local visit 50,000회 단위이며 동기 global round와 구분한다.
- GPU0만 사용, 각 실제 child 직전 외부 점유 시 skipped_busy로 중지하고 기다리지 않는다.
- 기존 코드·원시 결과·checkpoint·registry 보존. 새 결과는 `src/results/20261111_vgg5_100_distributions_gpu0/` 및 조건별 날짜 접두사 묶음에 둔다.
- 각 방법 완료 시 표준 4종 PNG/PDF와 manifest, 조건별 비교 CSV/JSON 및 라운드·시간 곡선을 자동 저장한다.

## 작업과 검증

1. [x] 기존 실행 경로를 재사용한 α=0.5/IID 사본 준비. 설정 diff를 분포·출력 경로로 제한하고 100×500 disjoint 분할, 같은 총 train IDs, 방법 간 partition/data hash 일치를 확인한다. 고정 α 표기 회귀를 RED→GREEN으로 확인한다.
2. [x] 기존 메모리 수명·CUDA 수치·세 방법 Mininet Smoke의 적용 범위를 기록하고 종료 제어 검사 및 최종 검토를 수행한다. 소스/관리/입력 SHA를 동결한 뒤 GPU0에서 여섯 본학습을 순차 실행한다. 실제 시작·완료 상태는 아래 결과 묶음에서 확인한다.

Interfaces: 준비가 만드는 조건별 `settings.json`·`inputs/*_main.yaml`·동결 SHA 목록을 기존 worker/supervisor가 소비한다. coordinator는 조건별 `status.json`과 완료 감사를 확인한 뒤에만 다음 조건을 실행한다.

Review focus: 실험 간 데이터 혼입, α 기록과 실제 allocator 불일치, 이전 완료 v6의 잘못된 재사용, busy GPU에서 후속 시작, 이전 checkpoint/소스 변경을 확인한다.

기존 검증을 그대로 재사용하며, 이번에는 모델·학습 경로를 바꾸지 않아 같은 CUDA/100명 안정성 실험을 반복하지 않는다. checkout에 Git이 없으므로 커밋 대신 파일 SHA와 복사 전후 diff로 보존한다. 실행은 사용자 요청에 따라 이 세션에서 진행한다.

## 검증과 실행 현황

2026-11-11 01:01:39 KST에 전체 관리자 PID1186762를 시작했다. α=0.5 관리자1186768/NA-SFLv6 child1186771이 첫 본학습을 시작했으며, IID는 아직 시작 전이다. 이는 여섯 방법 완료를 뜻하지 않는다. GPU1은 사용하지 않는다. 각 후속 child 직전 GPU0가 점유 중이면 기다리지 않고 중지한다.

시작 확인에서 α=.5 v6의 첫 공식 round가 완료됐고 정확도14.08%, 초기 배포부터 평가까지40.718초였다. 실제 저장 config가 α=.5/100명/seed42/동일 종료조건인지 확인했다. 이는 초기 진행값이며 수렴 결과가 아니다. GPU0의 실제 CUDA process만 확인됐고 GPU1은0%/6MiB였다.

- [전체 실시간 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1388)
- [α=0.5 실시간 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1389)
- [IID 실시간 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1390)
- [검증 결과 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1391), [20개 제어 검사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1392), [독립 검토 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1393)
- [분할 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1394): α=.5 partition SHA `bf9c7c9c697d5c04f63d9283c0e110557fdcf1c45966fa769addac429323a496`, IID `39d0a1067913bcb48e7609a2c6565a3fb87781f8e7901edb488a51940037a058`. 두 조건의 전체 sample ID 집합은 동일하다. IID는 무작위 균등 개수 분할이며 Client별 정확히 50장/class를 강제하지 않는다.

검증된 학습 소스652파일의 변경은 FedOptima의 config α 기록 한 항목뿐이며, 해당 표현식을 제외한 AST 전체가 이전과 동일하다. 정식 소스186파일/기존11개 보호 모델/registry의 SHA를 확인했다. 메타데이터 회귀는 기존 코드에서 `.1 != .5`로 실패한 뒤 수정 후 통과했다. 모델 실행 없는 설정·종료 검사 총20개와 네 YAML의 실제 `load_config` 검증을 통과했다. 이전 CUDA518tensor 수치 동일성, 100명24회 메모리 안정성, 세 방법 실제 Mininet Smoke는 재사용한 증거이며 이번 분포로 새 Smoke를 수행했다는 뜻이 아니다.

실제 시작 명령은 기존 컨테이너에서 `python -u /workspace/HSFL/src/results/20261111_vgg5_100_distributions_gpu0/run.py`였다. 현재 실행 중인 관리자나 조건별 supervisor를 중복 실행하지 않는다. 모든 활성 Python/YAML/설정·SHA 입력은 변경하지 않는다.

## 자동 산출 경로

각 조건의 `main/<method>/`에서 native run이 생성되고 `standard_plots/`에 `accuracy_vs_round`, `accuracy_vs_time`, `representative_round_timeline`, `maximum_queue_snapshot`의 PNG/PDF와 manifest를 저장한다. 각 조건 루트에 `comparison.csv/json`, `comparison_accuracy_vs_round/time.png/pdf`가 갱신된다. 전체 묶음에도 완료한 조건의 비교표·두 비교곡선을 저장한다. 정확도–시간은 native 초기 배포부터 완료 평가까지 실제 elapsed를 사용하며 FedAvg/평가가 포함된다. FedOptima 관측·sample buffer와 native round/Job FIFO는 구분한다.

진행 중 결과와 완료 감사는 위 실시간 상태 및 해당 `completion_audit.json`을 우선한다. 이전 α=.1 완료 결과는 [기존 보고](../../11-10/04-early-stopping/README.md)에 그대로 보존했다.
