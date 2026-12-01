# 실제 GPU 학습과 가상 시스템 시간 연동 명세

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-14 (Asia/Seoul).

사용자는 앞선 설명의 방식으로 명세 작성과 구현을 함께 지시했다. 별도 설계 승인 질문을 반복하지 않고 아래 명세를 기준으로 구현·검증한다. 본학습 장시간 실행은 이번 구현 요청에 포함하지 않는다.

## 목표·범위

실제 VGG5 학습은 A5000에서 수행하고, 작업의 순서는 가상 자원의 이산사건 스케줄러로 결정한다. 실제 GPU/호스트 경과시간은 가상 시계로 유입하지 않는다. 공통8192배·실측 기반 처리율 정규화·대기 sleep은 사용하지 않는다. 논문이 명시한 FLOPs/FLOPS 시간 모델을 적용하는 것이며, 저자 실행코드의 완전 재현을 주장하지 않는다.

이번 학습 어댑터는 **SplitFedV2(배치당 Client1step)와 원래 NA-SFLv6(Hybrid20% Client, SD10%, W2)** 두 방법이다. FedOptima 공개코드의 별도 비동기 buffer/집계는 이 어댑터로 대체하지 않으며 미지원이라고 명시한다. PiPAR도 이 범위에 포함하지 않는다. 기존 canonical·동결 소스/결과/보호 checkpoint/registry는 보존한다.

VGG5는 Nov13 source의 FedOptima 정렬 모델(582346params, Pool2개, FC4096→128→10, cut2 `[64,8,8]`)이다. 기본100Client×500장/B128/last116/Dirichletα.5/seed42/Adam.001·wd.0005/FP32·TF32 OFF·cuDNN OFF, 증강·초기값·Client FedAvg/reset·지속 Server Adam·v6 Dual BN/Prototype memory를 유지한다. 기본 속도는 기존 seed42 Client Uniform[1,2] TFLOPS/Server20TFLOPS이며 time_scale은1이다. 기능 검증은 실제 모델을 GPU0에서만 수행하고 GPU 회귀 suite는 실행하지 않는다.

## 검토한 방법과 채택

1. 실측 시간에 대기를 더하는 기존 방식: 실제 GPU 하한 때문에 짧은 목표를 맞추지 못하며 이번 요청에서 제외한다.
2. 기존 학습 로그의 시간만 사후 교체: 가상 도착 순서와 기존 모델 업데이트 순서가 달라 정확도·Queue의 동일 실행성을 보장하지 못해 제외한다.
3. **채택: 가상 스케줄러와 실제 GPU 연산을 실행 중 결합.** 가상 자원에서 실행 가능한 작업을 결정할 때 실제 모델 연산을 호출하고, 결과의 사용 가능 시각은 가상 완료 사건으로 제한한다. 실제 GPU가 느려도 가상 시계는 기다린 wall time만큼 진행하지 않는다. 같은 가상 조건이면 GPU 실행속도에 관계없이 이벤트 순서가 같아야 한다.

기존 `simulation.engine`의 FCFS/W1·W2 사건 엔진을 재사용한다. 새 결과 묶음 `src/results/20261114_virtual_time_learning/` 안에 Nov13 source의 독립 사본을 만들고 그 사본에 명시적 학습 hook을 추가한다. Git 저장소가 없으므로 worktree 대신 source SHA manifest로 격리한다. 사용자 진입점은 사본의 동일 `run_exp_main.py virtual-train`이며 원래 진입점의 기존 명령은 보존한다.

## 가상 연산·통신·집계

- 연산시간은 `추정 FLOPs / (TFLOPS × 10^12)`다. 기존 profile의 MAC2·Backward2×Forward·Adam14ops/param/step 관례를 명시하고 CE/정렬·제어·복사/할당 등의 제외 범위도 보존한다. 실제 batch 크기와 해당 batch에 있는 실제 클래스 수를 사용한다. v6 Fast는 full SD+Prototype, Slow는 sampled SD+Prototype의 Server 연산량을 사용한다.
- Client UL Uniform[75,80]Mbps, DL Uniform[360,380]Mbps를 방향별 독립 추출한다. seed42로 Client별 한 번 추출하고 두 방법/모든 round에 고정하는 것은 이번 구현 선택이며 논문의 명시적 재추출 주기라고 주장하지 않는다. 추가 RTT0, round ±10%·Fast/Slow 속도 등급은 사용하지 않는다. Slow ID0,5,…의 학습 방식 구분은 유지한다.
- 통신은 **실제 payload tensor의 dtype/shape에 따른 bytes**를 사용하고 `bytes×8/(Mbps×10^6)`로 계산한다. TCP 프레이밍·재전송·Mininet·물리 GPU 경쟁은 가상 시간에 넣지 않는다. UL/DL은 각 Client·방향별 독립 직렬화 자원이다.
- 학습/집계는 동일 서버다. 별도 inter-server 전송은 없다. Client 모델 upload/download는 유지한다. 배포/집계 통신은 방향별 독립 링크의 가장 늦은 완료를 사용한다. Server는 학습 종료·전송 완료 후 실제 표본가중 FedAvg를 수행한다. floating state 원소당 N개 weight multiplication과 N−1개 addition을 추정 연산량으로 사용하고 integer counter의 max·제어/optimizer reset 비용은 가상 연산에서 제외한다. 계산시간은 Server20TFLOPS로 환산한다. 이 FedAvg 근사는 논문 집계비용0과 다른 우리의 명시적 선택이다.

## 사건 순서와 학습 상태

- 자원: Client별 독립 로컬 연산1개, UL1개, DL1개와 공유 FCFS Server1개. 가상 동시성은 실제 GPU thread 병렬성과 구분한다.
- 같은 시각의 완료·수신을 모두 반영한 뒤 Server dispatch한다. FCFS 동률은 Client ID→batch index다. Server는 `[start,end)` 구간이 겹치지 않는다.
- W1은 F→UL→Server→DL→B→Adam 후 다음 batch다. v6는 같은 Client version에서 연속 최대2F, 두 F 완료 뒤 도착한 gradient 순으로 B, group size로 gradient를 나누어 누적한 뒤1Adam이다. 마지막 singleton도 지원한다.
- 실제 F는 해당 가상 F 시작 시 실행하고 packet을 만들되 Server는 완전 수신 사건 이전에 사용할 수 없다. 실제 Server 연산은 dispatch 시 실행하고 reply는 가상 Server 완료+DL 완료 이후에만 Client B에서 사용한다. Client 실제 B/Adam은 가상 자원 시작 순서를 따른다. 각 Client/Server model version·batch/sample identity·payload byte count를 기록하고 검증한다.
- 두 방법 모두 기존 `PipelineClient`를 사용하되 SplitFedV2는 singleton group으로 B와Adam을 각각의 시작 hook에서 실행한다. 실제 연산의 eager 상태 변경은 해당 자원의 독점 구간에서 수행하고, 결과의 외부 공개는 가상 완료 이후로 제한한다. Round 시작 시 Server/Client 실제 누적 version을 offset으로 저장하여 엔진의 round-local 카운터와 대조한다. FedAvg/broadcast generation은 별도 round 필드이며 Client version을0으로 재설정하지 않는다.
- Loader/증강 시간은 가상 시간에서 제외하고 실제 wall로 별도 기록한다. 기존 전용 seed/shuffle/증강 정책을 재사용한다. round에 쓸 label/sample IDs와 각 배치의 실제 클래스 수를 먼저 준비하되 모든 이미지 증강 tensor를 GPU에 사전 적재하지 않는다.

## 큐·시간·그림 정의

도착은 전체 UL payload 수신 완료다. `S_i=max(A_i,E_(i−1))`, `W_i=S_i−A_i`, `E_i=S_i+service_i`다. 수신→서비스 대기만 Queue이며 처리 중·전송 중은 제외한다. 같은 시각 사건을 합쳐 양의 지속시간 peak만 취한다. `ΣW=∫Q(t)dt`, 평균Queue=`∫Q/T`, 비어 있지 않은 비율=`duration(Q>0)/T`를 실제 가상 사건으로 검증한다.

여기서 T와 대표 round 소요시간은 **배포 완료 직후부터 마지막 Client optimizer 완료까지의 drained 가상 학습구간**이다. 초기 모델 download는 실행 처음1회만 별도로 계상하고 주 누적 학습+FedAvg 시간에서는 제외한다. 이후 각 round는 학습→모든 Client 모델 upload 완료 barrier→FedAvg→모든 Client download 완료 barrier이며 그 전송/집계 전부를 주 누적 시간에 포함한다. Queue 통계 분모에는 이 round 밖 모델교환·집계를 넣지 않는다.

두 시계를 명확히 기록한다. 주 정확도 시간축은 **누적 가상 학습+FedAvg(모델 전송 포함)**이며 평가/보고/checkpoint는 제외한다. raw actual elapsed와 실제 학습·집계·평가 wall은 별도 필드다. 결과는 `GPU learning + simulated system timing`으로 표시하며 가상 Queue를 물리 GPU 실측 Queue라고 부르지 않는다. 실제로 학습한 두 방법만 같은 조건에서 합본 정확도 그림을 생성하고 FedOptima/PiPAR 제외 이유를 표시한다.

각 실행에 표준4종 PNG/PDF·manifest를 만든다. 대표 round는 가상 학습구간 중앙값에 가까운 실제 완료 round이며 동률은 작은 round다. 최대Queue도 가상 수신/서비스 실제 사건에서 고른다. 완료된 구간만 보고하고 실패 tail은 분리한다. 학습 로그는 append하고 summary만 갱신해 누적 전체 재작성 비용을 피한다.

## 실행·보존·검증 계약

CLI는 fresh output만 허용한다. actual CUDA 필수/물리 GPU0 UUID·idle/no-process·80%free·동시 실행 lock을 확인한다. CPU fallback과 GPU1 자동 사용은 없다. 기본 patience30·target accuracy OFF·실제 wall 최대25200초이며 가상 시간과 wall budget을 혼동하지 않는다. round 경계에서 종료하고 미완료 round는 정확도/최대큐에서 제외한다. 기존 완료 결과를 덮거나 자동으로 본학습을 시작하지 않는다.

현재 구현은 checkpoint를 남기지 않는다. 보호 모델을 삭제하지 않으면서 전역 registry 보관 정책을 충족하는 최종 저장을 아직 연결하지 않았으므로 `--save-final`은 CUDA 시작 전에 명시적으로 거절한다. 로그/정확도/Queue 학습 검증은 가능하지만 checkpoint 저장·재개는 미지원이다. 기존 모델 보존을 우선하고 이 제한을 숨기지 않는다.

검증은 (1) 손계산 FCFS/동률/zero·odd W2와 wall과 독립된 callback 순서, (2) HASFL 링크·partial batch/Prototype work/payload 계산, (3) 실제 CUDA F/B/Adam·version·gradient release·FedAvg, (4) 실제 CIFAR 동일 초기값/분할 두 방법의2round·표준 네 그림, (5) 보호 입력 SHA 전후 불변이다. GPU suite 대신 요청된 기능의 짧은 학습 검증을 수행한다.

## 구현 계획

`writing-plans` 기준으로 작성하며 `executing-plans` 방식으로 이 세션에서 순서대로 진행한다. 테스트는 명세의 독립 기대값을 먼저 작성하고 RED→GREEN을 기록한다.

- [x] Task1: source 사본/manifest를 준비하고 `simulation.engine.simulate_round(..., executor=None)` hook의 FCFS/완료순서/zero/odd·예외 전파 테스트 후 구현한다. 기존 timing-only API는 보존한다.
- [x] Task2: `utils/na_sfl_virtual_contract.py`에 고정 링크 추출·연산/bytes/집계 모델과 명시적 시계 schema를 테스트 후 구현한다.
- [x] Task3: `utils/na_sfl_virtual_train.py`에 실제 CUDA Client/Server 어댑터·round 학습·평가/FedAvg·raw wall 분리와 source 보존·실행 guard·설정/CLI를 구현한다. 실제 sample/label·packet/gradient identity와 model version을 확인한다.
- [x] Task4: `utils/na_sfl_virtual_artifacts.py`에 append 기록/가상 표준4그림·두 방법 합본/manifest를 연결하고 synthetic clock fixture로 그림 시계 라벨·큐 적분을 검증한다.
- [x] Task5: 제어 테스트·실제 GPU0 두 방법2R 기능 검증·그림/원시 검증·독립 코드 검토 후 명세에 완료 범위·명령·남은 한계를 기록한다.

### 집중 검토할 실패 조건

GPU wall 지연이 virtual event에 섞이는 경우, 가상 완료 전 packet/gradient를 소비하는 경우, W2 그룹 중 weight version 변경, Hybrid byte/work와 실제 packet 불일치, Client gradient/Server version의 round 경계 누수, 실패한 부분 round를 완료 그림에 포함하는 경우, 기존 모델과 다른 VGG profile 사용을 우선 검토한다.

## 구현·검증 완료 기록

별도 사본에서 기존3파일(`run_exp_main.py`, `simulation/engine.py`, `utils/na_sfl_standard_plots.py`)만 확장하고 실제 학습/시간 계약/산출 모듈3개·제어 테스트4개를 추가했다. 원래 소스는 변경하지 않았다. [새 진입점 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1556), [실제 GPU 연동 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1557), [가상 비용·네트워크 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1558), [산출 어댑터 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1559), [가상 사건 엔진 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1560)을 따른다.

새 제어23개와 기존 관련44개를 합쳐 **67개 통과**했다. RED/GREEN 로그는 결과 묶음에 보존했다. 남은14개 경고는 기존 matplotlib/pyparsing의 deprecation 경고다. 독립 검토에서 지적된 부분/실패 Queue 범위 표시·상위 완료상태 전파와 안전하지 않은 checkpoint 저장은 RED→GREEN으로 수정하고 재검토에서 잔여 blocker 없음을 확인했다. 성공/실패·부분 종료의 그림 라벨과 manifest는 구분되며 실패 tail을 전체 최대Queue라고 보고하지 않는다.

작은 실제 CIFAR `2×129/B128/2R`에서 W1/W2·partial batch를 먼저 확인했다. 이어 **GPU0에서100×500/B128·두 방법 각각2R**를 완료했다. 원래Test10000장 평가이며 모든 샘플을 사용하는 실제 기능 검증이다. 총20만 sample visits·Server1600updates, v6 Client400updates·SplitFedV2 Client800updates다. 다음 수치는 2round 평균이며 장기 수렴/우수성을 입증하는 결과가 아니다.

| 항목 | NA-SFLv6 | SplitFedV2 |
| --- | ---: | ---: |
| 가상 학습시간/R | 0.968905초 | 1.069547초 |
| 가상 모델 전송+FedAvg/R | 0.010197초 | 0.010197초 |
| 실제 학습 실행시간/R(준비 포함) | 21.231337초 | 19.611812초 |
| 전체 실제 elapsed(초기화/평가/그림 포함) | 52.543385초 | 49.229718초 |
| 가상 평균 대기작업 수 | 0.015293개 | 0.020234개 |
| 가상 Queue 비어있지 않은 시간 비율 | 0.933156% | 1.081153% |
| 가상 최대 대기작업 수 | 5개 | 6개 |
| 마지막 R2 Test 정확도 | 30.81% | 24.77% |
| 해당 실행 peak CUDA allocated | 13.6654GiB | 6.8985GiB |

이번 Server20TFLOPS/HASFL 링크 조건은 **지속적인 대기 Queue 환경이 아니다**. 최대Queue와 평균/비어있지않은 비율을 구분한다. 서버 작업을 꾸준히 쌓는 별도 부하 조건 탐색은 하지 않았다. A5000에서1초 안에50k 학습이 실제 완료됐다는 의미도 아니다.

2round1600Jobs의 full receipt→FCFS start 식, 비중첩 Server 처리, gradient 수신 후 B, 실제 누적 version, sample coverage/disjoint, 입력 증강 SHA·초기모델·분할·링크의 두 방법 일치, 실제 typed payload bytes와 실제 Server SD/Prototype cardinality, Queue 적분을 확인했다. canonical114파일·Nov13 base851파일·상위862파일·보호 모델/registry19항목 SHA를 확인했고 기존 모델/결과 변경은 없다. GPU1·GPU 회귀 suite·본학습은 실행하지 않았다. 원래 작은 검증은 검토 전 소스 delta를 별도로 보존하고 완료 이력을 덮지 않았다.

현재 checkpoint 저장·재개와 FedOptima/PiPAR 어댑터, 장기 수렴/메모리 안정성은 미지원 또는 미검증이다. 기본 실제 wall budget은 초기 데이터/모델 준비 후 정책 시작부터 초기 평가·각round 준비/학습/집계/평가에 적용되며 종료 후 보고/그림 시간은 별도다. 저장장치 여유도 약30MiB로 적어 장기 실행 전 저장공간 확보가 필요하다. 이번에는 임의 파일 삭제나 장기 실행을 하지 않았다.

## 검증 산출과 네 종류 그래프

결과 루트: [20261114_virtual_time_learning — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1561). [완료 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1562), [독립 감사 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1563), [감사 script — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1564), [최종67제어 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1565).

| 종류 | 공통 또는 NA-SFLv6 | SplitFedV2 |
| --- | --- | --- |
| 라운드–정확도 합본 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1566) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1567) | 왼쪽 합본 |
| 가상 학습+FedAvg 시간–정확도 합본 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1568) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1569) | 왼쪽 합본 |
| 대표 round 타임라인 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1570) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1571) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1572) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1573) |
| 최대 대기Queue 스냅샷 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1574) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1575) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1576) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1577) |

각 실행의 `standard_plots/four_plot_manifest.json`에 `time_basis=simulated_system`, 실제 snapshot 멤버·지속구간·파일SHA를 기록한다. 검증20개PNG/PDF를 확인했다. FedOptima/PiPAR는 동일 학습 어댑터가 없어 합본에서 제외했다.

## 명령

현재 완료된 검증을 다시 실행하려면 반드시 새 결과 경로를 사용한다. 아래는 **기능 검증2R**이며 장기 본학습 명령이 아니다.

```bash
docker exec -w /workspace/HSFL/src hsfl-keepalive env \
  PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/dev/shm/hsfl_virtual_mpl \
  CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5 \
  python -u results/20261114_virtual_time_learning/source/run_exp_main.py virtual-train \
  --method both --clients 100 --samples-per-client 500 --rounds 2 --max-real-wall-s 300 \
  --result-path results/20261114_virtual_time_learning/validation_repeat
```

재감사는 기존 컨테이너에서 `python results/20261114_virtual_time_learning/audit.py`다. 모델 연산 없이 원시 기록·소스·기존 모델·그림 hash를 확인한다. `virtual-train --help`는 GPU를 초기화하지 않는다. `--save-final`은 보관 정책이 연결될 때까지 CUDA 전에 거절한다.
