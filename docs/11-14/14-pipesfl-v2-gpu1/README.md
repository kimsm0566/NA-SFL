# PipeSFL 자체 알고리즘 GPU1 실험

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: **2026-11-14 (Asia/Seoul)**.

**2026-11-15 결과 확인:** 실제7h상한에39/50R완료·R40도중`partial`종료했다. 최고31.72%(R30)/최종23.47/last10 24.813%,평균Q.008469Jobs·비어있지않음.185991%·Serveridle92.903483%로지속큐혼잡미달이다. [종료결과·시간·본학습네그림·검증](../../11-15/01-gpu-results/README.md)을우선하며아래‘진행중’은시작당시이력이다. 새학습/평가·재개없이조회만했다.

사용자가 GPU1 실험을 요청하고 실행 방법을 **PipeSFL 자체 알고리즘**으로 선택했다. 새 독립 사본에서 **PipeSFLV2**를 실행한다. 하나의 Server 모델을 공유하는 논문 변형이며, 준비 단계의 FCFS 프로브를 PipeSFL 결과로 바꿔 부르지 않는다. 현재 권위는 [관리 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1732)다. 검증 중과 본학습 시작·완료는 구분한다.

## 조건과 종료

[사용자 지정 PipeSFL 기준 환경](../13-pipesfl-environment/README.md)과 [동결 실행 명세 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1733)를 따른다.

| 항목 | 이번 실행 |
|---|---|
| 실제 GPU | 물리GPU1 Quadro RTX5000, UUID029a0a4c… |
| 모델/데이터 | 저자 ResNet50/cut11·CIFAR100 train50k/test10k |
| 참여 | 전원64명, 각781장 IID·16장미사용·seed1234 |
| 배치/학습량 | B32·Client당100iterations/R, **204,800visits/R** |
| 목표/상한 | **50R 또는 실제25,200초(7h)**, 먼저 도달한 쪽; 미개선/정확도 목표 종료OFF |
| 지연 | Cluster4:4:3:2:1 각16명, 추가lag연산/통신반반 |
| 링크/가상 연산 | 전원명목UL/DL230Mbps, Server20/기준Client1.5TFLOPS·1배 |
| 학습/집계 | Server모델하나, Client만라운드말FedAvg·동일서버 |
| 평가 | 초기 및 라운드말 전체 공식Test10,000장·증강없음 |
| 실제 시간/가상 시간 | 실제CUDA math+가상사건시계, physical elapsed별도 |

50라운드 고정 목표는 이 환경의 논문 benchmark에 맞추며, 실제7h는 이번 실행의 운영 상한이다. 이전 VGG5 실험의30회미개선 종료와 구분한다. 중간에 실제 상한에 도달하면 **부분 실험**으로 표시한다. 체크포인트 저장/재개는 지원하지 않는다.

## 실제 PipeSFL 스케줄링

[논문 VI-A Algorithm1](https://www.researchgate.net/publication/385434378_PipeSFL_A_Fine-Grained_Parallelization_Framework_for_Split_Federated_Learning_on_Heterogeneous_Clients)을 따라 **overall lag가 큰 완전수신 작업부터** 선택한다. 그룹 비율·앞으로 걸릴 시간을 우선순위에 직접 주입하지 않는다. 첫 배치의 lag는 FP시작→SD완전수신, 이후는 이전gradient전송시작→다음SD완전수신이다. 따라서 UL/DL·Client FP/BP는 포함하고 Server연산·Queue대기는 제외한다.

라운드 안에서 Client는 자기 gradient를 받아 BP/step을 끝내면 다음 배치를 보낸다. 전체 Client가 같은 iteration에 도달하도록 기다리는 장벽은 없다. 라운드말에는 전원이100iterations를 끝낸 뒤 Client FedAvg·배포를 한다. 동시각 이벤트는 합쳐 처리하고, 같은 lag는 도착순으로 정한다. 처리 중인 Server FP+BP는 선점하지 않는다. PipeSFLV1의 Client별 Server복제/FP-BP분리스케줄링은 이 실행에 포함하지 않는다.

[저자 공개 코드](https://github.com/ZJU-CNLAB/PipeSFL/blob/1ec2d46099df8a9f7b6d3e540ff4978cab495985/PipeSFLV2_ResNet50_Cifar100.py)의 모델 클래스는 V1/V2 AST일치를 확인했고 그대로 재사용한다. `FedAvg` 함수도 원본 AST를 직접 실행한다. Client Adam은 라운드마다 새로 만들고 Server Adam은 매서버배치 새로 만드는 공개 코드 정책을 유지한다. 논문에 optimizer 수명 범위가 명확히 서술돼 있다는 뜻은 아니다. B32/Adam.01·β(.9,.99)/eps1e-8/wd0은 준비된 논문 조건을 사용하며 공개 demo의B256/lr.0001/defaultbetas와 다르다.

공개 demo가 FF+BP wall만 우선순위로 쓰는 부분은 **논문의 통신포함 TimeManager**로 명시적으로 대체했다. 원본4GPU multiprocessing/sleep/tc를 그대로 실행하는 것이 아니라, 단일GPU에서 논문 연산과 가상 자원 의존성을 연결한 어댑터다. 원래 논문의 물리하드웨어·실측 CPUlag·절대초 재현이라고 주장하지 않는다. GPU실측 정규화·8192/sleep는 쓰지 않는다.

## 데이터·집계·시간 정의

클라이언트마다 독립적인 결정적 데이터 스트림을 유지한다. 매방문마다 새 증강을 적용하며 같은 Client 데이터가 끝나면 재셔플해 순환한다. 매라운드 동일100배치/증강을 재사용하지 않는다. 각배치의 sampleID와 증강입력SHA를 기록한다.

가상 주 시간은 학습·모델교환·실제FedAvg에 해당하는 연산량을 포함하고 평가·보고를 제외한다. Client 모델은 독립 명목230Mbps 링크로 병렬 업로드/다운로드한다고 두며 추가 그룹lag는 iteration경로에 적용한다. FedAvg 연산은 원본 단순평균의 float원소별N−1덧셈+1나눗셈으로 산정한다. Server모델은 집계하지 않는다. 초기 공통모델 초기화/배포는 timing origin 이전으로 둔다. 이 선택과 논문에 없는 duplex/RTT등 가정은 동결 명세에 기록했다.

Queue는 SD전체수신→Server서비스시작의 **우선순위 ready queue**다. 전송·처리중을 제외하고 OS/TCP/물리GPU큐와 구분한다. 평균Q·비어있지않은시간비율·평균Job대기·Serverbusy/idle을 매라운드 기록한다. 이 환경이 지속 큐 병목을 만들었다고 미리 단정하지 않는다.

## 검증과 현재 실행

모델 없는 **63개 제어 검사**를 통과했다. 기존53조건검사에 priority역전/미도착작업미대기/iteration장벽없음/첫타이머·후속타이머/Queue적분/비선점·정상drain/잘못된우선순위검출을 추가했다. 매실제라운드도 별도의 ready-list 재구성으로 모든우선순위선택과타이머를 감사한다.

[관리자 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1734)는 GPU1 no-process/0%/80%free를 확인하고 **64명×2배치×2R** 실제Smoke를 수행한다. 초기/매라운드 전체Test·ClientFedAvg2회·256Server/ClientSteps를 검사하고, full-composed graph 대 detached split의2연속업데이트를 CUDA로 대조한다. 통과하면 같은 동결 코드로 fresh50R 본실험을 자동 시작한다. 중간 오류가 나면 본실험을 시작하지 않고 로그/상태를 보존한다.

**본학습 시작 확인:** 관리1825980은Smoke2R/8,192visits/256Server·ClientSteps/ClientFedAvg2회/전체Test3회와2연속CUDA수치대조(logits·gradient·parameter/BN차이0)를 통과한 뒤 **23:30:42KST** fresh본학습을 시작했다. mainchild **1826005**, 물리GPU1 CUDA PID **48854**다. 23:32:53KST의 [시작 확인 기록 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1735)에서 첫R **919/6400ServerJobs**·GPU1만CUDA사용/기존GPU0별도진행을 확인했다. **현재첫라운드진행이며50R완료가아니다.** 실제상한은11/15 06:30KST전후, 보고시간별도다. 짧은검증에서추정한 본실험 학습시간은약649초/R로, 50R에앞서7h상한에닿을수있다. 이는예상이며확정완료시간이아니다.

[Smoke 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1736), [짧은 검증 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1737), [본학습 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1738), [실시간 배치 진행 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1739)을 구분한다. 관리자의 현재권위는root/status.json이며 관리자/본학습소스를 수정하거나중복실행하지않는다.

[소스11파일 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1740)과 [입력/관리11항목 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1741)은 동결했다. 기존 준비소스7/원래학습669/진행중Fed5h669·관리9 및 환경JSON SHA보존을 시작 전 확인했고 단계경계마다 재확인한다. GPU0 FedOptima5h는 계속 실행한다. 활성소스/관리입력은 수정하거나 중복실행하지 않는다. 새 결과는 `/mnt/data` 물리저장소에 저장하고 표준프로젝트경로로 연결했다.

## 산출과 재현

실제Smoke2R의아래네그림은생성을확인했다. 이때는Client당2배치뿐이며100배치본학습의성능결과로해석하지않는다. 수치대조·흐름검증이며PipeSFL대다른방법비교가아니다.

| 종류 | PNG | PDF |
|---|---|---|
| Smoke round–accuracy | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1742) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1743) |
| Smoke 가상시간–accuracy | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1744) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1745) |
| Smoke 대표timeline | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1746) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1747) |
| Smoke 최대ready queue | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1748) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1749) |

그래프의 `Internal FIFO: unmeasured`는 공통그림생성기의별도FIFO표시다. 이실행은실제FIFO가없으며정의된priority ready queue를SD수신→서비스구간으로정확히계측한다. 큐그림상멤버나열은수신순정렬이며priority순서로오해하지않는다. 실제우선순위선택은각라운드jobs.json의`observed_overall_lag_s`·`server_dispatch_order`와독립audit.json으로확인한다.

현재는 검증/진행 중이며 결과 경로는 [새실행묶음 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1750)이다. 각Smoke/본학습의 공식라운드별 `rounds/NNN/jobs.json`, `metrics.json`, `audit.json`, `training.json`과 전체 `rounds.json`을 저장한다. 완료/부분종료 때 표준 네종류 PNG/PDF·manifest를 생성한다. 대표라운드는 학습구간의 중앙값에 가장 가까운 실제라운드다.

| 네종류 | 종료후 산출 위치 |
|---|---|
| round–accuracy | `main/standard_plots/accuracy_vs_round.{png,pdf}` |
| 가상 학습+집계–accuracy | `main/standard_plots/accuracy_vs_time.{png,pdf}` |
| 대표round timeline | `main/standard_plots/representative_round_timeline.{png,pdf}` |
| 최대ready queue | `main/standard_plots/maximum_queue_snapshot.{png,pdf}` |

이번 새환경에서 측정한 방법은 PipeSFLV2 하나다. 따라서 앞선 VGG5/100명/Dirichletα.1의 SplitFedV2/v6/FedOptima 곡선을 같은 축에 섞지 않는다. 새환경의 다른 알고리즘은 실행하지 않았다. PiPAR도 같은조건 결과가 없어 제외한다.

아래는 **이미 시작한 관리자**의 명령 기록이며 중복실행하지 않는다. 모든 코드 실행은 기존 `hsfl-keepalive`/`/workspace/HSFL/src`에서 수행한다.

```bash
python -u results/20261114_pipesfl_v2_gpu1/launch.py
```
