# 두 실험환경 명명과 PipeSFL 기준 환경 구축

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: **2026-11-14 (Asia/Seoul)**.

후속 사용자 지시로 **PipeSFL 자체 알고리즘의 GPU1 실험**을 별도 사본에 연결했다. [후속 실행 문서](../14-pipesfl-v2-gpu1/README.md)를 우선한다. 아래 ‘알고리즘 미구현’은 이 환경 준비 묶음의 범위이며 준비 소스/기존 결과는 변경하지 않았다.

사용자는 오늘 구축한 기존 조건을 **네트워크 이질성 실험환경**으로 명명하고, 모델·Client 수·지연 그룹도 PipeSFL 논문에 맞춘 **별도 환경**을 요청했다. 이후 절대 시간은 원문 실측 CPU 지연을 추정하지 않고 **Server20·기준Client1.5TFLOPS의 가상 FLOPs/FLOPS**를 사용하도록 명시적으로 선택했다. 이를 **PipeSFL 기준 실험환경**으로 등록했다. 정확한 논문 하드웨어·절대시간 재현은 아니다.

## 환경 선택

환경은 [이름 목록](../../../src/configs/experiment_environments.json)에서 명시적으로 구분한다. 기존 JSON·과거 결과·활성 학습 입력은 이름을 바꾸기 위해 재작성하지 않았다.

| 조건 | 네트워크 이질성 실험환경 | PipeSFL 기준 실험환경 |
|---|---|---|
| ID | `network_heterogeneity` | `pipesfl_reference` |
| 모델/데이터 | 정렬VGG5/cut2·CIFAR10 | **저자 공개 ResNet50·CIFAR100** |
| Client | 100명×500장 | **4/8/16/64명**, 기본64명 |
| 배치/학습량 | B128/마지막116·Client당500장/R | **B32·Client당100 iterations/R**,3200visits/Client/R |
| 분포/seed | Dirichletα=.1·seed42 | 공개 코드의 IID 정책·seed1234. 논문 seed로 주장하지 않음 |
| 링크 | 일반80명UL75~80/DL360~380,저속20명UL15~20/DL80~100Mbps | 전원 기본 **230Mbps**, 가상 어댑터는 UL/DL에 같은 값을 사용 |
| 지연 이질성 | 링크·Client1~2TFLOPS | **4그룹 각25%**, 기본Cluster4 **4:3:2:1** |
| 가상 연산 | Server20/ClientUniform[1,2]TFLOPS | 사용자 선택 **Server20/기준Client1.5TFLOPS** |
| 주 시간 | 학습+모델교환+집계,평가/보고제외 | 같은 원칙. 이번 짧은 기능 프로브에는 모델교환/집계·공식평가가 없음 |
| 종료/보고 | 기본30회미개선/실제7h,현재Fed5h는별도예외 | 논문 benchmark는 **50R 평균**. 이번에50R 본학습을 시작한 것은 아님 |

기존 [공통 JSON](../../../src/configs/experiment_environment.json)의 SHA는 `327da70d50dbd51aa1cecc8881ec752330f1a2ab995eeb604e646b97a144d30a` 그대로다. 새 [PipeSFL 설정](../../../src/configs/pipesfl_environment.json)은 독립 [준비 묶음 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1712)의 `inputs/environment.json`에 동결했다. 구분 없이 두 환경의 정확도/시간을 같은 비교에 섞지 않는다.

## 원문에서 적용한 조건

[PipeSFL 논문](https://www.researchgate.net/publication/385434378_PipeSFL_A_Fine-Grained_Parallelization_Framework_for_Split_Federated_Learning_on_Heterogeneous_Clients)의 §VII-A·TableIII/IV·Fig6을 기준으로 했다. 기본230Mbps는 원문상 Client–Server 대역폭이며 UL/DL이 별도 명시되지는 않는다. 독립 full-duplex 링크·UL/DL230·추가RTT/jitter/loss0은 가상 어댑터의 선택이며 논문 명시값으로 주장하지 않는다.

| Cluster | 네 그룹의 overall lag 비율 |
|---|---|
| 1 | 2.5:2.5:2.5:2.5 |
| 2 | 3:3:2:2 |
| 3 | 4:2:2:2 |
| **4 — 기본** | **4:3:2:1** |
| 5 | 6:2:1:1 |
| 6 | 7:1:1:1 |
| 7 | 1:1:1:1 |

각 그룹은 Client의25%다. ID순 네 구간으로 그룹을 배정하는 것은 재현 가능한 구현 선택이다. 4가지 Client 수×7Cluster의 **28개 resolved조건**을 [prepared manifest — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1713)에 생성했다. 기본은 [64명·Cluster4 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1714)다.

**명목 링크가 같아도 통신 지연까지 같지는 않다.** 원문 Fig6은 추가 overall lag를 연산과 통신에 절반씩 배분한다. 이번 기본도 그 조건을 따른다. overall lag는 **직전 gradient의DL+Client BP/optimizer+다음FP+다음SD UL**이며 Server 연산·Queue 대기는 제외한다. 비율r이면 공통 기준 lag의 `(r−1)`배를 추가하고 절반씩 연산/통신에 배분한다. 각 범주의 FP/BP·UL/DL 배분은 기준 소요시간 비례로 정한 어댑터 선택이다. 첫 SD에는 존재하지 않는 직전DL/BP를 붙이지 않는다.

원문의 매20초40~280Mbps 변화·.8~2.5GHz 변화는 **별도 변동 실험**이며 이번 baseline에 자동 적용하지 않았다. GHz를 TFLOPS로 환산하지 않는다.

## 모델·데이터·연산 시계

저자 [공개 코드 commit1ec2d460](https://github.com/ZJU-CNLAB/PipeSFL/tree/1ec2d46099df8a9f7b6d3e540ff4978cab495985)의3개 모델 클래스만 AST로 추출해 사용한다. 공개 예제의 top-level GPU0~3설정·multiprocessing·CPU fallback·main은 실행하지 않는다. 원본4파일은 Git blob SHA와 SHA256을 검증해 [upstream manifest — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1715)에 보존했다.

ResNet50은 cut11, SD형상 **B×256×16×16**, 출력100클래스, 총 **23,712,932 parameters**다. 공개 예제는3명/B256/lr.0001이므로 이를 논문 설정으로 오인하지 않았다. 이번 설정은 논문의 **B32·100iterations·Adam lr.01/β(.9,.99)/eps1e-8/wd0**를 우선한다. 논문에서 optimizer state 유지 범위는 확인하지 못했고, 기능 프로브의 optimizer 지속 정책은 논문 완전 재현이라고 주장하지 않는다.

기존 로컬 CIFAR100 train50,000/test10,000을 읽으며 다운로드·데이터 파일 수정이 없다. 공개 코드의 equal-floor IID 정책을 따라64명일 때781장씩·16장미사용이다. 100iterations×B32에 맞춰 각 Client의 데이터가 부족하면 재셔플하며 순환한다. 샘플ID와 증강입력SHA를 남기며, Client별 증강 seed를 분리한다. 원문에 없는 Dirichletα=.1을 새 조건에 이식하지 않았다.

FLOPs는 meta 구조에서 산정하며 MAC2/BP≈2FP/Adam≈14operations/parameter의 기존 가상 관례를 사용한다. CE·메모리 접근·control 비용은 이 근사식에서 제외한다. 원문 CPU기준지연(1000반복평균)의 절대값은 확인하지 못했으므로 채우지 않았다. **실제GPU wall을 시계에 넣지 않고**, 8192배·sleep·A5000 정규화도 하지 않는다. 논문의8×RTX3090(각명목36TFLOPS)을288TFLOPS로 합산해 단일큐에 넣지도 않는다.

계산 예로 기본 B32의 UL payload는 SD+int64 labels **8,388,864bytes**, DL gradient는 **8,388,608bytes**다. 전송은 bits/rate로 계산한다. 기준Client 전체 lag는 약 **.591055초**, Server 서비스는 약 **.002625초/job**이며 이는 선택한 **가정 모델의 예측값**이다. 논문 측정값·물리GPU 처리시간이 아니다. 따라서 이 환경을 구성했다는 사실만으로 지속적인 서버 큐 혼잡을 보장하지 않는다.

## 실행 범위와 검증

[진입점 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1716)은 `prepare`와 `validate-cuda`만 지원한다. 환경 설정·입력·짧은 실제CUDA 동작을 검증하는 도구이며 **PipeSFL 알고리즘 구현이나50R 본학습 실행기는 아니다**. 다른 모델 VGG16/MobileNet/BERT는 원문 목록으로만 기록했고 이번 실행 모델로 대체하지 않는다. SplitFedV2/v6/FedOptima 본학습을 새 환경에서 수행할 때에는 해당 알고리즘의 ResNet50·CIFAR100·정식Test·모델전송/FedAvg 연결과 공통 네그림을 검증한 별도 사본이 필요하다. 임의 알고리즘을 끼워 넣어 비교하지 않는다.

[모델 없는 제어 검사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1717)는 **53PASS**다. 28조건/그룹수·동일링크·정확한 overall lag비율/절반배분·첫도착·FCFS자원의존성/동시이벤트·큐적분·IID분할·원래 환경SHA를 확인했다. GPU 수치·64명 검증 상태는 [cuda_verification.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1718)을 따른다.

CUDA 기능 검증은 현재 빈 **물리GPU1 Quadro RTX5000**에서 수행하며 GPU0의 FedOptima5h 입력/실행은 유지한다. 실제 parameter·입력·gradient는 모두 CUDA다. full-composed graph와 detached split gradient를 대조하고,64명×2배치의 CUDA Client/Server optimizer와 가상 resource clock을 연결한다. 이때의 내부 큐는 완전수신→서비스 대기만 세며 처리·전송 중은 제외한다. 실제 OS/TCP큐나 물리GPU utilization으로 해석하지 않는다. 공식Test정확도는 측정하지 않으며 이 기능 프로브의 큐를100iterations/50R의 성능 결과로 일반화하지 않는다.

**CUDA 검증 완료:**64명×2배치·4,096 local visits·Client/Server각128Steps를 수행했다. logits·gradient·Adam갱신 후 parameter/BN 최대 절대차이는 모두0이며, peak allocated는6,678,606,336bytes다. 미완료 Client graph/gradient가 남지 않았고 모든 최종 state가 유한함을 검사했다. 기존GPU0 본학습은 계속 진행 중이다.

최종 [검증 기록 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1719)과 [환경 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1720)는 `environment_prepared_and_cuda_verified`다. 기존 source669/원관리13/복구5/복구 전816·이전source664/canonical114/기존 모델registry19·원시/그림92파일과 진행 중 Fed5h의 source669/관리9를 보존 검증했다. 실제GPU0의 기존 학습은 중단하지 않았다.

짧은2배치 프로브의 가상 Server idle은 **92.961%**, 평균Q **.263973Jobs**, 큐가 비어 있지 않은 비율은 **3.300%**, 양의 지속시간 최대는15Jobs다. 이는 초기 기능 프로브에서 나온 값이며 정상상태나100iterations×50R 성능을 입증하지 않는다. **선택한 Server20/Client1.5TFLOPS 조건에서 지속적인 큐 병목이 만들어졌다고 보고하지 않는다.** 부하 조건을 더 조정하려면 별도 명시 조건으로 검증한다.

## 기능 검증의 네 그림

아래는 **짧은 기능 검증**의 기록이다. 공식 정확도 평가는 없으므로 정확도 두 그림에는 **미측정 표시만** 있으며 가짜 곡선을 만들지 않았다. 타임라인/큐는 가상 시계에 연결한 실제CUDA128Jobs다. 알고리즘 우열 비교가 아니며 VGG5 과거 결과와 합치지 않는다. 내부 색상 Fast는lag1,Slow는lag2/3/4를 가리키고 기본 링크는 전원230Mbps다.

| 종류 | PNG | PDF |
|---|---|---|
| 관측–정확도 — 미측정 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1721) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1722) |
| 가상시간–정확도 — 미측정 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1723) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1724) |
| 대표 프로브 타임라인 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1725) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1726) |
| 최대 대기 큐 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1727) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1728) |

`client_gradient_wait_s`는 SD완전수신→gradient수신이므로 UL을 제외한다. 별도 `client_wait_metrics.json`의 FP완료→BP시작 지표에는 UL·Queue·Server·DL 전체가 포함된다. 모델 교환/집계가 없는 프로브의 시간과 본학습 학습+집계 시간은 구분한다.

재현 명령은 기존 `hsfl-keepalive`의 `/workspace/HSFL/src`에서 실행한다. 이미 만들어진 출력이 있으면 덮어쓰지 않고 거절한다. 아래 CUDA검증 명령은 **새 결과 출력 사본에서만** 사용하며 현재 출력에 재실행하지 않는다.

```bash
docker exec -w /workspace/HSFL/src hsfl-keepalive env \
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
  python -m pytest -q -p no:cacheprovider \
  results/20261114_pipesfl_environment/source/test_environment.py

docker exec -w /workspace/HSFL/src hsfl-keepalive env \
  CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python results/20261114_pipesfl_environment/source/run_exp_main.py \
  validate-cuda --device 1 --clients 64 --probe-iterations 2
```

[원문·공개 코드·사용자 대체가정 구분 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1729), [source SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1730), [동결입력 SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1731)를 함께 보존한다. 원시파일을 바꾸기 위해 기존 폴더를 rename하지 않았고 새 결과는 `/mnt/data`에 저장한다.
