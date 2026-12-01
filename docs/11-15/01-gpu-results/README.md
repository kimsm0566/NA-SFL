# GPU0 FedOptima5h·GPU1 PipeSFLV2 종료 결과

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: **2026-11-15 (Asia/Seoul)**.

GPU0 **FedOptima(5h)**는 실제5h 상한, GPU1 **PipeSFLV2**는 실제7h 상한으로 종료됐다. 전자는 이전 네트워크 이질성 환경의 VGG5/CIFAR10, 후자는 새 PipeSFL 기준 환경의 ResNet50/CIFAR100이므로 두 방법 사이 정확도·시간 우열 비교를 하지 않는다. 추가학습·GPU평가·재개 없이 완료 로그만 분석했다.

[분석 요약](../../../src/results/20261115_gpu_results/summary.json) · [검증](../../../src/results/20261115_gpu_results/verification.json) · [입력 SHA](../../../src/results/20261115_gpu_results/inputs_sha256.json).

## GPU0 — FedOptima(5h)

VGG5/cut2·CIFAR10·100명×500장/B128·Dirichletα=.1/seed42·기존80/20 이질링크·Server20/Client1~2TFLOPS·가상시간1배다. 동일조건에서 patience만 끈 fresh실행이며 원래149관측의 초기모델/데이터/링크 및 정확도·loss·가상사건 prefix일치를 다시 확인했다. 50,000 완료 local visits가 한 **비동기 관측**이고 라운드 장벽이 아니다.

| 지표 | FedOptima(origin) | FedOptima(5h) |
|---|---:|---:|
| 공식 관측 횟수 | 149 | **838** |
| 최고Test | 58.99% /119회 | **66.95% /720회** |
| 최종Test | 57.31% | **65.08%** |
| 마지막10관측 평균 | 56.737% | **64.150%** |
| 마지막100관측 평균 | — | **63.9631%** |
| 가상 학습+모델교환+집계 시간 | 41.0262초 | **231.3658초** |

최고정확도는 **+7.96%p**다. 원래30회미개선 종료 뒤에도 추가 개선이 있었지만, 최근100관측은 약64%대이고 곡선 변동이 남아 있어 안정수렴이나70%달성을 주장하지 않는다. 가상400초에는 도달하지 못했다. 마지막 공식평가는 가상231.3545초이며 이후 미완성 비동기window는 정확도곡선에서 제외하고 Queue전체계측에는 포함한다.

실제budget은18,000.0216초에 종료를 확인했고, child의 최종보고/그림 포함 원시elapsed는19,190.0484초(약5h19m50s)다. 관리완료는 **11/15 03:35:35KST**다. 보고시간을 학습시간으로 해석하지 않는다. checkpoint저장/재개는 지원하지 않는다.

평균 counter-scheduler buffer는 **0.123701 SD samples**, 비어있지않은시간비율 **0.092608%**, 최대 **512SD samples**다. Job FIFO로 환산하지 않는다. 이 실행도 지속적인 서버대기큐 혼잡이 아니다. 총완료local visits는41,903,280이며 실제종료와관측경계가일치하지않아꼬리작업이남는다.

| 필수 네종류 | 확인된 PNG |
|---|---|
| round/관측–accuracy 합본 | [동일환경 합본 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1751) |
| 가상시간–accuracy 합본 | [전체시간 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1752) · [0~400초 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1753) |
| 대표 비동기window timeline | [437회 관측window — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1754) |
| 최대 실제scheduler buffer | [512SD samples — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1755) |

동일환경 SplitFedV2·NA-SFLv6·FedOptima(origin)·FedOptima(5h)만 합본에 포함한다. PiPAR는 같은환경의가상학습어댑터/결과가없어제외한다. 각각 같은위치의PDF도보존돼있으며 새그림으로 덮어쓰지 않았다.

## GPU1 — PipeSFLV2

저자 ResNet50/cut11·CIFAR100·64명/IIDseed1234·B32·Client당100iterations/R·Cluster4(4:3:2:1각16명)·명목230Mbps·가상Server20/기준Client1.5TFLOPS다. 논문의통신포함observed-lag우선순위·round내비동기/round간ClientFedAvg를 사용한다. 공개코드의Client Adam매R/Server Adam매Job초기화 정책을 유지했다. 논문 하드웨어나실측절대시간의완전재현은아니다.

| 지표 | 결과 |
|---|---:|
| 정식완료 | **39/50R**, R40도중실제7h상한 |
| 최고Test | **31.72% /R30** |
| 최종Test | **23.47% /R39** |
| 마지막10R평균 | **24.813%** |
| 완료39R가상 학습+모델교환+집계 | **9,234.8905초** |
| 평균가상 학습+집계/R | **236.7921초** |
| 평균실제 학습+FedAvg/R | **630.7470초**, 평가/보고별도 |
| 평균대기Q | **0.008469 Jobs** |
| Q비어있지않은비율 | **0.185991%** |
| 평균Job대기 | **0.313260ms** |
| Server서비스idle | **92.903483%** |
| 양의지속시간 최대Q | **15Jobs** |

실제budget25,200초에 도달해 `partial`로 종료했다. 최종보고포함elapsed는25,235.35초이며관리완료는 **11/15 06:31:18KST**다. 정확도와시간은완료39R만집계하고, R40부분사건은별도 `partial_round_jobs.json`에보존했다. 낡은 `progress.json`의 `running`표시보다 root/status.json·main/status.json의종료상태가우선한다.

**이 조건에서도 지속 큐 병목은 만들어지지 않았다.** Server의가상서비스idle이약92.9%이며, 최대15Jobs는짧은초기동시도착에서발생한다. 물리GPU사용률과가상Serveridle은다른지표다. 정확도변동도커서수렴완료로표현하지않는다. 원인은학습률/optimizerstate수명/모델등의별도대조없이는특정할수없다.

| 필수 네종류 | 확인된 PNG |
|---|---|
| round–accuracy | [39R곡선 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1756) |
| 가상시간–accuracy | [가상 학습+집계 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1757) |
| 대표round timeline | [R1 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1758) |
| 최대ready queue | [R1/15Jobs — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1759) |

각각같은위치PDF도보존한다. 모든R의가상학습길이가동일하므로중앙값대표는동률규칙상R1이다. 평균Q/비어있지않은시간/idle은완료라운드의학습구간을분모로하며모델교환/집계와불완전R40은제외한다. 그래프의수신순나열은실제priority순서가아니며우선순위선택은원시 `server_dispatch_order`와observedlag로확인한다.

## 검증과 재현

원래학습669/관리13/복구5/복구전816·이전source664/canonical114/모델·registry19/원시·그림92·Fed5hsource669 및Pipe새source11/동결입력11을보존확인했다. 두실행의표준16PNG/PDF와Fed합본6그림SHA를검증했다. Pipe완료39R의 **249,600Jobs/7,987,200visits**에대해ready-list로모든priority선택·타이머·자원순서와Queue적분을다시검사했다. 새학습/평가·회귀suite·실험재개는없다. 현재두GPU는computeprocess없음/사용률0%를확인했다.

분석만재현하는명령은기존 `hsfl-keepalive`의 `/workspace/HSFL/src`에서실행한다.

```bash
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python results/20261115_gpu_results/analyze.py
```
