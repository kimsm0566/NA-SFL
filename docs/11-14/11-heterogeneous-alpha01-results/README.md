# 이질 네트워크·Dirichlet α=.1 세 방법 완료 결과

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


후속 사용자 지정으로 이 문서의 기존 FedOptima는 **FedOptima(origin)**으로 부른다. 원래 그림과 원시는 보존하며, 새 별칭 합본과 실제5시간 수렴성 실험은 [후속 문서](../12-fedoptima-five-hours/README.md)를 따른다.

작성일: 2026-11-14 (Asia/Seoul). **세 방법 모두 완료**, 최종 비교·보존 감사는 2026-11-14 **20:24:47 KST**에 종료됐다. [권위 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1672)는 `completed`다. 원래 관리자의 GPU guard 실패는 [기존 status — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1673)에 그대로 남겼고, 완료 SplitFedV2를 재사용한 복구 실행이 나머지 두 방법과 합본을 완료했다.

## 완료 결과

| 방법 | 완료 round/관측 | 최고 공식 Test | 최종 Test | 마지막10평균 | 누적 가상 학습+집계 | 평균 가상 시간/회 | 실제 전체 경과 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SplitFedV2 | 137R | 68.08%(R107) | 64.82% | 65.063% | 700.108초 | 5.110275초 | 3025.074초(50분25초) |
| NA-SFLv6 | 214R | **69.79%(R184)** | **67.75%** | **67.669%** | 218.024초 | **1.018802초** | 4905.451초(1시간21분45초) |
| FedOptima | 149관측 | 58.99%(관측119) | 57.31% | 56.737% | 41.026초 | 0.275343초/관측 | 3297.121초(54분57초) |

모두 최고 공식 Test 이후30회 연속 strict 미개선으로 정상 종료했다. 동률은 미개선이고 개선 시 counter를 초기화한다. 실제7h 제한 도달이나 목표 정확도 종료가 아니다. 세 방법 모두70%·75%에 도달하지 않았다. FedOptima의 한 관측은 **50,000 완료 local sample visits**이며 Client를 모으는 동기 round가 아니다. 실제 완료 visits의 threshold 초과는 원시 기록대로 보존한다.

이번 단일 seed에서 v6는 SplitFedV2보다 최고 정확도 **+1.71%p**, 최종 정확도 **+2.93%p**, 마지막10평균 **+2.606%p**다. 평균 가상 학습+FedAvg round는 **5.01597배 짧다**. 서로 다른 조기 종료 round 수이므로 누적 실행시간 비율을 같은 학습량의 속도비로 쓰지 않는다.

주 시간축은 **가상 시스템의 학습+모델교환+집계 시간**이다. Server20/Client1~2TFLOPS·typed tensor bytes/링크 속도로 계산하고 실제 CUDA 학습의 사건 순서에 연결한 값이다. 초기1회 모델 download·평가·보고는 주 시간축에서 제외했다. 실제 전체 경과는 준비·학습·집계·평가·그림/보고를 포함하며 별도 수치다. 표의 가상 속도비를 실제 A5000 실행속도비로 해석하지 않는다.

## 동일 조건과 비교 범위

FedOptima 정렬 VGG5/cut2·CIFAR10·100명×500장·B128(마지막116)·capacity-constrained Dirichletα=.1·seed42, Server20/Client Uniform[1,2]TFLOPS·time_scale1·학습/집계 동일 서버다. 일반80명은 UL75~80/DL360~380Mbps, 저속20명(ID0,5,…,95)은 UL15~20/DL80~100Mbps다. Client별·방향별 seed42로 한 번 추출한 같은 링크를 모든 round·세 방법에 공유했다. 추가 RTT0·별도±10%변동 없음이다.

공통 Client/Server 초기값·분할·링크·연산 설정이 동일하다. FedOptima 고유 Aux의 초기값은 별도 기록한다. v6는 저속20명만 Prototype+ceil10% SD/W2를 쓰고 일반80명은 full SD다. SplitFedV2는 같은 저속 링크를 쓰면서 전원 full SD를 전송한다. FedOptima는 Aux local gradient·기존 SD upload credit1·counter sample 선택·공개 코드의 FedAsync 집계식을 유지한 별도 가상 시간 어댑터다. 공개 코드의 d≤4일 때 .9, 그 외 .9/[10(d−4)+1]은 논문의 역수식과 다르다. [구현과 한계](../10-heterogeneous-alpha01/README.md)를 따른다.

단일 seed 결과이며 통계적 우월성이나 논문 저자의 전체 배포 환경 재현을 입증하지 않는다. PiPAR는 같은 가상 학습 어댑터가 없어 이번 합본에서 제외했다. 다른 α=.5/IID·GPU1 Multi-update·과거 다른 모델/Client 수 결과는 섞지 않았다.

## 같은 정확도 최초 도달

현재 기록의 **첫 단일 공식 평가가 해당 정확도 이상**인 시각이다. 지속 달성이나 여러 seed 평균이 아니다.

| 기준 | SplitFedV2 | NA-SFLv6 | FedOptima |
|---|---:|---:|---:|
| 60% | 158.419초(R31) | 31.583초(R31) | 미도달 |
| 65% | 485.476초(R95) | 72.335초(R71) | 미도달 |
| 70% / 75% | 미도달 | 미도달 | 미도달 |

시간은 전부 누적 가상 학습+집계다. FedOptima의 짧은 총 가상시간만으로 같은 정확도에 더 빨리 도달했다고 주장하지 않는다.

## 라운드 병목과 서버 큐

| 항목 | SplitFedV2 | NA-SFLv6 | FedOptima |
|---|---:|---:|---:|
| 평균 대기량 | 0.002301 Jobs | 0.014407 Jobs | 0.175336 SD samples |
| 큐가 비어 있지 않은 시간 | 0.143754% | 0.892417% | 0.122354% |
| 양의 지속시간을 갖는 최대 대기량 | 4 Jobs | 5 Jobs | 512 SD samples |
| 가상 학습구간 Server 연산 busy | 0.863731% | 3.859519% | 4.039089% |

세 방법 모두 **지속적인 서버 큐 혼잡 환경은 아니다**. 큐는 완전 수신 후 서비스/선택 대기이며 처리 중과 전송 중을 제외한다. Native 두 방법의 분모는 drained 가상 학습구간이고 round 밖 모델 교환/FedAvg는 제외한다. FedOptima는 모델 집계가 학습 사이에 들어가는 연속 관측 시계가 분모다. FedOptima의 queue 단위는 SD 표본 수이며512를512Jobs나실제Job FIFO로 바꾸어 해석하지 않는다. Server busy는 설정한 FLOPs/FLOPS 자원의 모델 연산 비율이며 물리 GPU 사용률과 다르다.

네트워크 그룹별 마지막 Client optimizer 완료 시각의 round 평균을 계산하면 SplitFedV2는 일반80명이 **1.069547초**, 저속20명이 **5.060375초**다. v6는 일반80명이 **0.968902초**, 저속20명이 **0.704317초**다. 이 타임라인에서는 SplitFedV2가 저속 그룹의 전송/응답을 오래 기다리고, v6에서 해당 그룹의 SD 전송량을 줄인 뒤 일반 그룹이 round 종료를 결정한다. 서버의 지속 큐를 빠르게 해소했다는 결과와 구분한다.

FedOptima는 local visits **7,450,012**, Server 서비스 **14,810×128=1,895,680 SD samples**, 비동기 Client/Aux 집계14,802회다. 선택 SD는 local visits의 약25.45%다. 업로드/생략과 종료 시 전송 중 SD를 실제 로그대로 유지하며 모든 방문 표본을 Server가 학습했다고 쓰지 않는다. 종료 시 scheduler buffer는0이고 처리 중 서비스도 없지만 미발생 사건192개와 전송 중 자료는 남아 있어, 이를 큐에 추가하거나 임의로 drain한 시간을 만들지 않았다.

## 네 종류 그래프

정확도는 세 방법을 한 축에 겹친 기존 완료 합본을 쓴다. 기존24표준PNG/PDF와4합본PNG/PDF는 보존했다.

| 종류 | PNG | PDF |
|---|---|---|
| 라운드/비동기50k관측–정확도 합본 | [보기 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1674) | [다운로드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1675) |
| 누적 가상 학습+집계–정확도 합본 | [보기 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1676) | [다운로드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1677) |

| 방법 | 대표 round/관측 타임라인 | 전체 실행 최대 대기 큐 |
|---|---|---|
| SplitFedV2 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1678) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1679) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1680) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1681) |
| NA-SFLv6 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1682) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1683) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1684) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1685) |
| FedOptima | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1686) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1687) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1688) / [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1689) |

대표는 SplitFedV2 R1, v6 R8, FedOptima 관측149이며 각각 실제 완료 구간 소요시간 중앙값에 가장 가까운 관측이다. 동률은 작은 번호다. 최대 큐는 Native 두 방법R1, FedOptima관측2다. 양의 지속구간과 실제 대기/처리 멤버를 manifest에 저장했다.

SplitFedV2 기존 내부 그림의 색상은 알고리즘 역할을 기준으로 하여 full-SD 전원이 Fast로 표시됐다. 실제 저속 링크20명은 그대로 적용된 실행이다. 보고에는 새 분석 폴더에서 **네트워크 그룹**으로 색상만 구분한 표준4종8PNG/PDF를 생성했다. 대표 round·큐 최대 구간·실제 멤버는 기존 그림과 동일함을 검사했고, 기존 그림/manifest는 덮어쓰지 않았다. v6/FedOptima는 기존 그룹이 네트워크 그룹과 일치해 원래 그림을 사용한다.

## 검증·산출

[새 분석 묶음 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1690)의 [summary.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1691), [500평가 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1692), [검증 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1693)을 따른다.

Native **140,400Jobs**, 전체 **25,000,012 완료 local visits/500평가**, Native 공통137R **54,800개 증강 배치**, 세 방법 공통 Client-local epoch/batch **47,116개 입력SHA**를 검사했다. Client-local epoch 기준으로 비교하며 FedOptima의 비동기 관측 번호를 Native round와 동일시하지 않았다. typed byte/rate, FCFS max식, Server version, gradient 수신 후 B, Client별500장 coverage, native∑wait=∫Q, FedOptima coalesced sample-buffer 적분·원본 counter 선택 기록·공유 서버 비중첩과 집계식·완료 판정을 확인했다.

기존28PNG/PDF SHA와 main 원시/메타/그림92파일의 [SHA 목록 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1694)을 저장했다. 학습source669·원관리13·복구관리5·복구 전816파일·이전source664·canonical114·기존모델registry19항목을 보존 검증했다. 추가 보고용8그림과 script는 [별도 SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1695)로 남겼다.

추가 학습·CUDA 평가·모델 변경 없이 기존 keepalive 컨테이너에서 모델 없는 분석만 수행했다. 이번 실행은 checkpoint 저장·재개를 지원하지 않아 로그와 그림만 남는다.

감사는 기존 컨테이너의 `/workspace/HSFL/src`에서 아래 script를 실행한 기록이다. `analyze.py`는 기존 분석 summary가 있으면 거절하므로 재실행 시 별도 새 분석 출력 사본을 사용한다. 학습 실행 명령이 아니다.

```bash
docker exec -w /workspace/HSFL/src hsfl-keepalive env \
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
  python results/20261114_heterogeneous_alpha01_results/analyze.py
```
