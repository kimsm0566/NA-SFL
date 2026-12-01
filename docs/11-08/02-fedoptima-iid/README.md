# FedOptima IID GPU1 진단

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


## 완료 결과 — 2026-11-08 03:15 KST 종료

| 지표 | 결과 |
|---|---:|
| 학습 wall / 종료사유 | 7200.000초 / wall_time_limit |
| 완료 평가 횟수 | 276회 (완료local30k방문별비동기관측) |
| 마지막 Test | 87.02% (R276,7175.463초) |
| 최고 Test | 87.49% (R253) |
| 마지막10회 Test 평균 | 86.50% |
| Local / Server 샘플 방문 | 8,309,040 / 3,216,000 |
| Server 업데이트 | 25,125 |
| 전체 wire UL / DL | 429.961 / 8.229 GB |
| Peak allocated / reserved | 2.184 / 8.391 GiB |

70/80/85%를처음넘은시간은각498.01초(8분18초,R31) /1159.78초(19분20초,R66) /2699.55초(약45분,R129)다. 최초crossing이며지속충족기준과다르다. 마지막공식평가는중단요청24.54초전이다. 이후저장된최종checkpoint를다시평가하지않았으므로87.02%는마지막기록된Test다.

전체7200초에서계측compute phase구간의합집합(pacing포함)을busy로센Fast/Slow비연산비율은 **82.72% / 85.20%**, Server phase밖은 **73.80%**다. ServerCUDAevent밖은74.04%다. 평가/FedAsync·모델전송도분모에포함하며통신대기만의비율이나물리GPU사용률이아니다. RatioOpt학습구간만의idle와분모가다르다.

Counter-scheduler SD samplebuffer는시간가중평균 **669.93samples**,최대 **2728samples**다. Job FIFO큐와단위가다르다. 전원Aux-local학습·한GPU의연산경합·비동기집계를포함한다.

기존Non-IID100관측/GPU0는마지막36.19%/마지막10평균36.258%,기존Non-IID5h/GPU1은59.56%/59.075%였다. 이번IID에서는높은정확도를확인했지만기존100회와는GPU·wall예산,5h와는연산pacing도다르다. IID만의인과효과나논문전체조건재현을주장하지않는다.

| 그래프 | PNG | PDF |
|---|---|---|
| 라운드/정확도 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1189) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1190) |
| 시간/정확도 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1191) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1192) |
| 대표 관측 창의 도착/서비스/버퍼 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1193) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1194) |
| 전체 최대 SD 버퍼 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1195) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1196) |

[자동 비교 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1197) · [완료·idle 집계와해시검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1198)

실행915파일/native119artifact·자체최종모델SHA·기존5모델/registry SHA·276회원시평가/마지막10평균·실제wire송수신byte일치·프로세스종료·네트워크정리를CPU로재확인했다. 최종모델1개를이번묶음에별도보존했고새GPU실행이나재평가는없다.


작성일: 2026-11-08 (Asia/Seoul). **7200초 본학습 정상 완료**. 아래 시작 기록은 이력이며 완료 결과와 실행 상태는 [관리 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1199) 및 [학습 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1200)가 우선한다.

사용자 후속 정정에 따라 기존 ResNet18 / Client10×3,000 / cut2 등 학습 조건을 유지하고 분할만 IID로 바꾼다. GPU1에 fresh 모델로 학습 wall7,200초를 배정한다. 고정100round, 최근10회 평균70% 조기종료, loss plateau 종료는 사용하지 않는다. 시작·준비·종료 정리는7,200초 학습 clock 밖이며, 기존과 같이 최초 모델 배포부터 학습 중 공식 Test 평가까지는 clock에 포함한다. 완료된 local visits30,000개마다 평가하는 비동기 관측 round이며 Client 전체의 epoch barrier가 아니다.

| 항목 | 설정 |
|---|---|
| 모델 / 데이터 | 기존 CIFAR-stem ResNet18 / CIFAR10 공식 train50k 중30k, Test10k |
| Cut / Clients | cut2 / 10명×3,000개 |
| 분할 | 기존 allocator의 IID 분기: seed42 permutation30k를10개 disjoint subset으로 분할 |
| 기존 Non-IID와 ID 관계 | 전체 선택된30,000 ID 집합은 동일, Client별 배치만 변경 |
| IID class 수 | Client별 class당257~351장; 정확히300장씩 강제한 stratified IID는 아님 |
| 배치 / 최적화 | B128, 마지막56, drop_last=False / Adam.001·wd.0005·(.9,.999)·eps1e-8 |
| 연산 | 기존 네 방법 비교와 동일한 HASFL FLOPs, Client ID별U[1,2]TFLOPS, 공유Server20TFLOPS |
| 네트워크 | 실제Mininet TCP, Fast8 UL/DL100/100Mbps, Slow0/5 20/50Mbps, RTT10ms, UL/DL 독립±10%·seed42 |
| 원본 학습 규칙 | 전원 Aux local gradient, counter scheduler, 비동기 FedAsync Client/Aux 평균, optimizer 지속, SD upload credit1 |
| 정밀도 / GPU | FP32, TF32 off / GPU1 UUID GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 한 장 공유 |
| 종료 | 학습 clock7,200초 도달 요청 후 bounded cooperative cleanup, 기존5개 보존 + 이번 최종1개 별도 유지 |

원본 [FedOptima 논문](https://arxiv.org/abs/2504.13850)과 [저자 코드](https://github.com/blessonvar/FedOptima)의 자원 독립·Aux·counter scheduler·FedAsync 구조를 기존 환경 adapter로 실행한다. 기준 원본 commit은`3eba341c7f4ca4fafc450ec2714a05484a14fdb8`이다. 기존 matched adapter처럼 CIFAR-stem ResNet18/cut2·입력128채널 Aux·단일GPU/Mininet·30k방문 평가·credit1 유한 전송 보완을 유지한다. 논문 원본 정확도/시간의 완전 재현이나 동일 예산 인과 대조가 아니다. 저자 Config 기본 balance_iid와 이번 shuffle IID allocator는 분할 정책 세부까지 동일하다고 주장하지 않는다.

`launch_source/`는 기존166 source map을 전부 먼저 검증한 뒤 복사한 분리 import closure다. canonical/source/result/checkpoint를 덮어쓰지 않는다. `hsfl/model_data.py`의 partition 인자, `hsfl/runtime.py`의 명시적 accuracy-stop opt-out·프로젝트 artifact 경로/분리 source 경로·관측/그림 hook, `hsfl/protocol.py`의 관측 callback만 기존 사본에서 변경한다. 저자 `AsyncClient`, `AsyncServerModel`, `TaskScheduler`, aggregation alpha 수식은 바꾸지 않는다. 추가 `hsfl/standard_plots.py`는 관측 자료를 표준 그림 API로 바꾼다.

네 그림은 round/accuracy, measured wall/accuracy, 중앙값 round의 실제 도착·서비스·큐 timeline, 전체 관측 최대 큐 snapshot이다. FedOptima의 queue는 단일 batch FIFO가 아니라 counter scheduler의 SD sample buffer다. fully received wire frame, scheduler admission/selection, 혼합·분할128개 서비스 chunk를 구분한다. 가상의 frame→service membership이나 drained barrier를 만들지 않는다. 각 관측 창은 이전 Test 완료→다음 Test 완료이며 첫 창은 최초 모델 배포부터다. Window 경계에서 buffer state를 이월하고 서비스 막대는 경계에서 잘라 표시한다. 종료시 마지막 부분 창은 정확도/중앙값 선택에서 제외하고 전체 최대 큐 계산에는 포함한다. 실제 raw event는 모두 보존한다.

초기 관리 검증은 실제 데이터/분할 ID·동일 compute/network·101회 뒤에도100R/70%로 멈추지 않음·7,200초 wall stop을 확인했다. 모델 연산 없는 targeted control/trace 검증 결과와 실제 CUDA Smoke 결과는 JSON/log를 따른다. GPU 회귀 suite·패키지 설치·새 컨테이너·GPU0 사용은 없다. Smoke 최종 모델은 finite/hash 확인 후 폐기한다.

첫 Smoke의 학습 엔진은2회 평가·78,000 local visits·138 Server updates를40.073초에 완료했고 전원 CUDA·partial batch·Server SD·networkclosed·소스 불변·자체 checkpoint 폐기를 확인했다. 이후 관리용 import 감사가 자기 자신의 worker 파일(`__main__`, `__mp_main__`)도 외부 import로 잘못 분류해 exit1을 냈다. 허용 범위를 정확히 해당 worker 파일로 고쳐 원시 로그를 보존했으며, 최종 plotting hook 포함 Smoke를 별도 경로에서 검증한다. 이 오류를 학습/Mininet 실패로 해석하지 않는다.

자동 비교는 기존 Non-IID100visit-round GPU0 및 이전 Non-IID5h GPU1 결과를 함께 표로 남긴다. 전자는 GPU 모델·wall 예산이 다르고, 후자는 compute pacing까지 다르므로 정확도 차이를 IID 하나의 인과 효과나 FedOptima 전체 우열로 결론짓지 않는다. 단일seed42 진단이며 학습 wall7,200초가 끝나기 전 완료 결과로 표현하지 않는다.

현재 사용자 지시가 **기존 checkpoint 보존**을 명시하므로 이 작업에는 이전 전역최신5개 prune 규칙의 예외를 적용한다. 기존 registry와 등록된 모든 최종모델의 bytes/SHA256을 `preserved_checkpoints.json`에 먼저 동결했다. 새 opt-in `preserve_existing_checkpoints=True`는 자신의 최종1개를 이번 result에 남기고, 기존 registry를 갱신하거나 기존 모델을 삭제하지 않는다. 종료시 기존 registry와 각 checkpoint의 보존을 다시 검증한다. 이전 기본 경로의 전역최신5개 동작은 유지한다.

## 실제 시작 확인

2026-11-08 01:14:36 KST supervisor510941 / child510947로 GPU1 fresh7,200초 본학습을 시작했다. 실제 학습 clock 시작은 약01:14:42.853 KST, 종료 요청 예정은 약03:14:42.853 KST이며 이후 bounded cleanup/최종파일·그림 저장이 이어진다. 이 시작 확인은2시간 학습 완료가 아니다. 첫 공식2회 평가는20.64→24.37%였으며 초기값/분할 기능 확인값이다. 현재 정확도 추세나 최종 성능으로 해석하지 않는다.

최종 실제Smoke02는exit0,2회 평가·81,000 local visits·17,920 Server SD samples·140 Server updates·41.308초, peakallocated2.662GiB를 확인했다. 전원 CUDA, 실제TCP byte 일치, counter samplebuffer 보존, 원래 모델 초기값 동일, 같은30k ID의IID 분할,361개 프로젝트 import의 사본 내부 경로, 네 그림의PNG/PDF, 자체checkpoint폐기 및 기존5개/registry bytes보존을 감사했다. 관리자 SIGTERM/중복실행 소유권 수정 후 targeted55검사와 독립 재검토를 통과했다. 실행소스908개+관리7개=915파일 동결hash가 본학습 시작 후에도 일치했다.

상태와원시경로: `status.json`, `main/status.json`, `main.log`, `launch_confirmation.json`, `smoke_validation.json`, `prelaunch_review.json`, `launch_sha256.json`. 완료 후 `main/standard_plots/`와 `comparison.json`을 자동 저장한다.

실행 명령은 아래와 같다. 이미 실행 중이므로 같은 결과 폴더로 다시 실행하지 않는다.

```bash
docker exec -d -w /workspace/HSFL/src/results/20261108_fedoptima_iid_gpu1 \
  -e PYTHONDONTWRITEBYTECODE=1 hsfl-keepalive python -u supervisor.py
```

Canonical에는 검증된 IID 옵션·관측·표준 그래프 hook을 반영했으며 실행 중인 `launch_source/`와 관리 파일은 변경하지 않았다. Canonical의 소스/결과 root는 `src/`이고, 실행 사본의 경로 계산만 사본 배치에 맞게 분리되어 있다. 변경 전 파일은 RatioOpt 묶음의 `canonical_before/`와 `canonical_promotion.json`으로 보존했다.
