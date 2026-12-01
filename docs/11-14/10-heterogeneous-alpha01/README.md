# 공통 이질 네트워크 고정과 α=0.1 세 방법 GPU0 실험

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-14 (Asia/Seoul). 사용자가 네트워크 기본 환경을 확정하고 GPU0에서 SplitFedV2·NA-SFLv6·FedOptima 실행을 지시했다. NA-SFLv2 표기는 사용자 답변으로 **v6**로 정정했고 분포는 **Dirichlet α=0.1**로 지정했다.

현재 상태는 [recovery_01/status.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1654)이 권위다. [recovery_pointer.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1655)이 연결한다. 원래 [status.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1656)의 실패 기록은 보존한다. 준비/짧은 검증과 본학습 시작·완료를 구분한다. 이전 α=.5 결과와 합치지 않는다.

**최종 완료:** 2026-11-14 20:24:47 KST 세 방법·합본·보존 감사가 모두 완료됐다. SplitFedV2 137R/최고68.08%/최종64.82%, v6 214R/69.79/67.75%, FedOptima149비동기관측/58.99/57.31%이며 모두30회 미개선 종료다. 평균 가상 학습+집계/R은5.110275/1.018802초이고 Fed는관측당.275343초다. [완료 비교·네 종류 그래프·큐 통계·시계 정의](../11-heterogeneous-alpha01-results/README.md)를 우선 확인한다. 아래 준비·실패·재개 문장은 당시 이력이다.

## 18:02 중단 확인과 남은 두 방법 재개

2026-11-14 18:02:05 KST 원래 관리자는 SplitFedV2가 정상 종료한 뒤 다음 GPU0 유휴 검사에서 `skipped_busy`로 중단됐다. 당시 UUID/사용률/free/process의 개별 검사값은 저장하지 않아 어느 항목이 거절을 일으켰는지, 다른 작업이 있었는지는 확정할 수 없다. v6와 FedOptima는 출력 폴더·로그가 생성되지 않은 미시작 상태였다.

| 방법 | 중단 당시 상태 | 최고 Test | 최종 Test | 종료 |
|---|---|---:|---:|---|
| SplitFedV2 | 137R 완료 | 68.08%(R107) | 64.82% | 최고 이후30회 미개선 |
| NA-SFLv6 | 미시작 | — | — | 다음 단계 시작 전 검사 거절 |
| FedOptima | 미시작 | — | — | 후속 차단 |

SplitFedV2 마지막10평균65.063%, 주 누적 가상 학습+FedAvg700.107663초, 실제 전체 경과3025.073614초(약50분25초)다. 실제7h 제한에 도달한 종료가 아니다. 표준 네 종류8PNG/PDF는 원래 `main/splitfedv2/standard_plots/`에 보존했다.

사용자의 기존 세 방법 순차 실행 지시를 완수하도록 새 [복구 관리자 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1657)에서 완료 SplitFedV2는 재사용하고 **미시작 v6→FedOptima만** 같은 원래 명령으로 실행한다. 학습 source669·원래 관리자13항목·설정·초기값·네트워크/분할은 수정하지 않는다. 원래 파일816개의 크기/SHA를 별도 보존하고 원래 실패 상태도 덮어쓰지 않는다.

새 관리자의 GPU 검사는 snapshot을 전부 기록한다. resident process·메모리부족·잘못된 UUID면 즉시 거절한다. 프로세스가 없고 free≥80%이면서 사용률만 남아 있으면 최대두 번1초 간격으로 재조회하고 기존0% 기준을 만족해야 실행한다. 다른 GPU의 프로세스는 대상 GPU0의 점유로 판단하지 않는다. 외부 작업 대기 큐를 만들거나 기준을 완화하지 않는다. 자식 학습기의 기존 strict guard도 그대로 유지한다.

복구 제어7개 통과, 기존816파일/학습669/원관리13/기존source664/canonical114/모델registry19 보존, 원래 resolved 설정과 남은 두 명령의 완전 일치, 완료 SplitFed137R 및8그림SHA를 검사했다. 18:06:40 KST preflight는 GPU0 process0/util0/free24166/24564MiB로 통과했다. [복구 preflight — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1658), [GPU 검사 원시 기록 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1659), [제어 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1660)를 따른다.

**재개 당시 확인:** 18:07:38 KST 복구 관리자 container1825008, v6 child1825019(물리 GPU0 CUDA3605689)로 시작했다. 당시 v6 진행·FedOptima 대기였고 이후 위 최종 완료 상태로 종료됐다. 원래 SplitFedV2를 다시 학습하지 않았다. 복구 관리5항목도 SHA 동결했다. 당시 실행 명령은 동일 컨테이너/환경에서 `python -u results/20261114_heterogeneous_alpha01_gpu0/recovery_01/run.py`였다. 이미 완료된 이 명령을 중복 실행하지 않는다.

**당시 본학습 시작 이력:** 2026-11-14 17:11:30 KST 관리자 container PID1824813, 첫 SplitFedV2 child1824830(물리 GPU0 CUDA PID3531195)으로 fresh 순차 실행을 시작했다. 첫 완료 round와 실제 GPU0 CUDA 프로세스, 검증본과 동일 초기모델/분할/링크, source669·관리13SHA 불변을 확인했다. 당시 SplitFedV2 진행·v6/FedOptima 대기였으며 현재 상태는 위 복구 기록을 우선한다. [당시 시작 확인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1661)을 따른다. Native status의 `preparing`은 기존 실행기가 종료 전 갱신하지 않는 필드이므로 실행 중 상태는 상위 status·`rounds.jsonl`·`termination.json`을 함께 본다.

## 앞으로의 기본 환경

[공통 기계 판독 설정](../../../src/configs/experiment_environment.json)을 후속 실험 기본값으로 등록했다. 새 실험은 이 환경을 연결한 독립 사본에서 실행하며 과거 동결 소스와 진행 중인 GPU1 별도 실험은 변경하지 않는다.

| 항목 | 설정 |
|---|---|
| 모델·데이터 | FedOptima 정렬 VGG5/cut2·CIFAR10·100명×500장/B128(마지막116)·Dirichlet α=.1·seed42 |
| 일반80명 | UL Uniform[75,80]Mbps / DL Uniform[360,380]Mbps |
| 저속20명 | ID0,5,…,95·UL Uniform[15,20]Mbps / DL Uniform[80,100]Mbps |
| 추출 주기 | seed42로 Client·방향별 한 번, 모든 round와 세 방법에서 동일 |
| 추가 네트워크 | RTT0·jitter/loss0·별도±10%변동 없음·Client별 독립 UL/DL 직렬화 자원 |
| 연산 | Server20/Client Uniform[1,2]TFLOPS·가상 시스템 시간·time_scale1 |
| 서버 | 학습/집계 동일 서버, inter-server 전송 없음 |
| 종료 | 각 방법 최고 공식 Test30회 연속 strict 미개선 또는 실제25200초(7h), 목표 정확도 종료 OFF |
| 실행 순서 | GPU0 SplitFedV2 → NA-SFLv6 → FedOptima, 각 fresh 실행 |

저속 범위와80/20혼합은 사용자 설계다. HASFL에서 참고한 것은 일반 링크 범위이며 저속 범위를 논문값이라고 주장하지 않는다. 다운로드가 더 높은 비대칭 링크를 명시적으로 가정한다. 실제 통신시간은 typed tensor bytes×8/(Mbps×10^6)이고 헤더·재전송은 제외한다.

네트워크 저속20명은 알고리즘 역할과 별도로 선정한다. SplitFedV2도 동일 저속 링크를 쓴다. v6만 해당20명의 SD ceil10%+Prototype/W2를 쓰며 Fast80명은 full SD다. Client 연산 TFLOPS는 기존 seed42 추출을 유지한다.

## 실제 CUDA와 가상 시간

기존 검증된 [가상 학습 source664 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1662)를 새 결과 폴더에 복사했다. 기존 학습/집계/초기값/분할·증강을 유지하고 네트워크 프로필·기본α·외부 디스크 데이터 경로를 연결했다. 8192배·sleep padding·A5000실측 정규화·Mininet은 사용하지 않는다. 주 시간축은 가상 학습+모델교환+집계, 실제 경과시간은 별도다. 초기 모델 배포는 별도 기록하고 주 시간축에서 제외한다. 체크포인트 저장·재개는 이번 실행도 미지원이다.

이전 두 방법 합본의 round마다 전체 Job 파일을 재독하는 부분은 새 사본에서 한 번만 읽도록 수정했다. 기존 실행 중인/완료 보고 소스는 보존했다.

## FedOptima 어댑터

기존 가상 학습기는 FedOptima를 지원하지 않아 새 [가상 자원 시계 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1663)와 [CUDA 어댑터 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1664)를 추가했다. 공개 코드의 `TaskScheduler.get_activation_counter`와 `AsyncServerModel.fedasync_aggregation`을 실제 호출하며 독립 메타데이터 스케줄러와 선택 결과를 매 서비스 대조한다.

- Client마다 기존 matched Aux Conv/BN/ReLU/Pool/Dense로 local CE를 학습하고 Client/Aux Adam을 지속한다. Server gradient는 Client 학습에 쓰지 않는다. Server Adam도 지속한다.
- 기존 HSFL 어댑터의 SD upload credit1과 ACT_CHECK를 유지한다. 전송 중인 SD가 있으면 local Aux 학습은 계속하고 추가 SD 업로드를 건너뛴다. 원본 무제한 송신 코드와 다른 기존 보완이며 선택·생략 수를 기록한다.
- SD 완전수신 후 Client별 sample buffer에 넣고 누적 수신 counter가 가장 적은 Client부터128표본을 선택한다. 한 프레임을 나누거나 여러 Client를 합칠 수 있다. 처리 중 표본은 buffer에서 제외한다. FIFO 작업 수로 바꾸지 않는다.
- Client는 자기500장 epoch마다 Client+Aux 모델을 업로드하고 자기 집계 응답을 기다린다. 다른 Client는 계속 진행한다. 공유 서버에서 모델 집계가 SD 서비스보다 우선하며 별도 서버 전송은 없다. UL/DL의 모델 전송과 SD가 같은 Client 링크를 공유한다.
- 집계는 공개 코드 그대로 d≤4이면α=.9, 그 외 .9/[10(d−4)+1]이다. 논문의 1/(d+1) 식과 다르므로 논문 알고리즘 완전 재현이라고 주장하지 않는다. Client/Aux 상태의 원소별2곱+합+나눗셈4FLOPs를 Server20TFLOPS로 환산한다.
- Client의 F는 기존 VGG5 profile, 나머지는 Client B2×F + Aux3×F + 두 Adam14ops/parameter다. SD Server 서비스는128표본의3×F+Adam이다. 기존 profile과 같은 구조 추정이며 CE·제어·복사 비용은 가상 시간에서 제외한다.
- 50,000 **완료 local visits**마다 서버가 idle인 사건 경계에서 현재 global Client+Server의 공식 Test10,000장을 평가한다. 평가 중 가상 시계는 멈추며 이미 진행 중인 가상 Client 작업을 배수하거나 새 라운드 장벽을 만들지 않는다. 실제 평가 wall은 별도다. 첫 관측이 SD 도착보다 빨라 Server 학습0회일 수도 있으며 이를 숨기거나 평가를 임의로 늦추지 않는다.
- 큐는 SD **표본 수**이고 도착부터 선택까지의 표본×대기시간과 마지막 미처리 표본의 검열 대기를 합쳐 ∫Q를 검증한다. 다른 두 방법의 큐 단위는 Job이므로 수치를 직접 동일 단위로 비교하지 않는다. 마지막 부분 관측의 큐는 최대값에 포함하고 정확도·중앙값 대표 관측에서는 제외한다.

실제 GPU의 실행속도가 사건 시계에 섞이지 않는다. 이는 기존 원본 비동기 학습 의미를 가상 자원에 연결한 환경 어댑터이며 공개 코드의 물리적 배치 완전 재현은 아니다.

## 검증·실행·보존

모델 없는 제어 검사, 원본 Client/Server 메서드 CUDA 수치 대조, 세 방법 각각100명·실제CIFAR2관측/round Smoke를 거친 뒤 fresh 본학습을 실행한다. CUDA 대조는 B128/116에서 Client/Aux/Server 상태와 세 Adam 상태를 확인한다. 첫 수치검증의 reference 설정 누락(TASK_TYPE)은 검증 harness에서만 수정하고 재실행하며 학습 소스/기존 결과는 바꾸지 않았다.

[제어 로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1665), [원본 CUDA 수치 대조 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1666), [Smoke 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1667), [preflight — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1668)을 따른다. GPU 회귀 suite는 실행하지 않는다. 현재 작업의 실제 모델 연산은 GPU0만 사용한다.

완료한 준비 검증: 제어32개 통과, 원본 Client/Server 학습 메서드를 실제 호출한 B128/116 CUDA 수치 대조에서 Client/Aux/Server와 세 Adam 상태 최대오차0이다. 세 방법 모두100명으로2round/관측을 완료했다. Native1600Jobs와 FedOptima160ServerSteps/126비동기집계·총300,028완료 local visits, 공통720개 Client-local 증강 입력의 SHA 일치, 초기모델·분할·링크 일치,24표준PNG/PDF·합본4PNG/PDF, typed bytes/전송시간·FCFS·공유서버 비중첩·큐 적분을 확인했다. FedOptima 최대buffer512는 **표본 수**다. 새 source669/불변관리13항목을 동결했고 기존source664·canonical114·모델/registry19항목을 보존 검증했다. [준비 검증 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1669)의 `main_training_started=false`는 준비 당시 기록이며 이후 본학습 시작 여부는 status.json을 따른다.

물리 저장은 `/mnt/data/sunmin/HSFL/src/results/20261114_heterogeneous_alpha01_gpu0`이며 표준 `src/results/20261114_heterogeneous_alpha01_gpu0`는 symlink다. 컨테이너 재시작 시 `/mnt/data` mount부터 확인한다. 기존 source664·canonical114·모델/registry19항목을 hash로 보존 검증한다. 새 source/관리 입력도 SHA로 동결하며 active 입력을 수정하거나 중복 시작하지 않는다. 자식 시작 전 GPU0 resident process·0%util·80%free·UUID를 확인하고 busy/오류면 후속 실행을 차단한다.

```bash
docker exec -d -w /workspace/HSFL/src hsfl-keepalive env \
  CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5 \
  PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/dev/shm/hsfl_hetero_mpl \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -u results/20261114_heterogeneous_alpha01_gpu0/launch.py
```

명령은 fresh root 전용이며 이미 `main/`이 있으면 거절한다. 방법별 실제7h는 평가를 포함하는 기존 정책의 wall budget이고 가상7h가 아니다. 종료 후 보고·그림 시간은 별도다.

## 네 종류 그래프

종료 후 [합본 생성기 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1670)는 세 방법의 같은 초기모델/분할/네트워크를 확인하고 Client별 local epoch·batch에 해당하는 실제 증강 입력 SHA를 비교한다. FedOptima 관측 번호를 동기 round 입력과 임의로 동일시하지 않는다. PiPAR는 이번 요청에 없고 같은 어댑터도 없어 제외한다.

| 종류 | 경로 (`main/` 아래) |
|---|---|
| 라운드/비동기 관측–정확도 합본 | `comparison/accuracy_vs_round.png` / `.pdf` |
| 가상 학습+집계 시간–정확도 합본 | `comparison/accuracy_vs_time.png` / `.pdf` |
| 각 대표 round/관측 타임라인 | `{splitfedv2,v6,fedoptima}/standard_plots/representative_round_timeline.png` / `.pdf` |
| 각 최대 대기 큐 스냅샷 | `{splitfedv2,v6,fedoptima}/standard_plots/maximum_queue_snapshot.png` / `.pdf` |

각 방법의 표준4종8PNG/PDF와 manifest도 유지한다. [Smoke 합본·네 종류 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1671)는 기능 검증이며 수렴 결과가 아니다.
