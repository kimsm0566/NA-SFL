# NA-SFLv6 Server Multi-update — GPU1

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-14 (Asia/Seoul)

## 네 조건 모두 완료 — 2026-11-14 22:08:40 KST

**K=1·2·3·5 모두 최고 Test 정확도 30회 미개선으로 정상 종료했다.** 현재 권위는 [recovery_01/status.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1592)이다. 아래 재개·중단 기록은 당시 이력이며, 원래 root의 failed 상태는 보존한다. K1은 완료 결과를 재사용했고 K2/3/5는 동일 초기값으로 새로 실행했다.

이번 비교는 **VGG5/cut2·100명×500장·B128·Dirichlet α=.5·seed42**, 전원 UL75~80/DL360~380Mbps 고정 링크다. 뒤에 확정한 α=.1·저속20명 별도 링크 공통 환경의 결과와 혼합하지 않는다. Fast/Slow는 여기서 Full-SD/10%-SD 전송 역할을 뜻한다.

| 서버 업데이트/Job | 완료 R | 최고 정확도 (R) | 최종 | 마지막10R 평균 | 가상 학습+FedAvg 총시간 | 평균/R |
|---|---:|---:|---:|---:|---:|---:|
| K1 | 225 | 75.53% (195) | 75.34% | 74.949% | 220.298초 | 0.979103초 |
| K2 | 169 | 72.21% (139) | 71.41% | 71.204% | 165.507초 | 0.979331초 |
| K3 | 230 | 71.61% (200) | 70.01% | 70.674% | 225.766초 | 0.981593초 |
| K5 | 182 | 68.60% (152) | 67.38% | 66.593% | 181.678초 | 0.998229초 |

**시간 그래프/TTA는 가상 학습+FedAvg이며 평가·보고를 제외한다.** 실제 GPU 실행에서 기록한 학습+FedAvg 합은 K1/2/3/5 각각 4873.948/4263.858/6640.767/6587.264초이고, 평가·보고 등을 포함한 실제 전체 elapsed는 5286.531/4573.598/7064.266/6927.317초다. comparison CSV의 raw_actual_elapsed는 마지막 평가 시점 값이므로 최종 summary의 전체 elapsed와 구분한다. 실제 학습구간 안의 준비 비용 계측은 원래 정의를 유지하며 별도 가상 비용으로 추가하지 않는다.

| K | Server Idle (학습구간) | Idle 총시간 | 평균/최대 Queue (Jobs) | Job당 큐 대기 | 70% 첫 도달 TTA | 최근10R 평균70% TTA |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 95.994% | 209.270초 | 0.0153 / 5 | 0.0371ms | 52.872초 | 65.600초 |
| 2 | 91.988% | 150.662초 | 0.2073 / 21 | 0.5023ms | 80.305초 | 114.582초 |
| 3 | 88.010% | 196.633초 | 0.6721 / 40 | 1.6321ms | 136.441초 | 185.521초 |
| 5 | 80.353% | 144.493초 | 2.0895 / 56 | 5.1613ms | 미도달 | 미도달 |

75% 단일 평가는 K1만 R172/168.406초에 도달했다. 최근10R 평균75%와80%는 전 조건 미도달이다. K2/K5의 총시간이 짧은 것은 미개선 종료가 더 빨랐기 때문이며 목표 정확도 가속이 아니다. Queue는 완전수신→서비스 시작의 대기 Job이고 처리 중/전송 중은 제외한다. Idle은 가상 서버 학습 연산이 없는 시간으로 물리 GPU 사용률과 다르다.

Client별 라운드 평균 대기(ms), Fast/Slow 순서:

| K | Gradient Waiting | Upload Waiting | 다른 Client 종료대기 | 학습구간 compute-idle 비율 |
|---|---:|---:|---:|---:|
| 1 | 86.87 / 14.71 | 841.18 / 135.47 | 28.68 / 806.88 | 98.742% / 98.778% |
| 2 | 87.41 / 14.75 | 841.18 / 135.45 | 28.36 / 807.09 | 98.743% / 98.778% |
| 3 | 88.49 / 14.79 | 841.18 / 135.47 | 29.54 / 809.30 | 98.745% / 98.781% |
| 5 | 97.07 / 14.87 | 841.18 / 135.46 | 37.60 / 825.86 | 98.767% / 98.801% |

이 단일 seed에서는 K를 늘릴수록 Server Idle은 줄지만 정확도와 TTA가 악화했다. 서버/Client 업데이트 비율, 동일 Job 반복 학습, 변화한 서버 가중치에서 구한 Gradient 평균, BN 반복 갱신이 함께 바뀌므로 원인을 하나로 확정할 수 없다. 고정 K 추가 업데이트의 학습 이득은 확인되지 않았다.

원시 806R/322400Jobs·865200 ServerSteps/161200 ClientSteps를 검사했다. 공통169R의 67600Jobs/조건에서 초기 모델·분할·링크·증강 입력·선택 SD index·전송 Byte가 일치한다. 버전/W2/Prototype 관측수/Queue 적분/종료 판정, 표준32+합본4 PNG/PDF 해시, 원본source664·새666·canonical114·모델/registry19·원관리 및 실패 이력 보존 PASS다. [완료 감사 JSON](completion_review_20261114.json). 이번 조회에서는 학습·GPU 평가를 실행하지 않았다. 모델 checkpoint 미지원은 그대로다.

### 완료 그래프·CSV

- [네 조건 라운드–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1593)
- [네 조건 가상 학습+FedAvg 시간–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1594)
- 대표 라운드 타임라인: [K1 R6 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1595) · [K2 R4 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1596) · [K3 R3 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1597) · [K5 R22 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1598)
- 최대 Queue 스냅샷: [K1 5Jobs — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1599) · [K2 21Jobs — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1600) · [K3 40Jobs — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1601) · [K5 56Jobs — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1602)
- [요약 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1603) · [라운드별 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1604) · [완료 비교 manifest — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1605). 같은 경로에 PDF도 보존한다.

## 후속 사용자 지시에 따른 K2→K3→K5 재개 — 2026-11-14

사용자의 명시적인 재개 지시에 따라 **완료 K1은 재학습하지 않고 K2→K3→K5만 GPU1에서 실행**한다. 현재 권위 상태는 [recovery_01/status.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1606)이며 원래 root/status.json의 failed는 당시 이력으로 보존한다. [recovery_pointer.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1607)이 새 상태로 연결한다. 아래 결과조회 당시의 '재개 없음'은 과거 이력이다.

16:58KST 관리1824536/child1824561·물리GPU1 PID3513337로 K2 학습을 확인했다. 첫R 정확도27.23%·800Server/200ClientSteps·가상학습0.969134초는 기존 K2 Smoke 첫R과 일치하고, K1과 초기 모델·분할·네트워크도 동일하다. **재개 확인이며 K2/3/5 완료가 아니다.** [실행 확인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1608).

- `recovery_01/main/k1`은 완료 K1 결과를 가리키는 링크이고 K2/3/5는 새 결과 경로다. 모델 checkpoint를 이어 읽는 방식이 아니라 미실행 조건들을 원래 동일 초기값으로 시작한다.
- 학습 source666·원래 관리5입력·기존 결과/실패기록50파일의 SHA를 보존한다. 원본source664·관리4·canonical114·보호모델/registry19도 재확인했다. 기존 네트워크 속도는 그대로이며 별도 검토 중인 저속 링크 변경은 적용하지 않는다.
- wrapper가 교체하는 함수는 시작 전 `require_idle` 하나다. `run_one`, 학습 Executor, 서버/Client 연산, 평가, 가상시간, 종료 조건을 변경하지 않는다. 기존 CUDA8수치대조·4조건 각2R Smoke 검증을 재사용하며 같은 학습 검증을 다시 실행하지 않는다.
- GPU1 UUID/no compute process/사용률0%/가용80% 이상 조건은 유지한다. 프로세스가 있거나 메모리가 부족하면 즉시 중단한다. 프로세스가 없고 메모리가 충분한데 사용률만 남아 있으면 1초 간격 최대2회 재확인한다. 통과 시에는 반드시 원래0% 조건을 만족해야 하며 외부 작업이 끝날 때까지 대기하지 않는다.
- 부모/child의 매 검사에서 실제 process 목록·사용률·free/total MiB·판정·시각을 `recovery_01/guard_logs/`에 기록한다. 이후 오류/점유 거절 시 나머지 조건을 차단한다.
- 제어 테스트11개 PASS, 3개 resolved config는 K1 설정과 출력 경로 외 차이가 없다. [사전검사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1609) · [검사 결과 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1610).
- 종료 조건은 각 최고 Test 정확도30회 미개선/실제7시간·목표정확도 종료OFF다. 체크포인트 저장/재개 미지원은 유지한다.

완료 후 정확도 합본/CSV는 `recovery_01/main/comparison/`, 각 조건의 표준네그림은 `recovery_01/main/k{K}/standard_plots/`에 저장한다. K1을 포함한 네 조건을 함께 비교하며 가상 학습+FedAvg 시간축과 실제 GPU 시간을 분리한다. 활성 recovery 관리/guard/wrapper 및 원래source·YAML은 변경하지 않는다.

실행 명령(이미 시작한 경로에 중복 실행 금지):

```bash
docker exec -d -w /workspace/HSFL/src \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  hsfl-keepalive bash -c 'exec python -u results/20261114_v6_server_multiupdate_gpu1/recovery_01/resume.py > results/20261114_v6_server_multiupdate_gpu1/recovery_01/supervisor.log 2>&1'
```

## 이전 결과 조회 — 재개 전 2026-11-14 이력

**K=1만 완료, K=2 시작 전 GPU 검사 차단, K=3·5 미실행으로 비교가 중단됐다.** 아래의 시작 당시 진행 기록보다 root/status.json과 이 결과를 우선한다. 이번 조회에서 학습을 새로 실행하거나 기존 학습 소스를 변경하지 않았다.

| 조건 | 본학습 상태 | Round | 최고 정확도 | 최종 정확도 | 마지막10R 평균 |
|---|---|---:|---:|---:|---:|
| Baseline K=1 | 30회 미개선으로 정상 종료 | 225 | 75.53% (R195) | 75.34% | 74.949% |
| Multi-2 | GPU idle guard 차단 | 0 | — | — | — |
| Multi-3 | 미실행 | 0 | — | — | — |
| Multi-5 | 미실행 | 0 | — | — | — |

K=1의 가상 학습+FedAvg는 총220.298초, 평균0.979103초/R이다. 실제 GPU 실행의 학습+FedAvg는4873.948초(81분13.95초), 평가·보고를 포함한 실제 전체 elapsed는5286.531초(88분6.53초)다. 실제 elapsed와 가상 시스템 시간을 혼합하지 않는다.

가상 학습구간에서 Server Idle은95.993%(총209.270초), 평균Queue0.01530/최대5, Job당 평균Queue 대기는0.03706ms다. Client별 라운드 평균 Gradient Waiting은 Fast86.87ms / Slow14.71ms이며, Upload Waiting은841.18/135.47ms, 다른 Client 종료대기는28.68/806.88ms다. 학습구간 Client compute-idle은Fast98.742%/Slow98.778%, FedAvg 포함하면98.755%/98.791%다. 여기서 Fast/Slow는 SD 전송 역할 명칭이며 링크는 전원UL75~80/DL360~380Mbps 범위다.

75% 단일 평가 첫 도달은R172/가상168.406초다. **최근10R 평균75%와80%는 미도달**이며, 최근10평균의 최대도74.949%다. Multi-2/3/5 효과는 아직 판단할 수 없고, 아래2R Smoke를 본학습 비교 결과로 사용하지 않는다.

16:31:33KST에 K=2 child가 `skipped_busy: GPU1 requires no process, zero utilization and >=80% free`로 CUDA 학습 전에 거절됐다. 부모 사전검사와 child 검사 사이 상태 차이가 있었지만, 거절 당시의 process/util/free 개별 값이 저장되지 않아 외부 작업 점유인지 순간적인 사용률인지 확정할 수 없다. 원래 failed 상태·로그를 보존한다. 현재 조회에서는 양GPU 모두compute process없음/0%였다.

225평가/90000Jobs/90000ServerSteps/45000ClientSteps·종료판정·8표준그림SHA 및 기존source664/관리4/새source666/canonical114/모델registry19 보존을 확인했다. [집계·확인 결과 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1611).

네 그림: [라운드–정확도(비교 미완료 표시) — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1612) · [가상시간–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1613) · [K1 대표 라운드 타임라인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1614) · [K1 최대 Queue 스냅샷 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1615). K2/3/5의 본학습 곡선은 존재하지 않으므로 생성하지 않는다.

사용자 요청: 동일한 SD Job으로 서버만 K=1, 2, 3, 5회 업데이트하고 각 Step의 Gradient를 평균하여 한 번 반환한다. Client는 기존 W2 Pipeline에서 2개 Batch당 Adam Step 1회를 유지한다. 현재 상태의 권위는 [status.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1616)이다. **실행 시작과 완료를 구분한다.**

## 조건

현재 검증된 `20261114_virtual_time_learning`의 NA-SFLv6를 별도 동결 사본으로 확장했다. GPU0 실행 소스와 기존 결과는 변경하지 않는다.

| 항목 | 설정 |
|---|---|
| Model / Data | 정렬 VGG5 / CIFAR-10, cut2 |
| Client / Data | 100명 × 500장, Dirichlet α=0.5, seed42 |
| Batch / Client Update | B128, 마지막116, W2, 두 Batch Gradient 평균 후 Adam 1회 |
| Fast / Slow | 80명 Full SD, 20명(0,5,…,95) 전체 Batch Prototype + Random SD10% |
| Server Loss | 기존 v6의 0.8 SD CE + 0.2 (ProtoCE + 0.1 MSE) |
| BN | 기존 Dual running stats / shared affine |
| Optimizer | 기존 Client/Server Adam 0.001 및 weight decay 유지 |
| Server | 단일 공유 모델, FCFS, 같은 Job의 K회 처리는 중간 선점 없음 |
| 연산시간 | Server20 / Client1~2 TFLOPS, FLOPs/FLOPS 가상시간, time_scale1 |
| 링크 | Client별 독립 HASFL UL75~80 / DL360~380Mbps 고정추출, seed42, 추가 RTT0 |
| 본학습 종료 | 최고 공식 Test 정확도 30회 연속 strict 미개선 또는 조건별 실제7시간, 목표정확도 종료 OFF |
| 실행 | GPU1 UUID 단독 노출, K1→K2→K3→K5, 각 조건 fresh 초기화 |

가상시간 학습기의 기존 조건을 계승한 것이다. 과거 ResNet18·10명·±10% Mininet 환경과 같은 실험이 아니다. GPU1 실제 CUDA로 가중치를 학습하고, 가상 사건 순서로 모델 사용 및 전송 완료를 연결한다. 가상 시스템 시간은 물리 GPU 실행시간이 아니다.

## Gradient와 시간 계약

Job의 SD와 Prototype은 고정한 채 K회 F/B/Adam을 수행한다. 반환값은 각 Step **Adam 이전**에 계산한 Gradient의 산술평균이다. 서버 가중치가 Step마다 달라지므로 단일 고정 모델에서 계산한 Gradient와 다르다.

- Fast: SD 경로와 Prototype 경로가 결합된 전체 cut Gradient를 평균한다.
- Slow: `grad_selected_sd`, `grad_prototypes`를 각각 평균한다. 정수 class/index 메타데이터는 그대로 반환한다.
- 한 Job당 UL 1회 / DL 1회이고 Tensor Byte는 K에 따라 바뀌지 않는다.
- Global Prototype 집계는 원래 Job당 **1회**만 한다. 같은 관측을 K번 세지 않는다.
- 각 Step은 정상적인 학습 Forward이므로 BN의 각 domain 통계도 K회 갱신한다. K는 서버 학습 횟수·BN 갱신 횟수·Client와의 업데이트 비율을 함께 바꾼다.
- Client는 원래 Forward Graph 두 개를 유지하고 각 Batch Gradient에 1/2를 적용한 뒤 Adam 1회만 수행한다.
- Server 버전과 Adam step은 Job당 K 증가하고, Client 버전은 W2당 1 증가한다.
- 가상 Server 서비스 비용은 `K × 기존 Server Job FLOPs + 평균 Gradient 연산 FLOPs`다. K>1일 때 평균 연산은 floating Gradient 원소당 K−1회 덧셈과 1회 나눗셈이다. 메타데이터는 산술에서 제외한다. 기존 FLOPs 모델의 CE/MSE·메모리 접근 등 미포함 항목은 그대로 공개한다.

고정 K는 서버가 비어 있는 구간을 선택적으로 활용하지 않는다. 추가 연산으로 Queue 및 Gradient Waiting이 증가할 수 있다. 정확도와 TTA를 보지 않고 Idle 감소만으로 가속을 주장하지 않는다.

## 검증과 기록

- 제어/가상 비용/버전/W2/그래프 회귀 **40개 PASS**: [control_tests.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1617).
- GPU1에서 Fast/Slow × K1/2/3/5 **8개 CUDA 대조 PASS**. 수정하지 않은 원본 서버를 K회 호출한 독립 참조와 반환 Gradient·Server 모델/Adam/BN·Client 모델/Adam이 정확히 일치한다. 최대 차이0, 원래 W2 Client step1, Prototype 관측112개 유지: [cuda_equivalence.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1618).
- 실제 100명, 500장, 각 조건2R Smoke와 본학습의 진행/완료 여부는 `status.json`을 확인한다. Smoke 통과 판정은 `verify/smoke_audit.json` 생성 후에만 한다.
- Smoke 감사는 같은 초기 모델/partition/network/batch input/SD index, Tensor Byte, 400Jobs/R·50000visits/R·200ClientSteps/R·400K ServerSteps/R·Prototype50000관측/R 및 Queue 적분을 검사한다.
- 기존 canonical114·기존 동결 source664·관리4·보호 모델/registry19의 SHA를 재확인한다.
- 체크포인트 저장/재개는 기존 가상 학습기와 마찬가지로 지원하지 않는다. 종료 후 로그·지표·그래프가 남는다.

### 100명 Smoke 완료와 본학습 시작

각 K의 실제2R Smoke를 모두 완료했다. 4조건 합계3200Jobs·40만visits·1600ClientSteps·8800ServerSteps, 표준32 PNG/PDF의 SHA 및 원본 보존 감사가 통과했다. [전체 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1619) · [Smoke 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1620).

아래는 **2R 기능 검증 결과이며 수렴 성능 결론이 아니다**. GPU1 최대 allocated는 약13.67GiB였다.

| K | R2 정확도 | 평균 가상 학습+FedAvg/R | Server Idle(학습) | 평균 Queue | 최대 Queue |
|---:|---:|---:|---:|---:|---:|
| 1 | 31.09% | 0.979102초 | 95.99% | 0.0153 | 5 |
| 2 | 22.43% | 0.979331초 | 91.99% | 0.2071 | 21 |
| 3 | 25.67% | 0.981607초 | 88.01% | 0.6720 | 40 |
| 5 | 23.96% | 0.998275초 | 80.35% | 2.0904 | 56 |

K를 늘리면 Idle은 줄지만 Queue 대기가 증가하는 경로가 확인된다. 본학습은 Smoke 모델을 이어 쓰지 않고 15:03KST에 fresh K1→2→3→5로 시작했다(관리1824202, 첫 child1824234). **현재 K1 진행이며 네 조건이 완료된 상태가 아니다.** GPU1 K1을 새 기준선으로 사용하며, GPU0에서 실행한 과거 v6 정확도 곡선을 대신 사용하지 않는다. 본학습의 현재 Round/완료 상태는 root/status.json 및 main/k{K}/rounds.jsonl을 확인한다.

완료된 Smoke의 네 그림: [K 합본 라운드–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1621) · [K 합본 가상시간–정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1622) · [K5 대표 라운드 타임라인 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1623) · [K5 최대 Queue 스냅샷 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1624). 다른 K의 타임라인/스냅샷도 각각 smoke/k1, k2, k3의 standard_plots에 보존했다.

## 산출물

결과: [`src/results/20261114_v6_server_multiupdate_gpu1/` — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1625). 실제 저장은 `/mnt/data/sunmin/HSFL/src/results/20261114_v6_server_multiupdate_gpu1`이고 프로젝트 표준경로가 symlink로 연결된다. 기존 keepalive의 `/mnt/data` mount가 필요하다.

각 조건의 `rounds.jsonl`, `jobs.jsonl`, `clients.jsonl`, `prototype_counts.jsonl`, `aggregation.jsonl`에 가상시간·별도 실제 CUDA/실행시간·각 Step Loss/버전/BN·평균 연산시간·Byte·Client 대기·GPU peak를 기록한다.

완료 조건마다 기존 공통 생성기로 다음 네 그림을 PNG/PDF로 만든다.

1. `main/k{K}/standard_plots/accuracy_vs_round`
2. `main/k{K}/standard_plots/accuracy_vs_time`
3. `main/k{K}/standard_plots/representative_round_timeline`
4. `main/k{K}/standard_plots/maximum_queue_snapshot`

사용자 보고용 정확도 그림은 `main/comparison/accuracy_vs_round.{png,pdf}`와 `accuracy_vs_time.{png,pdf}`에 **K1/2/3/5 합본**으로 작성한다. 현재 요청의 K ablation만 비교하며, 다른 조건의 알고리즘 결과를 섞지 않는다. 대표 타임라인은 가상 학습시간 중앙값에 가장 가까운 실제 수행 Round, Queue는 완전 수신→서비스 시작 대기이며 처리 중 Job을 제외한다.

`main/comparison/summary.{csv,json}`: 정확도/최근10평균·학습+FedAvg 시간·Server Idle·Queue 평균/최대/Job당 대기·Fast/Slow Client Gradient/Upload/종료장벽 대기·통신량·Peak 메모리·TTA. TTA 목표는 보고용 65/70/72/74/75/80%, 단일 평가 및 최근10평균의 첫 도달을 따로 기록하고 미도달은 null이다. 주 시간축은 **가상 학습+FedAvg**, 평가·기록 제외. Server Idle/Queue는 학습구간 기준이며 Client Idle은 FedAvg 포함값도 별도 필드에 기록한다.

## 실행 명령

프로젝트 루트에서 아래처럼 기존 Docker를 사용한다. `--phase smoke`와 `--phase main`은 fresh 출력만 허용한다. 이미 진행/완료한 경로에 중복 실행하지 않는다.

```bash
docker exec -d -w /workspace/HSFL/src \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  hsfl-keepalive bash -c 'exec python -u results/20261114_v6_server_multiupdate_gpu1/launch.py --phase main > results/20261114_v6_server_multiupdate_gpu1/main_supervisor.log 2>&1'
```

관리자는 GPU1 다른 작업·가용 메모리 부족을 발견하면 즉시 중단하며 대기 큐에 넣지 않는다. 실제 child 오류 시 다음 K를 실행하지 않는다. 활성 `source/`·`launch.py`·`report.py`·`verify/`·YAML 입력은 변경하지 않는다.
