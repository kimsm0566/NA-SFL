# FedOptima 원본 VGG5·8 Client GPU1 재실험

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-12. 사용자 요청: 수정한 VGG5와 동일한 원본 구조로 논문 Client 수·데이터 수를 맞추고 GPU1에서 다시 학습한다.

수정일: 2026-11-13. **본 실행은 완료되었으며 논문 수식과 공개 코드 실행 경로의 차이를 확인했다.** 아래 시작 시점 기록은 과거 이력이다.

## 완료 결과와 논문 재현 차이 — 2026-11-13 확인

11월12일16:37KST 관리자 완료/9개 process exit0. 400회 비동기 평가, 최고72.46%(370회), 최종70.56%, 마지막10회 평균70.598%다. 최고 이후30회 미개선으로 종료했으며 10시간 상한 때문이 아니다. 원본 training clock1096.54초는 평가 포함이며 관리자 전체1127.089초와 구분한다. 원시 CSV/400점 정확도 일치와 4종 PNG/PDF8개 SHA를 확인했다.

48개 공개 소스 파일은 수정되지 않았다. 그러나 **공개 코드 그대로 실행했다는 사실이 논문 Algorithm4와 동일한 실행을 보장하지 않는다.** [실제 분기 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1492)는 `ASYNC_AGG=True`, `AGG_ALL_MODELS=False`에서 `fedasync_aggregation`을 호출한다(222행). 해당 함수(344행~)는 버전 차이 d≤4이면 a=0.9, d>4이면 a=0.9/[10(d−4)+1]을 적용한다. 반면 논문은 d>D인 모델을 집계에서 제외하고 받아들인 모델에 a=1/(d+1)을 적용한다. 이 식은 [v1 Algorithm4](https://arxiv.org/html/2504.13850v1#S4.SS2.SSS2)와 [v2 Algorithm4](https://arxiv.org/html/2504.13850v2#S3.SS3.SSS2) 모두에서 확인했다. 소스의 `async_aggregation0`에 역수식이 있지만 현재 실행에서 호출되지 않는다. 따라서 그 함수 이름만 바꾸면 논문 전체가 재현된다고 보지 않는다. 버전 추적·지연 제한 D·응답 프로토콜도 대조해야 한다.

예를 들어 받아들일 수 있는 d=4 모델의 논문 가중치는0.2, 실제 실행 가중치는0.9다. d=7은 각각0.125와약0.02903이다. 이는 Non-IID 모델 기여도와 특징 변화에 영향을 줄 수 있는 **확인된 알고리즘 차이**지만, 정확도 약10%p 격차의 주원인이라는 인과 검증은 아직 없다. 이 차이는 본학습 전에 확인했어야 하며, 단지 GPU 환경 차이만으로 결과를 설명하지 않는다.

8명/전체50k/α=.5/원본VGG5는 맞췄지만 논문의 CPU서버+이기종RPi8대 대신 한GPU를 공유했다. 고정 cut1/B100/SGD.01 등도 공개 기본값을 사용했으며 논문 결과를 생성한 전체 설정과의 일치는 미확인이다. 논문도 Non-IIDα=.5에서82.4%를 보고하므로 Non-IID만으로 낮은 정확도를 설명할 수 없다. 다음 진단 우선순위는 같은 데이터·초기화·GPU에서 집계식/버전 처리의 영향을 분리하는 것이며, 이번 조회에서 학습 소스 수정·새 GPU 실험은 하지 않았다.

2026-11-12 16:18:42 KST 관리자를 시작했다. 현재 권위 상태는 [status.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1493)이다. 시작 확인은 완료 결과가 아니다. 서버 1개와 Client 8개를 새로 시작하며 기존 모델에서 재개하지 않는다.

16:20:29 KST 실행 확인: 9개 프로세스의 실제 첫 Forward parameter/input CUDA 검사를 모두 통과했고 GPU1의 CUDA compute process 9개를 확인했다. 34회 평가 관측까지 마지막44.12%, 관측 최고44.94%다. GPU0 사용률0%/78MiB, GPU1 약2,606MiB였으며 원본48·관리12·기존54파일 SHA가 유지됐다. 이는 초기 진행 수치이며 최종 수렴 결과가 아니다.

## 실험 조건과 재현 범위

| 항목 | 이번 설정 | 근거 |
|---|---|---|
| 모델 / 데이터 | 원본 VGG5 / CIFAR-10 | 논문 Testbed A 및 공개 코드 |
| Client / 데이터 수 | 8명 × 6,250장 = 50,000장, 중복 없는 분할 | 논문 전체 학습 데이터·8명, 공개 코드의 균등 수량 Non-IID 분할 |
| 데이터 분포 | Dirichlet α=0.5 | 논문·원본 `balance_non_iid` |
| 평가 | 공식 Test 10,000장을 원본 validation으로 평가 | 원본 `val_rate=1`; 별도 held-out validation 없음 |
| 배치 | 100, `drop_last=True` | 공개 코드 기본값. Client당 epoch마다 6,200장 방문 |
| Optimizer / LR | SGD / 0.01, weight decay 0 | 공개 코드 기본값 |
| Cut | 첫 Conv+Pool 블록 뒤 (`layer_num_on_client=1`) | 공개 코드 기본값 |
| 초기화 / Seed | 원본 Xavier 초기화와 원본 seed 흐름(1994, Client 초기화 1994+ID) | 공개 코드 유지 |
| 통신 | UL/DL 50/50 Mbps, 원본 소프트웨어 pacing | 논문 Testbed A 속도·공개 구현. Mininet/±10% 변동 사용 안 함 |
| 알고리즘 | 원본 비동기 Aux 학습, counter scheduling, async aggregation | 공개 코드 변경 없음 |
| 종료 | 원본 `NON_IMPROVE_STEP=30`, 외부 상한 36,000초 | 75% 목표 종료 없음, 예제 10평가 상한 해제 |
| 장치 | 물리 GPU1 Quadro RTX 5000 한 장을 9개 학습 프로세스가 공유 | 사용자 지정. GPU0 미사용 |

논문은 CPU 서버와 이기종 Raspberry Pi 8대로 실험했다. 이번 실행은 GPU를 공유하므로 장치별 속도·비동기 실행 순서·논문 학습시간까지 재현하지 않는다. B100/SGD0.01/cut1/seed 등은 논문의 명시값이라고 단정하지 않고 공개 코드 기본값으로 구분한다. [논문 §5.2](https://arxiv.org/html/2504.13850v2#S5.SS2), [공개 저장소](https://github.com/blessonvar/FedOptima).

**이전 20261108 원본 8명 실행도 이미 같은 VGG5를 사용했다.** 이번에 수정한 것은 HSFL 쪽 VGG5이며, [GPU 대조 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1494)에서 해당 모델의 원본/full/split 출력·gradient·Adam/BN state 최대 차이 0을 확인했다. 따라서 이번 실행을 이전 원본 8명 대비 모델 교체 실험으로 해석하지 않는다. 초기화부터 다시 수행하는 별도 실행이다.

원본 조기종료는 동기식 전체 epoch/round 장벽이 아니라 내부 `val_step - best_val_step >= NON_IMPROVE_STEP` 판정이다. 공개 코드의 카운터 증가 순서도 그대로 보존했다. 결과 보고에서는 실제 평가 관측 수와 이 원본 조건을 함께 기록한다.

## 변경·보존·검증

- 새 결과 폴더: [20261112_fedoptima_paper8_rerun_gpu1 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1495).
- 공개 commit `3eba341c7f4ca4fafc450ec2714a05484a14fdb8`의 **48개 원본 파일 SHA 일치**. 기존 실험 원본/관리 54개 파일을 보존했다.
- 원본 JSON 대비 Client8·data6250·Non-IID·예제 평가 상한 해제와 분리 포트51082의 5개 override만 적용했다. 실제 기본값을 합친 [effective_config.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1496)을 보관한다.
- 관리자는 기존 검증된 원본 실행 관리 사본을 사용하며 시간 상한을 10시간으로 바꿨다. 새 `cuda_entry.py`는 CUDA를 필수로 검사하고 첫 Forward의 실제 입력·모델 parameter 장치를 읽어서 기록한다. 이 검사에는 새 모델 연산·난수 소비·Optimizer 변경이 없다.
- GPU1 다른 compute process, 사용률 0%가 아닌 경우 또는 free VRAM 80% 미만이면 `skipped_busy`로 종료한다. 외부 작업을 기다리는 대기큐는 없다.
- 잘못된 GPU / CUDA 미사용 / 장치 수 오류 / CPU tensor의 4개 거절 사례, 적용 설정 19개, 50,000개 ID의 중복·누락, 원본 SHA 검사를 통과했다. [준비 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1497), [실행 전 검증 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1498).
- 활성 원본·12개 관리/입력 파일은 동결했다. 현재 실행 중 수정 금지. 기존 결과·checkpoint·canonical 소스는 변경하지 않았다. 원본 `MODEL_SAVE=False`도 유지하므로 이번 원본 실행은 마지막 checkpoint를 저장하지 않는다.

## 실행 명령

기존 `hsfl-keepalive` 컨테이너에서 실행한다. 아래 명령은 **이미 실행했으므로 중복 실행하지 않는다**. 새 반복은 별도 날짜/설명 결과 폴더를 준비해야 한다.

```bash
docker exec -d -w /workspace/HSFL/src \
  -e CUDA_VISIBLE_DEVICES=GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50 \
  -e PYTHONDONTWRITEBYTECODE=1 hsfl-keepalive bash -c \
  'exec python -u results/20261112_fedoptima_paper8_rerun_gpu1/supervisor.py > results/20261112_fedoptima_paper8_rerun_gpu1/supervisor.log 2>&1'
```

관리자 PID1637713, 학습 PID1637726 및 1637747~1637754는 컨테이너 PID다. 물리 GPU 확인은 UUID와 [launch_confirmation.json — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1499)을 따른다. Native 로그는 UTC, 관리자 상태는 KST다.

## 완료 시 산출물·시간 정의

원본 결과 CSV의 `val_acc`를 공식 Test 정확도로 읽는다. `test_accuracy=0`은 별도 Test 비활성 placeholder이므로 정확도로 사용하지 않는다. 원본의 비동기 평가 관측을 동기 round라고 부르지 않는다.

`round_metrics.json`·`measurement_scope.json` 및 다음 네 종류 PNG/PDF를 완료/부분종료 시 자동 생성한다. 현재는 생성 예정 경로이며 완료 여부는 상태 파일을 확인한다.

1. [평가 관측/정확도 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1500)
2. [원시 시간/정확도 — 점선 참고값 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1501)
3. [대표 관측 구간 — 원본 Queue 미계측 표시 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1502)
4. [최대 Queue — 원본 Queue 미계측 표시 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1503)

원본 코드에는 학습과 겹치지 않는 평가만의 구간 계측이 없어 **평가를 제외한 학습+집계 시간은 null/미측정**이다. 전체 평가 시간을 일괄 차감하지 않으며, 실제 누적 elapsed를 명확한 점선 참고값으로만 보존한다. Queue/Server Idle도 원본에 없는 값을 만들어내지 않는다. 학습 원본과 동일한 실행을 유지하는 범위의 한계다.

이번 조건의 SplitFedV2/NA-SFLv6/PiPAR 완료 결과는 없으므로 100명·다른 모델의 기존 곡선을 끼워 넣지 않는다. 동일 조건 비교 결과가 생기면 사용자 지시에 따라 하나의 정확도/시간 비교 축에 합친다. 현재 단독 4종은 원본 재실험의 내부 산출이다.
