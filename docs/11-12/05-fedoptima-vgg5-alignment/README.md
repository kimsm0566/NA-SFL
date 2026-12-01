# FedOptima VGG5 구조 및 patience 30 적용

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-12.

새 VGG5 실행 사본에 FedOptima 공개 코드와 같은 모델 연산·초기화 및 새 종료 정책을 구현했다. **75% 목표 종료는 해제**했다. 최고 공식 평가 정확도를 **30회 연속 갱신하지 못하거나 기존 wall clock으로 10시간에 도달하면 종료**한다. 같은 정확도는 미개선, 조금이라도 상승하면 카운터를 0으로 리셋한다. 최근10회 평균은 계속 기록하지만 종료에는 사용하지 않는다.

기존 실험·모델을 보존하기 위해 실행 사본 [source — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1455)와 [worker.py — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1456)를 함께 사용한다. **기존 `src/models/model.py` 등 canonical Python/YAML은 교체하지 않았다.** 새 설정을 쓰려면 아래 진입점을 사용한다. 이전 checkpoint는 FC 크기가 달라 새 모델에 로드할 수 없고 fresh 학습이 필요하다. 본학습·Mininet Smoke·자동 대기 큐는 실행하지 않았다.

## 원본 SplitFed의 종료 조건

FedOptima 공개 commit `3eba341c7f4ca4fafc450ec2714a05484a14fdb8`의 동기 SplitFed 경로는 `node/server_model.py`의 `val`에서 최고 validation 정확도를 갱신하고, `check_stop_condition`에서 다음을 검사한다.

```python
val_step - best_val_step >= config.NON_IMPROVE_STEP
```

배포 `config.json`의 `non_improve_step`은30이며 Python 설정의 기본 `val_frequency=1`을 사용한다. 즉 epoch마다 평가하면 30epochs 미개선이다. Loss나 최근10회 평균을 기준으로 하지 않는다. Python 설정 생성자 기본 patience10과 배포 JSON 값30을 구분한다. `MAX_VAL_STEP`에 따른 별도 평가 횟수 상한도 있으며 예제 JSON의10은 논문의 전체 학습 횟수를 의미하지 않는다. 해당 원본 baseline과 우리 shared-server SplitFedV2를 동일 알고리즘 구현으로 단정하지 않는다. [보존한 원본 코드·설정 및 SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1457).

새 native v6/SplitFedV2는 round당 공식 평가1회이므로30round 미개선이고, 비동기 FedOptima는 50,000 local visits마다 공식 관측 평가1회이므로30평가 미개선이다. FedOptima의 모든 Client가 동기적으로30epochs를 완료한다는 뜻이 아니다.

## 모델 변경

| 항목 | 이전 VGG5 | 새 FedOptima VGG5 |
|---|---|---|
| Conv 채널 | 32→64→64 | 동일 |
| Pool | 세 Conv 모두 뒤 | Conv1·2 뒤만 |
| 마지막 특징 | 64×4×4 | 64×8×8 |
| Classifier | 1024→128→ReLU→10 | 4096→128→10, FC 사이 활성화 없음 |
| 초기화 | PyTorch 기본 | Conv/Linear Xavier uniform·bias0, BN weight1/bias0 |
| 전체 파라미터 | 189,130 | 582,346 |
| Client / Server 파라미터 | 19,584 / 169,546 | 19,584 / 562,762 |
| Cut2 SD | 64×8×8 | 동일 |

Conv의 BN과 inplace ReLU까지 원본과 맞췄다. [실제 모델 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1458)과 [FLOPs 시뮬레이터 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1459)는 동일한 정의를 사용한다. 새 forward FLOPs/sample은 Client11,685,888 / Server5,806,730이며 오래된 parameter/profile 메타데이터는 검사에서 거절한다. 모델 식별자는 `fedoptima_3eba341_vgg5`다.

Cut2·Adam0.001·100명×500장·B128·seed42·기존 FLOPs/FLOPS·±10% 네트워크는 유지했다. 준비한 비교 입력은 직전 α=.5 조건이다. 이는 모델과 종료 조건을 맞춘 변경이며, 원본 논문의 Client 수·cut·optimizer·네트워크 전체 재현은 아니다. FedOptima adapter도 같은 모델 모듈을 가져오며 기존 cut2용 Auxiliary 구조는 유지한다.

## 검증

- 원본 AST에서 독립적으로 만든 reference와 meta 구조·초기화 호출·Full/split state 계약·FLOPs·기존 모델 checkpoint 거절·종료 경계·생성 설정·FedOptima 제어·직접 실행 보호를 대조했다. 최종 **130개 검사 통과**: [로그 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1460). Matplotlib/Pyparsing의 기존 deprecation warning14개는 별도이며 검사는 모두 통과했다.
- GPU1이 비어 있음을 확인한 후 synthetic B4로 실제 CUDA 대조를1회 했다. seed42 초기값, 원본/Full/split 출력, 모든 parameter gradient, Adam1회 후 파라미터와 BN 상태의 **최대 절대 차이0**. Peak allocated56,288,768bytes. [CUDA 검증 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1461).
- 실제 데이터·Mininet·수렴 학습은 하지 않았다. 정확도 개선이나100명 장기 안정성을 새 모델로 검증한 결과는 아니다. 따라서 새 실험 정확도/Queue 그래프는 없다.
- 최초 실패 로그도 보존한다. 초기 모델 계약6개 실패, 목표 해제 미구현2개 실패를 수정했다. 초기화 spy가 meta 내부 호출까지 중복 수집하던 검사도 명시적 호출만 수집하도록 바로잡았고 실제 초기값은 별도 CUDA에서 확인했다.
- 독립 리뷰 후 직접 실행기의 GPU guard를 통일했다: 지정 UUID·compute process 없음·사용률0%·80% 이상 가용 메모리를 모두 요구하며 점유 시 대기하지 않는다. 기존 출력 경로/관리 요약을 거절하고, 같은 bundle의 동시 실행은 nonblocking lock으로 막는다. FedOptima의 `early_stop_plateau` 표시도 실제 controller 상태와 일치시켰다. 보완 검사9개와 실제 생성 설정→제어기 연결 검사1개를 실패 후 통과시켰다. 확장 회귀의 기존 가상 fixture에서 누락된 `partial_size=56`도 바로잡았다.
- [보존 감사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1462)는 원래 source845파일, canonical114파일, 보존 목록의 기존 모델 및 registry가 그대로인지 확인한다. [실제 변경 diff — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1463)와 [새 소스 SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1464)를 함께 저장했다.

## 재현 명령

모든 명령은 기존 `hsfl-keepalive` 컨테이너에서 실행한다. 설정 생성은 모델 meta 프로필만 계산하며 학습을 시작하지 않는다.

```bash
docker exec -w /workspace/HSFL/src/results/20261112_fedoptima_vgg5_alignment \
  -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 hsfl-keepalive \
  python prepare_inputs.py

docker exec -w /workspace/HSFL/src/results/20261112_fedoptima_vgg5_alignment/source \
  -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 hsfl-keepalive \
  python -m pytest -q -p no:cacheprovider tests/test_vgg5_fedoptima_alignment.py \
  tests/test_na_sfl_100_clients_control.py tests/test_na_sfl_sim_models_cpu.py \
  tests/test_fedoptima_control_cpu.py tests/test_fedoptima_fixed_rounds_cpu.py \
  tests/test_fedoptima_runtime_settings_cpu.py

docker exec -w /workspace/HSFL/src/results/20261112_fedoptima_vgg5_alignment \
  -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 hsfl-keepalive \
  python verify_preparation.py
```

다음은 **향후 실행용이며 이번 작업에서 실행하지 않은** 명령이다. 대상 GPU가 사용 중이면 시작하지 않는다. `--method`는 `v6`, `splitfedv2`, `fedoptima` 중 하나를 고르고 다른 방법은 별도 실행한다. 같은 경로 재실행으로 기존 결과를 덮어쓰지 않는다. 먼저 `--stage smoke`로 실제 통합 검증한 후 `main`을 실행한다.

```bash
docker exec -w /workspace/HSFL/src/results/20261112_fedoptima_vgg5_alignment \
  -e CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5 \
  -e PYTHONDONTWRITEBYTECODE=1 hsfl-keepalive \
  python worker.py --method v6 --stage smoke

docker exec -w /workspace/HSFL/src/results/20261112_fedoptima_vgg5_alignment \
  -e CUDA_VISIBLE_DEVICES=GPU-7d535c37-129f-638e-71e0-06eeae4751f5 \
  -e PYTHONDONTWRITEBYTECODE=1 hsfl-keepalive \
  python worker.py --method v6 --stage main
```

변경 설정: [native 입력 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1465) · [FedOptima 설정 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1466) · [준비 상태 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1467). Main은30회 미개선/36,000초, native Smoke는2round/600초다. 기존 시간축과 종료 clock을 혼동하지 않는다. 향후 그래프는 누적 학습+FedAvg 시간을 주축으로 하며 비동기 평가 중 겹친 학습 시간을 임의로 차감하지 않는다.

[구현 계획](PLAN.md) · [진행 기록 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1468).
