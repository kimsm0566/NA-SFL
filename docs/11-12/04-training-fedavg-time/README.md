# VGG5·100명 — 학습+FedAvg 시간으로 정확도 비교

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


2026-11-12 사용자 후속 지시에 따라 α=.1/.5의 SplitFedV2·NA-SFLv6 시간축을 **누적 학습 구간 + FedAvg 구간**으로 다시 만들었다. FedOptima는 평가와 Client 학습이 겹치므로 평가 전체를 빼지 않았다. 모든 정확도 값과 원시 elapsed, 기존 그림은 보존했고 활성 IID 학습·동결 Python/YAML은 변경하지 않았다.

평가는 현재 모델로 CIFAR-10 Test 10,000장을 Forward하여 정확도와 Loss를 계산하는 과정이다. 평가 데이터로 Backward/Optimizer Step을 수행하지 않는다. SplitFedV2/v6는 각 라운드 학습과 FedAvg 뒤 평가한다. FedOptima는 Server가 평가하는 동안 Client 학습이 계속될 수 있다. 따라서 평가 wall time과 학습이 완전히 정지한 시간은 서로 다르다.

## 시간 정의와 복원 한계

- SplitFedV2/v6: 각 `round_metrics.json`의 `training_wall_s_debug_only`와 동일 round의 `aggregation.json` 내 `aggregation_wall_s`를 합산한다. 학습에는 SD/Gradient 통신·Queue 대기·연산 pacing이 포함된다. FedAvg에는 모델 upload·평균·broadcast·optimizer reset이 포함된다. 순수 GPU 연산시간이 아니다.
- 평가, 라운드 밖 progress/report/checkpoint 저장, 초기 배포/평가, pre-round rate 적용/source 검사, 두 계측 구간 밖 Prototype 집계 bookkeeping은 이 시간축에 넣지 않는다. 평가만 제거한 실제 elapsed와도 구분한다.
- FedOptima: α=.1의 49회, α=.5의 15회 평가 **모두 평가 도중 Client visit 증가**가 확인된다. 해당 구간 완료 visit의 합은 각각 2,374,772 / 711,276이다. 평가 전체를 차감하면 그동안 진행된 Client 학습까지 제거한다.
- α=.1에는 compute phase 구간 기록이 있지만 통신·FedAvg·reporting까지 포함한 전체 활동 구간은 없다. α=.5에는 종료 처리 실패로 `compute_events.json`도 저장되지 않았다. 따라서 **완전히 평가만 한 시간은 현재 로그로 정확히 복원할 수 없다**. 미확인 시간을 임의로 차감하지 않고 FedOptima는 **원시 elapsed 점선 참고값**으로만 표시했다. 이는 평가 전용 시간이 0이라는 뜻이 아니며, 다른 두 방법과 같은 시간 정의가 아니다. 이 그림에서 FedOptima의 정확한 보정 TTA/속도 우위를 산출하지 않는다.

평가를 실제로 제거하고 재실행하면 자원 경합과 비동기 순서도 달라질 수 있다. 이번 계산은 기존 기록의 시간 구간 합이며, 평가 없는 학습을 재실행했을 때의 소요시간을 예측하는 작업이 아니다.

## 계산 결과

| 분포 | 방법 | 완료 R | 학습 합계 | FedAvg 합계 | 학습+FedAvg 합계 | 평균/R |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| α=.1 | SplitFedV2 | 46 | 1,191.929초 | 176.241초 | **22.80분** | **29.74초** |
| α=.1 | NA-SFLv6 | 188 | 4,904.363초 | 828.506초 | **95.55분** | **30.49초** |
| α=.5 | SplitFedV2 | 64 | 1,664.473초 | 250.662초 | **31.92분** | **29.92초** |
| α=.5 | NA-SFLv6 | 82 | 2,145.007초 | 328.265초 | **41.22분** | **30.16초** |

FedOptima의 보정 합계·평균은 미측정(null)으로 유지했다. 그림에 표시한 원시 elapsed 참고값은 α=.1 **28.69분**, α=.5 **6.32분**이다. 서로 다른 라운드 수·Early Stopping 적용 시점도 유지한다. FedOptima 가로축은 50,000 완료 local visit당 비동기 관측이며 동기 라운드가 아니다.

## 분포별 합본 그래프

[라운드/정확도와 학습+FedAvg 시간 비교 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1441)

| 분포 | 라운드/정확도 | 시간/정확도 |
| --- | --- | --- |
| α=.1 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1442) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1443) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1444) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1445) |
| α=.5 | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1446) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1447) | [PNG — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1448) · [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1449) |

같은 VGG5/cut2·100명×500장·B128·seed42 결과만 포함했다. PiPAR 완료 결과는 ResNet18·10명 조건으로 이번 비교에서 제외했다. α=.5 FedOptima의 별표는 학습/최종 모델은 검증했으나 원래 종료 처리가 실패했던 이력이며, 원시 failed 상태를 바꾸지 않았다. 이번 작업은 완료 결과 재집계로 새 학습/대표 Queue 측정을 수행하지 않았다. 기존 방법별 타임라인과 최대 Queue 그림은 보존한다.

## 검증·재현

입력 config/metrics 12개와 native aggregation 4개·provenance 1개의 SHA, 444개 정확도 값, 각 round 매칭, 누적 시간의 단조성 및 학습+FedAvg ≤ 라운드 내부 시간 ≤ 전체 경과 범위 조건을 확인했다. 네 비교 그림과 overview의 PNG/PDF 10개를 생성했다. JSON/CSV는 `training_fedavg_total_s`와 `raw_elapsed_s`, 실제 표시 시간 `plotted_time_s`를 구분한다. FedOptima 보정값은 null이며 원시 시간을 보정값으로 저장하지 않는다.

[요약 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1450) · [444개 관측 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1451) · [FedOptima 동시 진행/미측정 근거 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1452) · [입력·그림 SHA와 시간 정의 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1453) · [검증 결과 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1454).

기존 컨테이너의 `/workspace/HSFL/src`에서 다음을 실행한다. GPU/모델 연산은 없다.

```bash
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python results/20261112_vgg5_100_training_fedavg_comparison/plot_verified_timing.py
```

결과 묶음 최상위의 `plot_comparison.py`와 그림은 사용자 후속 답변 이전 초안이다. **최종 보고는 `plot_verified_timing.py`와 `verified_timing/`를 사용한다.** 초안의 평가 전체 차감 proxy 옵션은 사용하지 않는다. [이전 원시 elapsed 그림](../02-algorithm-comparison/README.md)도 보존한다.
