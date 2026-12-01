# 연산 성능 비율 보정

> 2026-11-30 문서 정리. 자료 경로: 일부 원본이 현재 없어 해당 링크에 **원본 없음**을 표시했다. 원래 경로와 정리 전 문서는 [문서 감사](../../11-30/02-documentation-cleanup/README.md)에 보존했다.


작성일: 2026-11-12

**완료:** 새 VGG5·100명에서 SplitFedV2/NA-SFLv6 각1round의 시간 제어를 검증했다. 같은 연산량 기준 목표13.321861배 대비 실측 시간 환산13.320261/13.319591배이며2400개 phase가 모두 통과했다. 네트워크를 유지하고 연산 목표만 공통8192배로 확대한 별도 조건이다.

## 짧은 설계

목표는 설정한 Server:Client 연산 성능 20:1~2가 실제 GPU 실행의 시간 제어에 반영되게 하는 것이다. 사용자 선택에 따라 네트워크 속도와 지연은 유지한다. 절대 20 TFLOPS를 실측으로 재현했다는 의미는 아니며, 기존 결과와 통신/연산 비율이 달라지는 별도 조건이다.

- 다음 비교용 `20261112_fedoptima_vgg5_alignment/source`의 새 VGG5를 새 결과 묶음에 복사한다. 원본·활성 실행·기존 모델/registry는 보존한다.
- 모든 방법과 Client/Server에 동일한 연산 시간 배율을 적용한다. 목표는 `배율 × FLOPs / 설정 FLOPS`이며 Client F/B·Adam, Server의 실제 처리 표본 수/Adam을 기존 산정 범위대로 사용한다. Prototype의 비분류 연산 등 기존 FLOPs 모델에 없는 비용은 실측에 포함되며 별도 미모델링 비용으로 명시한다.
- GPU0의 실제 동시 실행에서 목표가 실측보다 충분히 길어지는 공통 배율을 찾는다. 방법별로 별도 배율을 맞추거나 실행 중 자동 변경하지 않는다. 목표보다 늦는 연산·대기 후 과도한 지연을 검사하고 실패를 성공으로 보고하지 않는다.
- 새 모델의 SplitFedV2와 원래 NA-SFLv6에 짧은 검증을 수행하고, 목표/실측/오차·설정 성능 비율·큐 평균/비어 있지 않은 시간 비율을 기록한다. FedOptima에도 동일한 시간 함수와 설정 검증을 연결하되, 실제 검증 범위는 별도로 표시한다. 장기 수렴 학습은 이번 범위에 포함하지 않는다.
- 입력 증강 lock, cuDNN, W2, optimizer, 학습 수식과 네트워크는 이 변경에서 바꾸지 않는다. 입력 준비·전송·큐 대기는 연산 목표와 분리해 해석한다.

검증 성공은 측정한 범위에서 목표 시간이 실행시간을 지배하고 허용 오차 내에 들어오는 것으로 정의한다. 다른 GPU에서도 같은 조건을 쓰려면 같은 배율이 실행시간 하한을 넘는지 다시 확인해야 하며, 모든 장치에서 동일한 결과를 보장하지 않는다.

## 검토한 방법

1. **연산 전체에 공통 배율 적용, 네트워크 유지 — 사용자 선택.** 상대 성능을 유지하며 현재 네트워크에서 보정 효과를 검증한다. 통신 대비 연산 비중은 달라진다.
2. 연산과 네트워크 시간을 함께 확대. 기존 통신/연산 비율을 보존할 수 있지만 실행시간이 크게 늘고 지연·종료 clock까지 함께 다뤄야 한다. 이번 범위에서 제외했다.

## 구현·검증 진행

승인한 설계로 공통 `time_scale`, strict 오차 검사와 native/FedOptima 연결을 구현했다. 실제 연산이 목표를 넘는 허용 오차는 `max(5%, 2ms)`, 깨우기 지연을 포함한 전체 phase wall은 `max(5%, 20ms)`로 구분한다. 완료 후 원시 로그에서 **Server와 Client 각각의 연산량 보정 평균 성능, 그 성능비 모두 목표 대비1% 이내**인지 추가 검증한다. 원본 source/기존 모델과 registry를 변경하지 않는 사본 작업이다.

첫 4096배 검증의 SplitFedV2는100명×500장1round/400jobs를 완료했다.1200개 phase 모두 허용 오차 내이며 최대 오차는0.7745%였다. 원래 NA-SFLv6는 최초 작은 Hybrid 작업의 목표80.102ms/실측476.084ms로 strict 실패했고 실패 원시 상태를 보존했다. 별도 실제 CUDA synthetic 동일 Hybrid5작업에서는 최초356.356ms, 후속4개5.507~6.063ms로 최초 실행 비용을 확인했다. 이를 steady-state 연산으로 그대로 흡수하지 않고 GPU 준비로 분리했다.

GPU 준비는 실제 Server와 **같은 고정 worker/stream**에서 별도 복제 모델·optimizer·Prototype/BN 상태로 실행한다. Full128/partial116과 Hybrid의1~10class 형태를 준비한 뒤 실제 학습 모델/optimizer/BN/Prototype/version/CPU·CUDA RNG가 전후 정확히 같은지 검사한다. 준비시간은 별도 `compute_warmup.json`에 저장하고 원시 elapsed에 포함하며, 학습+FedAvg 주 시간에는 포함하지 않는다. 준비 전 cold-start를 제거한 과거 결과와 직접 속도 비교하지 않는다.

초기 준비 사본의 round0 sampling ID 오류는0round에서 실패했다. sampling ID를 원래 계약에 맞게 하고, 준비된 worker가 첫 학습에서 `last_async_boundary=None`을 정상 처리하도록 수정했다. 독립 리뷰의 FedOptima 종료 동시성 오류도 수정했다: strict timing 오류가 stop event와 동시에 발생해도 취소로 숨기지 않는다. 관련 모델 없는 제어 검사79개 통과(기존 plotting deprecation warning14개).

run03에서는 준비 후300개 넘는 Server 작업까지 진행했으나, 실제 연산6.983ms/목표83.670ms인 작업이 OS 대기에서 늦게 돌아와 전체95.557ms가 되어 기존4.183ms 허용을 넘었다. 이 실패도 보존한다. 실측 연산 하한과 OS 깨우기 지연을 분리한 위 두 guard와 역할별 평균/성능비1% 독립 검증을 적용한 중간 사본은 [run04 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1504)다. 전체 phase의 최대 깨우기 오차도 보고하며 작은 작업의 순간 성능까지 정확히 일정하다고 주장하지 않는다.

run04도 실제 연산87.039ms가 목표72.967ms를 넘겨 중단됐다.4096배는100명 동시 실행에 불충분한 후보로 거절했다. 코드·두 오차 guard는 바꾸지 않고 두 방법의 **공통 배율만8192로 높인 [run05 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1505)**에서 검증을 마쳤다. 이때 wall 시간에 대응하는 가정 성능은 Server20/8192 TFLOPS, Client각설정/8192 TFLOPS이며, 설정20:1~2의 비율을 보존한다.

첫 사본과 run02·run03·run04의 성공/실패·소스/원시 기록은 그대로 보존한다. **run05는 두 방법 모두100명×500장·B128·α=.5·seed42·새 VGG5로 실제1round를 완료했고 독립 원시 집계를 통과했다.** 장기 수렴/다른 GPU/FedOptima 실제 보정 실행을 검증한 결과는 아니다.

## 최종 수치

같은 연산량의 처리시간으로 환산한 성능이다. GPU kernel 자체의 실측 TFLOPS가 아니며 대기 padding을 포함한 제어된 phase wall을 사용한다. 각 Client의 `설정성능 × 목표시간합 / 실측시간합`을 구해100명의 산술평균을 계산하고, 같은 방식의 Server 성능을 나눈다. 공통8192배는 비율에서 상쇄된다.

| 항목 | SplitFedV2 | NA-SFLv6 |
|---|---:|---:|
| 목표 Server/평균 Client 성능비 | 13.321861배 | 13.321861배 |
| 실측 시간으로 환산한 성능비 | **13.320261배** | **13.319591배** |
| 성능비 상대 오차 | 0.0120% | 0.0170% |
| 검증한 Client F/B·Server phase | 1,200개 전부 통과 | 1,200개 전부 통과 |
| 학습 시간 | 390.642초 | 369.368초 |
| FedAvg 포함, 평가/보고 제외 | 394.328초 | 373.056초 |
| 평균 대기 작업 수 | **59.115개** | **87.631개** |
| 큐가 비어 있지 않은 시간 | **91.826%** | **86.556%** |
| 최대 대기 작업 | 89개 | 164개 |
| 별도 GPU 준비 | 0.315초 | 0.789초 |

평균 큐는0개인 시간까지 포함한 `∫Q(t)dt / 학습구간`이다. 완전수신→Server서비스 대기만 세며 전송 중/처리 중은 제외한다. 위 두 실행에서는 대기가 지속되는 상황을 관찰했다. W2의2개 in-flight와 SplitFedV2의1개 in-flight 차이도 있으므로, 작업 수만으로 방법의 우열을 판단하지 않는다. 서비스 점유에는 시간 제어를 위한 padding이 포함되며 물리 GPU 사용률과 다르다.

대기 전 wall은 GPU kernel 활성시간이 아니며 연산 호출·검증·자기 stream 동기화 시간을 포함한다.

| 방법 | phase | 평균 목표(ms) | 대기 전 연산 wall(ms) | 대기 포함 최종 wall(ms) |
|---|---|---:|---:|---:|
| SplitFedV2 | Client F | 8,271.491 | 5.719 | 8,271.638 |
| SplitFedV2 | Client B+Adam | 16,544.535 | 12.640 | 16,544.632 |
| SplitFedV2 | Server | 895.141 | 7.697 | 895.258 |
| NA-SFLv6 | Client F | 8,271.491 | 9.304 | 8,271.699 |
| NA-SFLv6 | Client B/해당 배치 Adam | 16,543.759 | 12.203 | 16,543.965 |
| NA-SFLv6 | Server | 794.640 | 10.800 | 794.789 |

목표보다 실제 연산이 길었던 phase는 두 방법 모두0개다. 최종 wall의 목표 대비 최대 상대 오차는 SplitFedV2 0.8785%, v6 2.8117%였으며, 각각 최대 깨우기 지연8.052ms/5.157ms를 포함한다. 평균만 확인한 것이 아니라 모든 phase의 두 guard와 각 Client/Server의 연산량 보정 평균 성능·성능비1% 조건을 확인했다.

네트워크100/100·20/50Mbps, RTT10ms와±10% 변화는 유지했다. 따라서 이전 실험보다 통신 대비 연산이 느린 **별도 조건**이다. 실제 전체 라운드 시간을8192로 나누어20TFLOPS 환경의 시간으로 해석하지 않는다. Server20/8192 TFLOPS·Client각설정/8192 TFLOPS는 wall 목표에 대응하는 가정 성능이고 실제 GPU 성능 측정값이 아니다.

## 네 종류 그래프

각1round의 **시간 제어 검증**이며 정확도 수렴 비교가 아니다. 정확도는 같은 축에 두 방법을 겹쳤다. FedOptima는 같은 보정 조건의 실제 실행이 없고, PiPAR도 같은 새 VGG5/100명 결과가 없어 제외했다. 주 시간축은 학습+FedAvg이며 GPU 준비·평가·보고/저장을 제외한다. 별도의 native `standard_plots/accuracy_vs_time`과 원시 elapsed/launch wall은 그대로 보존했다.

| 그림 | PNG | PDF |
|---|---|---|
| 라운드–정확도 합본 | [그림 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1506) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1507) |
| 학습+FedAvg 시간–정확도 합본 | [그림 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1508) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1509) |
| SplitFedV2 대표 라운드 | [그림 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1510) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1511) |
| NA-SFLv6 대표 라운드 | [그림 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1512) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1513) |
| SplitFedV2 최대 대기 큐 | [그림 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1514) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1515) |
| NA-SFLv6 최대 대기 큐 | [그림 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1516) | [PDF — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1517) |

두 방법 모두 관측 R1이 대표/최대 선택 범위다. Snapshot은 동시 이벤트를 합친 양의 길이 구간의 실제 대기/처리 멤버를 표시하며, 대기 목록은 수신 순서다. 실제 내부 enqueue→dequeue는 점선으로 따로 표시했다.164개 전원을 읽을 수 있도록 큰 PDF/PNG를 저장했고 첫 레이아웃도 `comparison_layout01/`에 보존했다.

## 검증·재현 범위

- [원시 집계/검증 JSON — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1518), [요약 CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1519), [phase CSV — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1520).
- [독립 집계 코드 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1521), [실행 source·입력 SHA — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1522), [독립 리뷰 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1523).
- [최종 제어 검사 — 원본 없음](../../11-30/02-documentation-cleanup/MISSING_REFERENCES.md#missing-1524):82개 통과, 기존 Matplotlib/Pyparsing deprecation warning14개. GPU 회귀 suite는 실행하지 않았다.
- 원래 모델 정렬 bundle881파일과 이번 동결 source/입력858파일 보존을 확인했다. 기존 최종 모델18개와 registry의19항목 SHA/크기,400개 배치의 표본 순서·증강 입력 SHA, 공통 초기 모델/분할/전체 데이터·실제 네트워크 속도표가 일치한다.
- 두 native 네트워크 모두100명·closed/cleanup error0, 실제 Server400steps씩·ClientSplit400/v6 200steps다. 임시 Smoke checkpoint는 유한/hash 확인 후 폐기하고 기존 모델/registry는 그대로다.
- FedOptima에는 같은 목표시간/strict 함수·설정과 종료 경쟁 수정만 연결했다. 실제 보정 학습과 native 전용 준비의 FedOptima 연결은 미검증이므로 완료된 세 방법 비교로 사용하지 않는다. 새 본학습을 자동 시작하지 않았다.

아래는 완료된 원시 결과의 **읽기 전용 재집계** 명령이다. 새 모델 연산/학습을 실행하지 않는다. 학습 source/입력 생성기는 실행한 뒤 SHA 동결한 상태이므로 `prepare_inputs.py`를 다시 실행하지 않는다.

```bash
docker exec -w /workspace/HSFL/src/results/20261112_compute_capacity_calibration_run05 \
  -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 hsfl-keepalive \
  python audit_results.py
```
